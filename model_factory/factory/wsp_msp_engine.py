"""Post-Champion Weight-Space Programming / Model-Space Programming (WSP/MSP) Engine.

Pure-NumPy, zero-gradient parameter booster modeled on hardened `ns-rsi v0.8.0`:
- `LayerSensitivityRanker`: Ranks 2D weight layers by null-space edit leverage vs.
  general-activation sensitivity so WSP only edits the top-K highest-leverage layers.
- `StructuralDiffAuditor`: Audits pre/post parameter diffs with strict dot-segment
  prefix matching (eliminating substring-prefix bypass bugs) and enforces zero
  unauthorized module modifications.
- `ColdReplayVerifier`: Enforces strict `calibration_ids` vs. `heldout_ids`
  disjointness, verifies zero gradient/mutation side-effects during replay via
  read-only buffers + SHA-256 weight fingerprinting, and emits `MSPSplitScorecard`.
- `WSPMSPEngine`: Orchestrates sensitivity-ranked multi-layer null-space projected
  edits, structural diff auditing, Cold-Replay verification, and automatic rollback
  to the pre-WSP champion whenever `MSPSplitScorecard.promote` is False.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from model_factory.plugins.merge_ops import ModelState


class ColdReplayViolationError(ValueError):
    """Raised when Cold-Replay split disjointness or input constraints are violated."""


class ColdReplayMutationError(RuntimeError):
    """Raised when replay evaluation mutates weights or leaves side-effects."""


class StructuralDiffViolationError(RuntimeError):
    """Raised when WSP edits touch unauthorized parameters or corrupt tensors."""


# ---------------------------------------------------------------------------
# Pure-NumPy Utility Helpers
# ---------------------------------------------------------------------------


def strict_segment_match(param_name: str, allowed_prefix: str) -> bool:
    """Return True iff `param_name` equals `allowed_prefix` or is a dot-segment child.

    Prevents substring bypass bugs:
      - strict_segment_match("layers.1.mlp.w", "layers.1") -> True
      - strict_segment_match("layers.1", "layers.1") -> True
      - strict_segment_match("layers.10.mlp.w", "layers.1") -> False
      - strict_segment_match("layers.1_shadow.w", "layers.1") -> False
    """
    if not param_name or not allowed_prefix:
        return False
    if ".." in param_name or ".." in allowed_prefix:
        return False
    if param_name.startswith(".") or param_name.endswith("."):
        return False
    if allowed_prefix.startswith(".") or allowed_prefix.endswith("."):
        return False

    param_segs = param_name.split(".")
    prefix_segs = allowed_prefix.split(".")
    if len(param_segs) < len(prefix_segs):
        return False
    return param_segs[: len(prefix_segs)] == prefix_segs


def fingerprint_weights(weights: Dict[str, np.ndarray]) -> str:
    """Compute a deterministic SHA-256 fingerprint over sorted keys, shapes, dtypes, and bytes."""
    hasher = hashlib.sha256()
    for key in sorted(weights.keys()):
        arr = np.ascontiguousarray(weights[key])
        hasher.update(key.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(arr.shape).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(arr.tobytes())
        hasher.update(b"\xff")
    return hasher.hexdigest()


def clone_model_state(state: ModelState, *, readonly: bool = False) -> ModelState:
    """Deep-copy a ModelState, optionally marking all weight arrays read-only."""
    cloned_weights: Dict[str, np.ndarray] = {}
    for k, v in state.weights.items():
        arr = v.copy()
        if readonly:
            arr.setflags(write=False)
        cloned_weights[k] = arr
    return ModelState(
        name=state.name,
        weights=cloned_weights,
        metadata=copy.deepcopy(state.metadata),
    )


def _compute_nullspace_projector(
    x_preserve: np.ndarray,
    rank_keep: int = 4,
    energy_threshold: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(proj_null, v_protect)` from the SVD of `x_preserve` (`[n, d_in]`)."""
    xp = np.asarray(x_preserve, dtype=np.float64)
    d_in = xp.shape[1]
    if xp.shape[0] == 0 or float(np.linalg.norm(xp)) <= 1e-12:
        return np.eye(d_in, dtype=np.float64), np.zeros((d_in, 0), dtype=np.float64)

    _, s, vt = np.linalg.svd(xp, full_matrices=False)
    if energy_threshold is not None and 0.0 < energy_threshold < 1.0:
        s2 = s ** 2
        total = float(np.sum(s2)) + 1e-12
        cum = np.cumsum(s2) / total
        k = int(np.searchsorted(cum, energy_threshold) + 1)
        k = max(1, min(k, vt.shape[0], max(1, d_in - 1)))
    else:
        k = max(0, min(rank_keep, vt.shape[0], max(0, d_in - 1)))

    if k == 0:
        return np.eye(d_in, dtype=np.float64), np.zeros((d_in, 0), dtype=np.float64)

    v_protect = vt[:k].T  # [d_in, k]
    proj_null = np.eye(d_in, dtype=np.float64) - v_protect @ v_protect.T
    return proj_null, v_protect


def nullspace_projected_edit(
    w: np.ndarray,
    x_preserve: np.ndarray,
    x_edit: np.ndarray,
    y_edit_target: np.ndarray,
    rank_keep: int = 4,
    step_scale: float = 0.5,
    damping: float = 0.1,
    max_rel_norm: float = 0.08,
    energy_threshold: Optional[float] = None,
) -> np.ndarray:
    """Zero-gradient closed-form WSP edit projected onto the null space of `x_preserve`."""
    w64 = np.asarray(w, dtype=np.float64)
    xp = np.asarray(x_preserve, dtype=np.float64)
    xe = np.asarray(x_edit, dtype=np.float64)
    ye = np.asarray(y_edit_target, dtype=np.float64)

    proj_null, _ = _compute_nullspace_projector(
        xp, rank_keep=rank_keep, energy_threshold=energy_threshold
    )
    xe_null = xe @ proj_null
    residual = ye - xe @ w64

    gram = xe_null.T @ xe_null + float(damping) * np.eye(w64.shape[0], dtype=np.float64)
    raw_delta = proj_null @ np.linalg.solve(gram, xe_null.T @ residual)
    delta = float(step_scale) * raw_delta

    w_norm = float(np.linalg.norm(w64)) + 1e-12
    d_norm = float(np.linalg.norm(delta))
    if d_norm > max_rel_norm * w_norm:
        delta *= (max_rel_norm * w_norm) / (d_norm + 1e-12)

    return (w64 + delta).astype(w.dtype)


def _advance_activation(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Propagate activations through a layer matching Model Factory V2 residual convention."""
    w64 = np.asarray(w, dtype=np.float64)
    out = x @ w64
    if w64.shape[0] == w64.shape[1]:
        return x + 0.1 * out
    return out


# ---------------------------------------------------------------------------
# 1. LayerSensitivityRanker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerSensitivityScore:
    layer_name: str
    edit_leverage: float
    general_sensitivity: float
    leverage_ratio: float
    nullspace_fraction: float
    residual_norm: float


class LayerSensitivityRanker:
    """Ranks candidate 2D weight layers by edit leverage vs. general-activation sensitivity.

    High-leverage layers have large residual error on edit activations that align strongly
    with the null space of general/preserve activations, while low-leverage layers are
    heavily excited by general activations or have edit activations overlapping the
    protected subspace.
    """

    def __init__(
        self,
        rank_keep: int = 4,
        energy_threshold: Optional[float] = None,
        eps: float = 1e-8,
    ):
        self.rank_keep = rank_keep
        self.energy_threshold = energy_threshold
        self.eps = eps

    def rank_layers(
        self,
        weights: Dict[str, np.ndarray],
        x_preserve: np.ndarray,
        x_edit: np.ndarray,
        edit_targets: Dict[str, np.ndarray],
        *,
        layer_inputs_preserve: Optional[Dict[str, np.ndarray]] = None,
        layer_inputs_edit: Optional[Dict[str, np.ndarray]] = None,
        candidate_layers: Optional[Sequence[str]] = None,
    ) -> List[LayerSensitivityScore]:
        """Compute sensitivity scores for all eligible 2D layers, sorted descending."""
        running_p = np.asarray(x_preserve, dtype=np.float64)
        running_e = np.asarray(x_edit, dtype=np.float64)

        keys = (
            list(candidate_layers)
            if candidate_layers is not None
            else sorted(k for k, v in weights.items() if v.ndim == 2)
        )

        scores: List[LayerSensitivityScore] = []
        for key in keys:
            w = weights.get(key)
            if w is None or w.ndim != 2:
                continue

            xp = (
                np.asarray(layer_inputs_preserve[key], dtype=np.float64)
                if layer_inputs_preserve is not None and key in layer_inputs_preserve
                else running_p
            )
            xe = (
                np.asarray(layer_inputs_edit[key], dtype=np.float64)
                if layer_inputs_edit is not None and key in layer_inputs_edit
                else running_e
            )

            target_y = edit_targets.get(key)
            if target_y is None:
                target_y = edit_targets.get(f"target:{key}")

            w64 = np.asarray(w, dtype=np.float64)
            if xp.shape[1] != w64.shape[0] or xe.shape[1] != w64.shape[0]:
                continue

            if target_y is not None and target_y.shape == (xe.shape[0], w64.shape[1]):
                ye = np.asarray(target_y, dtype=np.float64)
                proj_null, v_protect = _compute_nullspace_projector(
                    xp,
                    rank_keep=self.rank_keep,
                    energy_threshold=self.energy_threshold,
                )

                xe_norm = float(np.linalg.norm(xe)) + self.eps
                xe_null = xe @ proj_null
                nullspace_frac = float(np.linalg.norm(xe_null) / xe_norm)
                protected_overlap = (
                    float(np.linalg.norm(xe @ v_protect) / xe_norm)
                    if v_protect.shape[1] > 0
                    else 0.0
                )

                residual = ye - xe @ w64
                res_norm = float(np.linalg.norm(residual))
                n_edit = max(1, xe.shape[0])
                n_pres = max(1, xp.shape[0])
                w_norm = float(np.linalg.norm(w64)) + self.eps

                # Edit leverage: magnitude of residual recoverable in the null space.
                null_signal = float(np.linalg.norm(xe_null.T @ residual))
                edit_leverage = (null_signal / (n_edit * w_norm)) * (nullspace_frac + self.eps)

                # General sensitivity: how strongly general activations excite this layer
                # amplified by any subspace overlap between edit and preserve inputs.
                gen_out_rms = float(np.linalg.norm(xp @ w64)) / np.sqrt(n_pres)
                general_sensitivity = (gen_out_rms / w_norm) * (1.0 + protected_overlap) + self.eps

                leverage_ratio = edit_leverage / general_sensitivity
                scores.append(
                    LayerSensitivityScore(
                        layer_name=key,
                        edit_leverage=float(edit_leverage),
                        general_sensitivity=float(general_sensitivity),
                        leverage_ratio=float(leverage_ratio),
                        nullspace_fraction=float(nullspace_frac),
                        residual_norm=float(res_norm),
                    )
                )

            if layer_inputs_preserve is None:
                running_p = _advance_activation(running_p, w64)
            if layer_inputs_edit is None:
                running_e = _advance_activation(running_e, w64)

        scores.sort(key=lambda s: (-s.leverage_ratio, s.layer_name))
        return scores

    def select_top_k(
        self,
        weights: Dict[str, np.ndarray],
        x_preserve: np.ndarray,
        x_edit: np.ndarray,
        edit_targets: Dict[str, np.ndarray],
        top_k: int = 2,
        **kwargs,
    ) -> Tuple[List[str], List[LayerSensitivityScore]]:
        """Return `(top_k_layer_names, full_ranking)`."""
        if top_k < 0:
            raise ValueError("top_k must be non-negative.")
        ranking = self.rank_layers(
            weights=weights,
            x_preserve=x_preserve,
            x_edit=x_edit,
            edit_targets=edit_targets,
            **kwargs,
        )
        selected = [s.layer_name for s in ranking[:top_k]]
        return selected, ranking


# ---------------------------------------------------------------------------
# 2. StructuralDiffAuditor
# ---------------------------------------------------------------------------


@dataclass
class StructuralDiffReport:
    passed: bool
    modified_keys: List[str]
    unchanged_keys: List[str]
    unauthorized_modifications: List[str]
    added_keys: List[str]
    removed_keys: List[str]
    shape_or_dtype_mismatches: List[str]
    non_finite_keys: List[str]
    per_key_rel_l2: Dict[str, float]
    max_rel_l2: float
    before_fingerprint: str
    after_fingerprint: str


class StructuralDiffAuditor:
    """Audits exact & strict segment-prefix parameter diffs before/after WSP editing.

    Enforces zero unauthorized module modifications using dot-segment boundary
    matching (preventing substring bypasses like `layers.1` matching `layers.10`).
    """

    def __init__(self, atol: float = 0.0):
        self.atol = float(atol)

    @staticmethod
    def is_authorized(param_name: str, allowed_prefixes: Iterable[str]) -> bool:
        return any(strict_segment_match(param_name, p) for p in allowed_prefixes)

    def audit(
        self,
        before_weights: Dict[str, np.ndarray],
        after_weights: Dict[str, np.ndarray],
        allowed_prefixes: Sequence[str],
        *,
        raise_on_violation: bool = False,
    ) -> StructuralDiffReport:
        before_keys = set(before_weights.keys())
        after_keys = set(after_weights.keys())

        added_keys = sorted(after_keys - before_keys)
        removed_keys = sorted(before_keys - after_keys)

        modified_keys: List[str] = []
        unchanged_keys: List[str] = []
        unauthorized_modifications: List[str] = []
        shape_or_dtype_mismatches: List[str] = []
        non_finite_keys: List[str] = []
        per_key_rel_l2: Dict[str, float] = {}
        max_rel_l2 = 0.0

        for key in sorted(before_keys & after_keys):
            w_before = before_weights[key]
            w_after = after_weights[key]

            if w_before.shape != w_after.shape or w_before.dtype != w_after.dtype:
                shape_or_dtype_mismatches.append(key)
                unauthorized_modifications.append(key)
                continue

            if not np.all(np.isfinite(w_after)):
                non_finite_keys.append(key)

            diff = w_after.astype(np.float64) - w_before.astype(np.float64)
            max_abs = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0
            is_modified = (
                (not np.array_equal(w_before, w_after))
                if self.atol <= 0.0
                else (max_abs > self.atol)
            )

            if is_modified:
                modified_keys.append(key)
                rel_l2 = float(
                    np.linalg.norm(diff) / (float(np.linalg.norm(w_before.astype(np.float64))) + 1e-12)
                )
                per_key_rel_l2[key] = rel_l2
                max_rel_l2 = max(max_rel_l2, rel_l2)
                if not self.is_authorized(key, allowed_prefixes):
                    unauthorized_modifications.append(key)
            else:
                unchanged_keys.append(key)

        passed = (
            len(unauthorized_modifications) == 0
            and len(added_keys) == 0
            and len(removed_keys) == 0
            and len(shape_or_dtype_mismatches) == 0
            and len(non_finite_keys) == 0
        )

        report = StructuralDiffReport(
            passed=passed,
            modified_keys=modified_keys,
            unchanged_keys=unchanged_keys,
            unauthorized_modifications=sorted(set(unauthorized_modifications)),
            added_keys=added_keys,
            removed_keys=removed_keys,
            shape_or_dtype_mismatches=shape_or_dtype_mismatches,
            non_finite_keys=non_finite_keys,
            per_key_rel_l2=per_key_rel_l2,
            max_rel_l2=max_rel_l2,
            before_fingerprint=fingerprint_weights(before_weights),
            after_fingerprint=fingerprint_weights(after_weights),
        )

        if raise_on_violation and not report.passed:
            raise StructuralDiffViolationError(
                "Structural diff audit failed: "
                f"unauthorized={report.unauthorized_modifications}, "
                f"added={report.added_keys}, removed={report.removed_keys}, "
                f"mismatches={report.shape_or_dtype_mismatches}, "
                f"non_finite={report.non_finite_keys}"
            )
        return report


# ---------------------------------------------------------------------------
# 3. ColdReplayVerifier & MSPSplitScorecard
# ---------------------------------------------------------------------------


@dataclass
class MSPSplitScorecard:
    calib_before: float
    calib_after: float
    calib_delta: float
    heldout_before: float
    heldout_after: float
    heldout_delta: float
    general_drift: float
    promote: bool
    sanity_ok: bool = True
    disjoint_verified: bool = True
    zero_mutation_verified: bool = True
    rejection_reasons: List[str] = field(default_factory=list)


class ColdReplayVerifier:
    """Disjoint Cold-Replay verifier with zero-mutation & zero-gradient enforcement."""

    def __init__(
        self,
        min_heldout_delta: float = 1e-6,
        min_calib_delta: float = -1e-4,
        max_general_drift: float = 0.05,
    ):
        self.min_heldout_delta = float(min_heldout_delta)
        self.min_calib_delta = float(min_calib_delta)
        self.max_general_drift = float(max_general_drift)

    @staticmethod
    def validate_disjoint_splits(calibration_ids: Set[str], heldout_ids: Set[str]) -> None:
        if not calibration_ids:
            raise ColdReplayViolationError("calibration_ids must be non-empty.")
        if not heldout_ids:
            raise ColdReplayViolationError("heldout_ids must be non-empty.")
        overlap = set(calibration_ids) & set(heldout_ids)
        if overlap:
            raise ColdReplayViolationError(
                f"Cold-Replay split violation: calibration_ids and heldout_ids overlap on {sorted(overlap)}."
            )

    @staticmethod
    def compute_general_activation_drift(
        before_state: ModelState,
        after_state: ModelState,
        x_preserve: Optional[np.ndarray],
    ) -> float:
        """Compute mean relative output drift on general/preserve activations."""
        if x_preserve is None or x_preserve.size == 0:
            return 0.0

        run_before = np.asarray(x_preserve, dtype=np.float64)
        run_after = np.asarray(x_preserve, dtype=np.float64)
        drifts: List[float] = []

        for key in sorted(k for k in before_state.weights if before_state.weights[k].ndim == 2):
            if key not in after_state.weights:
                continue
            wb = before_state.weights[key].astype(np.float64)
            wa = after_state.weights[key].astype(np.float64)
            if run_before.shape[1] != wb.shape[0] or wb.shape != wa.shape:
                continue

            out_b = run_before @ wb
            out_a = run_after @ wa
            rel = float(np.linalg.norm(out_a - out_b) / (float(np.linalg.norm(out_b)) + 1e-12))
            drifts.append(rel)

            run_before = _advance_activation(run_before, wb)
            run_after = _advance_activation(run_after, wa)

        return float(np.mean(drifts)) if drifts else 0.0

    @staticmethod
    def _eval_with_zero_mutation_guard(
        eval_fn: Callable[[ModelState, Set[str]], float],
        state: ModelState,
        item_ids: Set[str],
    ) -> float:
        """Execute `eval_fn` on a read-only clone and assert zero weight/metadata mutation."""
        fp_orig_before = fingerprint_weights(state.weights)
        meta_orig_before = copy.deepcopy(state.metadata)

        # Provide a read-only clone so in-place array mutation or gradient attachment fails fast.
        guarded = clone_model_state(state, readonly=True)
        fp_guarded_before = fingerprint_weights(guarded.weights)
        meta_guarded_before = copy.deepcopy(guarded.metadata)

        try:
            score = float(eval_fn(guarded, set(item_ids)))
        except ValueError as exc:
            if "read-only" in str(exc).lower():
                raise ColdReplayMutationError(
                    "Cold-Replay Violation: evaluator attempted in-place weight mutation during replay."
                ) from exc
            raise

        # Verify no weight key replacement, re-allocation, or metadata side-effects occurred.
        fp_guarded_after = fingerprint_weights(guarded.weights)
        if fp_guarded_after != fp_guarded_before:
            raise ColdReplayMutationError(
                "Cold-Replay Violation: model weights changed during read-only replay."
            )
        if guarded.metadata != meta_guarded_before:
            raise ColdReplayMutationError(
                "Cold-Replay Violation: model metadata was mutated during replay."
            )
        # Also detect any unexpected gradient-like attributes attached to the ModelState.
        if hasattr(guarded, "grad") or any(hasattr(v, "grad") for v in guarded.weights.values()):
            raise ColdReplayMutationError(
                "Cold-Replay Violation: gradient side-effects detected during zero-gradient replay."
            )

        # Verify caller's original state was untouched as well.
        if fingerprint_weights(state.weights) != fp_orig_before or state.metadata != meta_orig_before:
            raise ColdReplayMutationError(
                "Cold-Replay Violation: original model state was mutated during replay."
            )
        return score

    def verify(
        self,
        before_state: ModelState,
        after_state: ModelState,
        calibration_ids: Set[str],
        heldout_ids: Set[str],
        eval_fn: Callable[[ModelState, Set[str]], float],
        *,
        x_preserve: Optional[np.ndarray] = None,
        general_drift_override: Optional[float] = None,
    ) -> MSPSplitScorecard:
        """Run strict disjoint Cold-Replay verification and return `MSPSplitScorecard`."""
        self.validate_disjoint_splits(calibration_ids, heldout_ids)

        # Sanity check all arrays in after_state are finite.
        sanity_ok = all(np.all(np.isfinite(w)) for w in after_state.weights.values())
        rejection_reasons: List[str] = []

        if not sanity_ok:
            rejection_reasons.append("non_finite_weights")
            return MSPSplitScorecard(
                calib_before=0.0,
                calib_after=0.0,
                calib_delta=0.0,
                heldout_before=0.0,
                heldout_after=0.0,
                heldout_delta=0.0,
                general_drift=float("inf"),
                promote=False,
                sanity_ok=False,
                disjoint_verified=True,
                zero_mutation_verified=True,
                rejection_reasons=rejection_reasons,
            )

        calib_before = self._eval_with_zero_mutation_guard(eval_fn, before_state, calibration_ids)
        calib_after = self._eval_with_zero_mutation_guard(eval_fn, after_state, calibration_ids)
        heldout_before = self._eval_with_zero_mutation_guard(eval_fn, before_state, heldout_ids)
        heldout_after = self._eval_with_zero_mutation_guard(eval_fn, after_state, heldout_ids)

        calib_delta = calib_after - calib_before
        heldout_delta = heldout_after - heldout_before

        general_drift = (
            float(general_drift_override)
            if general_drift_override is not None
            else self.compute_general_activation_drift(before_state, after_state, x_preserve)
        )

        if not (np.isfinite(calib_delta) and np.isfinite(heldout_delta) and np.isfinite(general_drift)):
            sanity_ok = False
            rejection_reasons.append("non_finite_scorecard_metric")

        if heldout_delta < self.min_heldout_delta:
            rejection_reasons.append(
                f"heldout_delta_below_threshold ({heldout_delta:.6f} < {self.min_heldout_delta:.6f})"
            )
        if calib_delta < self.min_calib_delta:
            rejection_reasons.append(
                f"calib_delta_below_threshold ({calib_delta:.6f} < {self.min_calib_delta:.6f})"
            )
        if general_drift > self.max_general_drift:
            rejection_reasons.append(
                f"general_drift_exceeded ({general_drift:.6f} > {self.max_general_drift:.6f})"
            )

        promote = sanity_ok and len(rejection_reasons) == 0
        return MSPSplitScorecard(
            calib_before=calib_before,
            calib_after=calib_after,
            calib_delta=calib_delta,
            heldout_before=heldout_before,
            heldout_after=heldout_after,
            heldout_delta=heldout_delta,
            general_drift=general_drift,
            promote=promote,
            sanity_ok=sanity_ok,
            disjoint_verified=True,
            zero_mutation_verified=True,
            rejection_reasons=rejection_reasons,
        )


# ---------------------------------------------------------------------------
# 4. WSPMSPEngine
# ---------------------------------------------------------------------------


@dataclass
class WSPMSPConfig:
    top_k_layers: int = 2
    rank_keep: int = 4
    energy_threshold: Optional[float] = None
    step_scale: float = 0.5
    damping: float = 0.1
    max_rel_norm: float = 0.08
    min_heldout_delta: float = 1e-6
    min_calib_delta: float = -1e-4
    max_general_drift: float = 0.05
    diff_atol: float = 0.0


@dataclass
class WSPMSPResult:
    promoted: bool
    rolled_back: bool
    selected_layers: List[str]
    sensitivity_ranking: List[LayerSensitivityScore]
    diff_report: StructuralDiffReport
    scorecard: MSPSplitScorecard
    final_state: ModelState


class WSPMSPEngine:
    """Orchestrates sensitivity-ranked WSP/MSP edits with strict auditing & auto-rollback."""

    def __init__(
        self,
        config: Optional[WSPMSPConfig] = None,
        ranker: Optional[LayerSensitivityRanker] = None,
        auditor: Optional[StructuralDiffAuditor] = None,
        verifier: Optional[ColdReplayVerifier] = None,
    ):
        self.config = config or WSPMSPConfig()
        self.ranker = ranker or LayerSensitivityRanker(
            rank_keep=self.config.rank_keep,
            energy_threshold=self.config.energy_threshold,
        )
        self.auditor = auditor or StructuralDiffAuditor(atol=self.config.diff_atol)
        self.verifier = verifier or ColdReplayVerifier(
            min_heldout_delta=self.config.min_heldout_delta,
            min_calib_delta=self.config.min_calib_delta,
            max_general_drift=self.config.max_general_drift,
        )

    def run(
        self,
        champion: ModelState,
        x_preserve: np.ndarray,
        x_edit: np.ndarray,
        edit_targets: Dict[str, np.ndarray],
        calibration_ids: Set[str],
        heldout_ids: Set[str],
        eval_fn: Callable[[ModelState, Set[str]], float],
        *,
        allowed_prefixes: Optional[Sequence[str]] = None,
        layer_inputs_preserve: Optional[Dict[str, np.ndarray]] = None,
        layer_inputs_edit: Optional[Dict[str, np.ndarray]] = None,
    ) -> WSPMSPResult:
        """Execute zero-gradient WSP/MSP editing with audit, Cold-Replay, and rollback."""
        # 1. Fail fast on split leakage before doing any parameter math.
        self.verifier.validate_disjoint_splits(calibration_ids, heldout_ids)

        # Snapshot pre-WSP champion for guaranteed byte-exact rollback.
        pre_wsp_snapshot = clone_model_state(champion, readonly=False)

        # 2. Restrict candidate layers to authorized prefixes if specified.
        all_2d = sorted(k for k, v in pre_wsp_snapshot.weights.items() if v.ndim == 2)
        if allowed_prefixes is not None:
            candidate_layers = [
                k for k in all_2d if self.auditor.is_authorized(k, allowed_prefixes)
            ]
        else:
            candidate_layers = all_2d

        # 3. Rank candidate layers by edit leverage vs. general-activation sensitivity.
        selected_layers, sensitivity_ranking = self.ranker.select_top_k(
            weights=pre_wsp_snapshot.weights,
            x_preserve=x_preserve,
            x_edit=x_edit,
            edit_targets=edit_targets,
            top_k=self.config.top_k_layers,
            layer_inputs_preserve=layer_inputs_preserve,
            layer_inputs_edit=layer_inputs_edit,
            candidate_layers=candidate_layers,
        )
        selected_set = set(selected_layers)

        # 4. Apply multi-layer null-space projected zero-gradient edits ONLY to selected layers.
        edited_weights = {k: v.copy() for k, v in pre_wsp_snapshot.weights.items()}
        running_p = np.asarray(x_preserve, dtype=np.float64)
        running_e = np.asarray(x_edit, dtype=np.float64)

        for key in all_2d:
            w_orig = edited_weights[key]
            xp = (
                np.asarray(layer_inputs_preserve[key], dtype=np.float64)
                if layer_inputs_preserve is not None and key in layer_inputs_preserve
                else running_p
            )
            xe = (
                np.asarray(layer_inputs_edit[key], dtype=np.float64)
                if layer_inputs_edit is not None and key in layer_inputs_edit
                else running_e
            )

            if xp.shape[1] != w_orig.shape[0] or xe.shape[1] != w_orig.shape[0]:
                continue

            if key in selected_set:
                target_y = edit_targets.get(key)
                if target_y is None:
                    target_y = edit_targets.get(f"target:{key}")
                if target_y is not None and target_y.shape == (xe.shape[0], w_orig.shape[1]):
                    edited_weights[key] = nullspace_projected_edit(
                        w=w_orig,
                        x_preserve=xp,
                        x_edit=xe,
                        y_edit_target=target_y,
                        rank_keep=self.config.rank_keep,
                        step_scale=self.config.step_scale,
                        damping=self.config.damping,
                        max_rel_norm=self.config.max_rel_norm,
                        energy_threshold=self.config.energy_threshold,
                    )

            w_active = edited_weights[key]
            if layer_inputs_preserve is None:
                running_p = _advance_activation(running_p, w_active)
            if layer_inputs_edit is None:
                running_e = _advance_activation(running_e, w_active)

        # 5. Structural diff audit: only selected layers (and allowed_prefixes) may change.
        effective_allowed = list(selected_layers)
        if allowed_prefixes is not None:
            effective_allowed = [
                k for k in selected_layers if self.auditor.is_authorized(k, allowed_prefixes)
            ]

        diff_report = self.auditor.audit(
            before_weights=pre_wsp_snapshot.weights,
            after_weights=edited_weights,
            allowed_prefixes=effective_allowed,
            raise_on_violation=False,
        )

        candidate = ModelState(
            name=f"{champion.name}_wsp_msp",
            weights=edited_weights,
            metadata={
                **copy.deepcopy(pre_wsp_snapshot.metadata),
                "wsp_msp": {
                    "selected_layers": list(selected_layers),
                    "modified_layers": list(diff_report.modified_keys),
                    "max_rel_l2": round(diff_report.max_rel_l2, 6),
                    "diff_audit_passed": diff_report.passed,
                },
            },
        )

        # 6. Disjoint Cold-Replay verification.
        scorecard = self.verifier.verify(
            before_state=pre_wsp_snapshot,
            after_state=candidate,
            calibration_ids=calibration_ids,
            heldout_ids=heldout_ids,
            eval_fn=eval_fn,
            x_preserve=x_preserve,
        )

        # 7. Gate promotion on BOTH structural diff audit and Cold-Replay scorecard.
        if not diff_report.passed:
            scorecard.promote = False
            scorecard.rejection_reasons.append("structural_diff_audit_failed")

        if scorecard.promote:
            candidate.metadata["wsp_msp"]["promoted"] = True
            candidate.metadata["wsp_msp"]["heldout_delta"] = round(scorecard.heldout_delta, 6)
            candidate.metadata["wsp_msp"]["calib_delta"] = round(scorecard.calib_delta, 6)
            candidate.metadata["wsp_msp"]["general_drift"] = round(scorecard.general_drift, 6)
            return WSPMSPResult(
                promoted=True,
                rolled_back=False,
                selected_layers=selected_layers,
                sensitivity_ranking=sensitivity_ranking,
                diff_report=diff_report,
                scorecard=scorecard,
                final_state=candidate,
            )

        # Automatic rollback to untouched pre-WSP champion.
        return WSPMSPResult(
            promoted=False,
            rolled_back=True,
            selected_layers=selected_layers,
            sensitivity_ranking=sensitivity_ranking,
            diff_report=diff_report,
            scorecard=scorecard,
            final_state=pre_wsp_snapshot,
        )
