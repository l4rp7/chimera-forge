"""Comprehensive pytest suite for Post-Champion WSP/MSP Engine (`wsp_msp_engine.py`)."""

from __future__ import annotations

import ast
import pathlib
from typing import Dict, Set

import numpy as np
import pytest

from model_factory.factory.wsp_msp_engine import (
    ColdReplayMutationError,
    ColdReplayVerifier,
    ColdReplayViolationError,
    LayerSensitivityRanker,
    MSPSplitScorecard,
    StructuralDiffAuditor,
    StructuralDiffViolationError,
    WSPMSPConfig,
    WSPMSPEngine,
    fingerprint_weights,
    strict_segment_match,
)
from model_factory.plugins.merge_ops import ModelState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_orthogonal_benchmark(seed: int = 123, d: int = 16, rank_preserve: int = 4):
    """Build a multi-layer model with orthogonal preserve vs. edit subspaces.

    - `x_preserve` lies strictly in the first `rank_preserve` coordinates.
    - `x_edit` (calib & heldout) lies in the remaining `d - rank_preserve` coordinates.
    - `layers.1.mlp.w` has a true target shift in the orthogonal subspace (high leverage).
    - `layers.0.attn.w` is already exact on the edit target (zero residual).
    - `layers.2.head.w` has a tiny residual compared to `layers.1.mlp.w`.
    """
    rng = np.random.default_rng(seed)

    # Preserve activations: energy strictly in dims [0 : rank_preserve].
    x_preserve = np.zeros((32, d), dtype=np.float64)
    x_preserve[:, :rank_preserve] = rng.normal(0.0, 2.0, size=(32, rank_preserve))

    # Edit calibration & held-out inputs: energy strictly in dims [rank_preserve : d].
    x_edit_calib = np.zeros((32, d), dtype=np.float64)
    x_edit_calib[:, rank_preserve:] = rng.normal(0.0, 1.5, size=(32, d - rank_preserve))

    x_edit_heldout = np.zeros((32, d), dtype=np.float64)
    x_edit_heldout[:, rank_preserve:] = rng.normal(0.0, 1.5, size=(32, d - rank_preserve))

    # Base weights (3 square residual layers).
    w0 = rng.normal(0.0, 0.25, size=(d, d)).astype(np.float32)
    w1 = rng.normal(0.0, 0.25, size=(d, d)).astype(np.float32)
    w2 = rng.normal(0.0, 0.25, size=(d, d)).astype(np.float32)

    # True ideal shift on layer 1 strictly inside the null space of x_preserve.
    delta_true = np.zeros((d, d), dtype=np.float64)
    delta_true[rank_preserve:, :] = rng.normal(0.0, 0.08, size=(d - rank_preserve, d))
    w1_ideal = (w1.astype(np.float64) + delta_true).astype(np.float32)

    # Forward pass for layer inputs (residual convention: x + 0.1 * (x @ w)).
    h0_calib = x_edit_calib + 0.1 * (x_edit_calib @ w0.astype(np.float64))
    h1_calib_ideal = h0_calib + 0.1 * (h0_calib @ w1_ideal.astype(np.float64))

    h0_heldout = x_edit_heldout + 0.1 * (x_edit_heldout @ w0.astype(np.float64))

    edit_targets = {
        "layers.0.attn.w": x_edit_calib @ w0.astype(np.float64),  # zero residual
        "layers.1.mlp.w": h0_calib @ w1_ideal.astype(np.float64),  # strong null-space residual
        "layers.2.head.w": h1_calib_ideal @ w2.astype(np.float64),  # small downstream residual
    }

    y_calib_true = h0_calib @ w1_ideal.astype(np.float64)
    y_heldout_true = h0_heldout @ w1_ideal.astype(np.float64)

    champion = ModelState(
        name="champ_v2",
        weights={
            "layers.0.attn.w": w0,
            "layers.1.mlp.w": w1,
            "layers.2.head.w": w2,
        },
        metadata={"round": 3},
    )

    calib_ids = {f"calib_{i}" for i in range(8)}
    heldout_ids = {f"heldout_{i}" for i in range(8)}

    def eval_fn(state: ModelState, item_ids: Set[str]) -> float:
        w0_s = state.weights["layers.0.attn.w"].astype(np.float64)
        w1_s = state.weights["layers.1.mlp.w"].astype(np.float64)
        if item_ids <= calib_ids:
            h0 = x_edit_calib + 0.1 * (x_edit_calib @ w0_s)
            pred = h0 @ w1_s
            mse = float(np.mean((pred - y_calib_true) ** 2))
            return float(np.exp(-mse))
        if item_ids <= heldout_ids:
            h0 = x_edit_heldout + 0.1 * (x_edit_heldout @ w0_s)
            pred = h0 @ w1_s
            mse = float(np.mean((pred - y_heldout_true) ** 2))
            return float(np.exp(-mse))
        raise ValueError(f"Unknown split ids: {item_ids}")

    return champion, x_preserve, x_edit_calib, edit_targets, calib_ids, heldout_ids, eval_fn


# ---------------------------------------------------------------------------
# 0. Pure-NumPy Verification
# ---------------------------------------------------------------------------


def test_wsp_msp_engine_has_no_top_level_torch_import():
    src_path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "model_factory"
        / "factory"
        / "wsp_msp_engine.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("torch")


# ---------------------------------------------------------------------------
# 1. LayerSensitivityRanker Tests
# ---------------------------------------------------------------------------


def test_sensitivity_ranker_ranks_high_nullspace_leverage_layer_first():
    rng = np.random.default_rng(7)
    d = 12

    # Preserve activations occupy dims [0:4]; edit activations occupy dims [4:12].
    x_preserve = np.zeros((24, d), dtype=np.float64)
    x_preserve[:, :4] = rng.normal(0.0, 2.0, size=(24, 4))

    x_edit_null = np.zeros((24, d), dtype=np.float64)
    x_edit_null[:, 4:] = rng.normal(0.0, 1.5, size=(24, 8))

    # Overlap edit activations lie inside the protected subspace [0:4].
    x_edit_overlap = np.zeros((24, d), dtype=np.float64)
    x_edit_overlap[:, :4] = rng.normal(0.0, 1.5, size=(24, 4))

    w_base = rng.normal(0.0, 0.3, size=(d, d)).astype(np.float32)
    weights = {
        "layers.0.low_leverage": w_base.copy(),
        "layers.1.high_leverage": w_base.copy(),
        "layers.2.zero_residual": w_base.copy(),
    }

    delta_big = rng.normal(0.0, 0.25, size=(d, d))
    targets = {
        "layers.0.low_leverage": x_edit_overlap @ (w_base + delta_big),
        "layers.1.high_leverage": x_edit_null @ (w_base + delta_big),
        "layers.2.zero_residual": x_edit_null @ w_base,
    }

    ranker = LayerSensitivityRanker(rank_keep=4)
    selected, ranking = ranker.select_top_k(
        weights=weights,
        x_preserve=x_preserve,
        x_edit=x_edit_null,
        edit_targets=targets,
        top_k=1,
        layer_inputs_preserve={k: x_preserve for k in weights},
        layer_inputs_edit={
            "layers.0.low_leverage": x_edit_overlap,
            "layers.1.high_leverage": x_edit_null,
            "layers.2.zero_residual": x_edit_null,
        },
    )

    assert len(ranking) == 3
    assert selected == ["layers.1.high_leverage"]
    assert ranking[0].layer_name == "layers.1.high_leverage"
    assert ranking[0].leverage_ratio > ranking[1].leverage_ratio
    assert ranking[0].nullspace_fraction > 0.99
    assert ranking[-1].layer_name == "layers.2.zero_residual"


# ---------------------------------------------------------------------------
# 2. StructuralDiffAuditor Tests (Strict Segment Prefix Matching)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "param_name,prefix,expected",
    [
        # Valid exact & segment-boundary matches
        ("layers.1", "layers.1", True),
        ("layers.1.mlp.w", "layers.1", True),
        ("layers.1.mlp.w", "layers.1.mlp", True),
        ("layers.1.mlp.w", "layers.1.mlp.w", True),
        # Substring bypass tricks MUST FAIL
        ("layers.10.mlp.w", "layers.1", False),
        ("layers.11.w", "layers.1", False),
        ("layers.1_shadow.w", "layers.1", False),
        ("layers.1.mlp_router.w", "layers.1.mlp", False),
        ("layers_extra.1.w", "layers", False),
        ("model.layers.1.w", "layers.1", False),
        # Malformed / empty inputs MUST FAIL
        ("", "layers.1", False),
        ("layers.1", "", False),
        ("layers.1", "layers.1.", False),
        ("layers.1", ".layers.1", False),
        ("layers..1", "layers", False),
    ],
)
def test_strict_segment_match_blocks_substring_bypass_tricks(
    param_name: str, prefix: str, expected: bool
):
    assert strict_segment_match(param_name, prefix) is expected


def test_structural_diff_auditor_rejects_substring_bypass_modification():
    before = {
        "layers.1.mlp.w": np.ones((4, 4), dtype=np.float32),
        "layers.10.mlp.w": np.ones((4, 4), dtype=np.float32),
        "layers.1_evil.w": np.ones((4, 4), dtype=np.float32),
    }
    after = {k: v.copy() for k, v in before.items()}
    # Authorized edit on layers.1.mlp.w
    after["layers.1.mlp.w"] += 0.01
    # Unauthorized substring-prefix bypass edits on layers.10 and layers.1_evil
    after["layers.10.mlp.w"] += 0.01
    after["layers.1_evil.w"] += 0.01

    auditor = StructuralDiffAuditor()
    report = auditor.audit(before, after, allowed_prefixes=["layers.1"])

    assert report.passed is False
    assert "layers.1.mlp.w" in report.modified_keys
    assert report.unauthorized_modifications == ["layers.10.mlp.w", "layers.1_evil.w"]

    with pytest.raises(StructuralDiffViolationError, match="layers.10.mlp.w"):
        auditor.audit(before, after, allowed_prefixes=["layers.1"], raise_on_violation=True)


def test_structural_diff_auditor_detects_added_removed_shape_and_nan():
    before = {
        "layers.1.w": np.ones((4, 4), dtype=np.float32),
        "layers.2.w": np.ones((4, 4), dtype=np.float32),
    }
    after = {
        "layers.1.w": np.full((4, 4), np.nan, dtype=np.float32),
        "layers.3.w": np.ones((4, 4), dtype=np.float32),  # added; layers.2.w removed
    }
    auditor = StructuralDiffAuditor()
    report = auditor.audit(before, after, allowed_prefixes=["layers.1"])

    assert report.passed is False
    assert report.added_keys == ["layers.3.w"]
    assert report.removed_keys == ["layers.2.w"]
    assert report.non_finite_keys == ["layers.1.w"]


# ---------------------------------------------------------------------------
# 3. ColdReplayVerifier Tests (Disjointness & Zero-Mutation)
# ---------------------------------------------------------------------------


def test_cold_replay_verifier_enforces_strict_disjointness_and_non_empty():
    state = ModelState("m", {"w": np.eye(4, dtype=np.float32)}, {})
    verifier = ColdReplayVerifier()

    with pytest.raises(ColdReplayViolationError, match="overlap"):
        verifier.verify(state, state, {"id_1", "id_2"}, {"id_2", "id_3"}, lambda s, ids: 0.5)

    with pytest.raises(ColdReplayViolationError, match="non-empty"):
        verifier.verify(state, state, set(), {"id_3"}, lambda s, ids: 0.5)

    with pytest.raises(ColdReplayViolationError, match="non-empty"):
        verifier.verify(state, state, {"id_1"}, set(), lambda s, ids: 0.5)


def test_cold_replay_verifier_blocks_inplace_and_dict_and_metadata_mutation():
    before = ModelState("m", {"w": np.eye(4, dtype=np.float32)}, {"tag": "clean"})
    after = ModelState("m_edit", {"w": np.eye(4, dtype=np.float32) * 1.01}, {"tag": "clean"})
    verifier = ColdReplayVerifier()

    # 1) In-place weight mutation during replay
    def mutating_inplace_eval(s: ModelState, ids: Set[str]) -> float:
        s.weights["w"][0, 0] += 0.5
        return 0.9

    with pytest.raises(ColdReplayMutationError, match="in-place"):
        verifier.verify(before, after, {"c1"}, {"h1"}, mutating_inplace_eval)

    # 2) Dictionary replacement of a weight tensor during replay
    def mutating_replace_eval(s: ModelState, ids: Set[str]) -> float:
        s.weights["w"] = np.zeros((4, 4), dtype=np.float32)
        return 0.9

    with pytest.raises(ColdReplayMutationError, match="changed"):
        verifier.verify(before, after, {"c1"}, {"h1"}, mutating_replace_eval)

    # 3) Metadata side-effect during replay
    def mutating_meta_eval(s: ModelState, ids: Set[str]) -> float:
        s.metadata["leaked"] = True
        return 0.9

    with pytest.raises(ColdReplayMutationError, match="metadata"):
        verifier.verify(before, after, {"c1"}, {"h1"}, mutating_meta_eval)

    # 4) Gradient-like attribute attached during replay
    def grad_attaching_eval(s: ModelState, ids: Set[str]) -> float:
        setattr(s, "grad", np.ones((4, 4)))
        return 0.9

    with pytest.raises(ColdReplayMutationError, match="gradient"):
        verifier.verify(before, after, {"c1"}, {"h1"}, grad_attaching_eval)


# ---------------------------------------------------------------------------
# 4. WSPMSPEngine End-to-End Promotion & Automatic Rollback Tests
# ---------------------------------------------------------------------------


def test_wsp_msp_engine_promotes_on_verified_positive_heldout_gain():
    (
        champion,
        x_preserve,
        x_edit_calib,
        edit_targets,
        calib_ids,
        heldout_ids,
        eval_fn,
    ) = _make_orthogonal_benchmark(seed=42)

    pre_fp = fingerprint_weights(champion.weights)
    cfg = WSPMSPConfig(
        top_k_layers=1,
        rank_keep=4,
        step_scale=0.8,
        damping=0.05,
        max_rel_norm=0.25,
        min_heldout_delta=1e-4,
        max_general_drift=0.01,
    )
    engine = WSPMSPEngine(config=cfg)
    result = engine.run(
        champion=champion,
        x_preserve=x_preserve,
        x_edit=x_edit_calib,
        edit_targets=edit_targets,
        calibration_ids=calib_ids,
        heldout_ids=heldout_ids,
        eval_fn=eval_fn,
        allowed_prefixes=["layers.1"],
    )

    assert isinstance(result.scorecard, MSPSplitScorecard)
    assert result.selected_layers == ["layers.1.mlp.w"]
    assert result.diff_report.passed is True
    assert result.diff_report.modified_keys == ["layers.1.mlp.w"]
    assert result.diff_report.unauthorized_modifications == []

    # Verified held-out & calibration gain with near-zero general activation drift
    assert result.scorecard.calib_delta > 0.0
    assert result.scorecard.heldout_delta > 0.0
    assert result.scorecard.general_drift < 1e-4
    assert result.scorecard.promote is True
    assert result.promoted is True
    assert result.rolled_back is False
    assert fingerprint_weights(result.final_state.weights) != pre_fp

    # Original champion object passed in must remain untouched
    assert fingerprint_weights(champion.weights) == pre_fp


def test_wsp_msp_engine_automatically_rolls_back_on_heldout_regression():
    (
        champion,
        x_preserve,
        x_edit_calib,
        edit_targets,
        calib_ids,
        heldout_ids,
        base_eval_fn,
    ) = _make_orthogonal_benchmark(seed=99)

    pre_fp = fingerprint_weights(champion.weights)

    # Evaluator where calibration improves, but held-out REGRESSES after edit.
    def regressing_eval_fn(state: ModelState, item_ids: Set[str]) -> float:
        if item_ids <= calib_ids:
            return base_eval_fn(state, item_ids)
        # Held-out degrades whenever weights deviate from champion.
        diff = float(
            np.linalg.norm(
                state.weights["layers.1.mlp.w"].astype(np.float64)
                - champion.weights["layers.1.mlp.w"].astype(np.float64)
            )
        )
        return 0.80 - 0.50 * diff

    engine = WSPMSPEngine(
        config=WSPMSPConfig(top_k_layers=1, rank_keep=4, step_scale=0.8, max_rel_norm=0.25)
    )
    result = engine.run(
        champion=champion,
        x_preserve=x_preserve,
        x_edit=x_edit_calib,
        edit_targets=edit_targets,
        calibration_ids=calib_ids,
        heldout_ids=heldout_ids,
        eval_fn=regressing_eval_fn,
    )

    assert result.scorecard.calib_delta > 0.0
    assert result.scorecard.heldout_delta < 0.0
    assert result.scorecard.promote is False
    assert result.promoted is False
    assert result.rolled_back is True
    # Exact byte-for-byte rollback to pre-WSP champion
    assert result.final_state.name == champion.name
    assert fingerprint_weights(result.final_state.weights) == pre_fp


def test_wsp_msp_engine_rolls_back_when_general_drift_exceeds_budget():
    (
        champion,
        x_preserve,
        x_edit_calib,
        edit_targets,
        calib_ids,
        heldout_ids,
        eval_fn,
    ) = _make_orthogonal_benchmark(seed=77)

    pre_fp = fingerprint_weights(champion.weights)

    # Deliberately set rank_keep=0 so preserve subspace is NOT protected, causing general drift,
    # and enforce a strict max_general_drift=1e-9 so ColdReplayVerifier rejects it.
    engine = WSPMSPEngine(
        config=WSPMSPConfig(
            top_k_layers=1,
            rank_keep=0,
            step_scale=0.8,
            max_rel_norm=0.25,
            max_general_drift=1e-9,
        )
    )
    # Give x_preserve overlap with x_edit so drift is nonzero when rank_keep=0.
    x_preserve_mixed = x_preserve + 0.5 * x_edit_calib
    result = engine.run(
        champion=champion,
        x_preserve=x_preserve_mixed,
        x_edit=x_edit_calib,
        edit_targets=edit_targets,
        calibration_ids=calib_ids,
        heldout_ids=heldout_ids,
        eval_fn=eval_fn,
    )

    assert result.scorecard.general_drift > 1e-9
    assert result.scorecard.promote is False
    assert any("general_drift_exceeded" in r for r in result.scorecard.rejection_reasons)
    assert result.rolled_back is True
    assert fingerprint_weights(result.final_state.weights) == pre_fp
