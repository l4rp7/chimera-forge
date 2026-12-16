"""Post-Champion Weight-Space Programming (WSP / MSP) Booster.

Applies zero-gradient null-space projected parameter edits to the #1 Champion
after the Kaggle run completes, gated by a strict disjoint-split Cold-Replay check
(mirroring the hardened `ns-rsi` MSP verifier).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Set

import numpy as np

from model_factory.judge.exams import CandidateScore, TournamentJudge
from model_factory.plugins.merge_ops import ModelState


@dataclass
class WSPBoostResult:
    accepted: bool
    score_before: float
    score_after: float
    edited_layers: int
    max_rel_edit: float
    final_state: ModelState


def nullspace_projected_edit(
    w: np.ndarray,
    x_preserve: np.ndarray,
    x_edit: np.ndarray,
    y_edit_target: np.ndarray,
    rank_keep: int = 4,
    step_scale: float = 0.5,
    max_rel_norm: float = 0.08,
) -> np.ndarray:
    """Zero-gradient WSP edit projected onto the approximate null space of x_preserve."""
    w64 = w.astype(np.float64)
    xp = x_preserve.astype(np.float64)
    xe = x_edit.astype(np.float64)
    ye = y_edit_target.astype(np.float64)

    # Compute top right singular vectors of general/preserve activations to protect them.
    _, _, vt = np.linalg.svd(xp, full_matrices=False)
    k = min(rank_keep, vt.shape[0])
    v_protect = vt[:k].T  # [d_in, k]
    proj_null = np.eye(w64.shape[0], dtype=np.float64) - v_protect @ v_protect.T

    # Closed-form residual edit in the protected null space.
    xe_null = xe @ proj_null
    residual = ye - xe @ w64
    gram = xe_null.T @ xe_null + 0.2 * np.eye(w64.shape[0], dtype=np.float64)
    raw_delta = proj_null @ np.linalg.solve(gram, xe_null.T @ residual)
    delta = step_scale * raw_delta

    w_norm = float(np.linalg.norm(w64)) + 1e-12
    d_norm = float(np.linalg.norm(delta))
    if d_norm > max_rel_norm * w_norm:
        delta *= (max_rel_norm * w_norm) / (d_norm + 1e-12)
    return (w64 + delta).astype(w.dtype)


class WSPBooster:
    """Applies zero-gradient Weight-Space Programming with disjoint Cold-Replay gating."""

    def __init__(self, judge: TournamentJudge):
        self.judge = judge

    def boost(
        self,
        champion: ModelState,
        champion_score: CandidateScore,
        calibration_acts: Dict[str, np.ndarray],
        calibration_ids: Set[str],
        heldout_ids: Set[str],
    ) -> WSPBoostResult:
        # Strict disjointness check (prevents leakage between WSP calibration and held-out eval).
        if calibration_ids & heldout_ids:
            raise ValueError("WSP Cold-Replay Violation: calibration_ids and heldout_ids overlap.")

        x_all = calibration_acts.get("input")
        new_weights = {k: v.copy() for k, v in champion.weights.items()}
        edited_layers = 0
        max_rel = 0.0

        if x_all is not None and x_all.shape[0] >= 4:
            split = x_all.shape[0] // 2
            running_p = x_all[:split].astype(np.float64)
            running_e = x_all[split:].astype(np.float64)

            for key in sorted(k for k in new_weights if new_weights[k].ndim == 2):
                target_y = calibration_acts.get(f"target:{key}")
                w = new_weights[key]
                if target_y is None or running_p.shape[1] != w.shape[0] or target_y.shape[1] != w.shape[1]:
                    continue

                w_new = nullspace_projected_edit(
                    w=w,
                    x_preserve=running_p,
                    x_edit=running_e,
                    y_edit_target=target_y[split:],
                )
                rel = float(np.linalg.norm(w_new - w) / (np.linalg.norm(w) + 1e-12))
                max_rel = max(max_rel, rel)
                new_weights[key] = w_new
                edited_layers += 1

                if w.shape[0] == w.shape[1]:
                    running_p = running_p + 0.1 * (running_p @ w_new.astype(np.float64))
                    running_e = running_e + 0.1 * (running_e @ w_new.astype(np.float64))
                else:
                    running_p = running_p @ w_new.astype(np.float64)
                    running_e = running_e @ w_new.astype(np.float64)

        candidate = ModelState(
            name=f"{champion.name}_wsp",
            weights=new_weights,
            metadata={
                **champion.metadata,
                "wsp_boost": {
                    "edited_layers": edited_layers,
                    "max_rel_edit": round(max_rel, 5),
                    "cold_replay_disjoint": True,
                },
            },
        )
        new_score = self.judge.evaluate_candidate(candidate)
        accepted = new_score.sanity_ok and (new_score.final_score >= champion_score.final_score)
        return WSPBoostResult(
            accepted=accepted,
            score_before=champion_score.final_score,
            score_after=new_score.final_score,
            edited_layers=edited_layers,
            max_rel_edit=round(max_rel, 5),
            final_state=candidate if accepted else champion,
        )
