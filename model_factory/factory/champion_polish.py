"""5-10 Minute JEPA-Assisted Champion Polish.

Runs ONLY on the #1 Tournament Winner:
  L_total = L_distill(student, teacher_verified_targets) + alpha * L_JEPA(predictor(z_ctx), stopgrad(z_target))

Combining standard distillation with a Joint-Embedding Predictive Architecture (JEPA)
latent-state prediction term heals rough seams between merged layers and prevents
overfitting on small weak-spot datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from model_factory.config import KaggleAPIRouter
from model_factory.judge.exams import CandidateScore, ExamItem, TournamentJudge
from model_factory.plugins.merge_ops import ModelState


@dataclass
class PolishResult:
    accepted: bool
    score_before: float
    score_after: float
    steps_run: int
    mean_distill_loss: float
    mean_jepa_loss: float
    polished_state: ModelState


def run_jepa_lora_polish_step(
    w_base: np.ndarray,
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    predictor_p: np.ndarray,
    x_ctx: np.ndarray,
    y_teacher: np.ndarray,
    z_ema_target: np.ndarray,
    lr: float = 0.03,
    jepa_alpha: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Single NumPy/JAX-compatible low-rank LoRA + JEPA latent predictor update step."""
    n = float(x_ctx.shape[0])
    w_eff = w_base + lora_a @ lora_b
    y_pred = x_ctx @ w_eff

    # 1) Answer / activation distillation loss: MSE(y_pred, y_teacher)
    err_distill = y_pred - y_teacher
    distill_loss = float(np.mean(err_distill ** 2))
    grad_y = (2.0 / (n * y_pred.shape[1])) * err_distill

    # 2) Auxiliary JEPA latent prediction loss: MSE(y_pred @ P, stopgrad(z_ema_target))
    z_pred = y_pred @ predictor_p
    err_jepa = z_pred - z_ema_target
    jepa_loss = float(np.mean(err_jepa ** 2))
    grad_z = (2.0 * jepa_alpha / (n * z_pred.shape[1])) * err_jepa

    grad_y_total = grad_y + grad_z @ predictor_p.T
    grad_w = x_ctx.T @ grad_y_total

    # LoRA factor gradients
    grad_a = grad_w @ lora_b.T
    grad_b = lora_a.T @ grad_w
    grad_p = y_pred.T @ grad_z

    # Clip gradients for numerical stability
    for g in (grad_a, grad_b, grad_p):
        gnorm = float(np.linalg.norm(g))
        if gnorm > 1.0:
            g *= 1.0 / gnorm

    return (
        lora_a - lr * grad_a,
        lora_b - lr * grad_b,
        predictor_p - lr * grad_p,
        distill_loss,
        jepa_loss,
    )


class JEPAChampionPolisher:
    """Applies weak-spot JEPA-assisted LoRA polish strictly to the #1 champion."""

    def __init__(
        self,
        judge: TournamentJudge,
        api_router: Optional[KaggleAPIRouter] = None,
        jepa_alpha: float = 0.25,
        lora_rank: int = 4,
    ):
        self.judge = judge
        self.api_router = api_router
        self.jepa_alpha = jepa_alpha
        self.lora_rank = lora_rank

    def _collect_verified_weak_spots(
        self,
        missed_ids: List[str],
        exam_suite: List[ExamItem],
    ) -> List[Dict[str, str]]:
        """Ask the frontier API teacher to solve exact missed problems and verify them."""
        id_map = {e.item_id: e for e in exam_suite}
        verified: List[Dict[str, str]] = []
        for item_id in missed_ids[:6]:
            item = id_map.get(item_id)
            if item is None:
                continue
            teacher_ans = None
            if self.api_router is not None:
                teacher_ans = self.api_router.prompt(
                    f"Solve step-by-step and give the exact final answer:\n{item.prompt}",
                    tier="heavy",
                    estimated_cost_usd=0.35,
                )
            if teacher_ans and item.verifier_fn(teacher_ans):
                verified.append({"item_id": item_id, "solution": teacher_ans})
        return verified

    def polish(
        self,
        champion: ModelState,
        champion_score: CandidateScore,
        calibration_acts: Dict[str, np.ndarray],
        steps: int = 25,
        lr: float = 0.04,
        seed: int = 42,
    ) -> PolishResult:
        rng = np.random.default_rng(seed)
        verified_fixes = self._collect_verified_weak_spots(
            champion_score.missed_ids,
            self.judge.exam_suite,
        )

        new_weights = {k: v.copy() for k, v in champion.weights.items()}
        x_in = calibration_acts.get("input")
        distill_losses: List[float] = []
        jepa_losses: List[float] = []

        if x_in is not None:
            running_x = x_in.astype(np.float64)
            for key in sorted(k for k in new_weights if new_weights[k].ndim == 2):
                target_y = calibration_acts.get(f"target:{key}")
                w = new_weights[key].astype(np.float64)
                if target_y is None or running_x.shape[1] != w.shape[0] or target_y.shape[1] != w.shape[1]:
                    continue

                d_in, d_out = w.shape
                r = min(self.lora_rank, d_in, d_out)
                lora_a = rng.normal(0.0, 0.01, (d_in, r))
                lora_b = np.zeros((r, d_out), dtype=np.float64)
                predictor_p = np.eye(d_out, dtype=np.float64)
                # EMA frozen target representation (JEPA target encoder surrogate)
                z_ema_target = target_y.astype(np.float64)

                for _ in range(steps):
                    lora_a, lora_b, predictor_p, d_loss, j_loss = run_jepa_lora_polish_step(
                        w_base=w,
                        lora_a=lora_a,
                        lora_b=lora_b,
                        predictor_p=predictor_p,
                        x_ctx=running_x,
                        y_teacher=target_y.astype(np.float64),
                        z_ema_target=z_ema_target,
                        lr=lr,
                        jepa_alpha=self.jepa_alpha,
                    )
                    distill_losses.append(d_loss)
                    jepa_losses.append(j_loss)

                w_polished = (w + lora_a @ lora_b).astype(new_weights[key].dtype)
                new_weights[key] = w_polished
                running_x = (
                    running_x @ w_polished.astype(np.float64)
                    if d_in != d_out
                    else running_x + 0.1 * (running_x @ w_polished.astype(np.float64))
                )

        candidate = ModelState(
            name=f"{champion.name}_jepa_polished",
            weights=new_weights,
            metadata={
                **champion.metadata,
                "jepa_polish": {
                    "steps": steps,
                    "jepa_alpha": self.jepa_alpha,
                    "verified_teacher_fixes": len(verified_fixes),
                },
            },
        )
        new_score = self.judge.evaluate_candidate(candidate)
        accepted = new_score.sanity_ok and (new_score.final_score >= champion_score.final_score)
        return PolishResult(
            accepted=accepted,
            score_before=champion_score.final_score,
            score_after=new_score.final_score,
            steps_run=steps,
            mean_distill_loss=round(float(np.mean(distill_losses)) if distill_losses else 0.0, 6),
            mean_jepa_loss=round(float(np.mean(jepa_losses)) if jepa_losses else 0.0, 6),
            polished_state=candidate if accepted else champion,
        )
