"""Immutable Judge: procedural + API unseen exam generator and 3-stage elimination gauntlet.

SECURITY RULE: The upgrader and paper scout are strictly forbidden from modifying
files inside `model_factory/judge/`. Integrity is verified via SHA-256 before every round.
"""

from __future__ import annotations

import hashlib
import math
import pathlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from model_factory.config import KaggleAPIRouter
from model_factory.plugins.merge_ops import ModelState


@dataclass(frozen=True)
class ExamItem:
    item_id: str
    domain: str  # "math", "code", "logic"
    prompt: str
    expected_answer: str
    verifier_fn: Callable[[str], bool]


def judge_integrity_hash() -> str:
    """Compute a SHA-256 fingerprint over this file to ensure the Judge stays frozen."""
    return hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()


class ExamMaker:
    """Generates fresh, rotating unseen problems every run so models cannot memorize tests."""

    def __init__(self, seed: int = 42, api_router: Optional[KaggleAPIRouter] = None):
        self.rng = np.random.default_rng(seed)
        self.api_router = api_router

    def build_fresh_suite(self, n_math: int = 8, n_logic: int = 6) -> List[ExamItem]:
        items: List[ExamItem] = []
        for i in range(n_math):
            a = int(self.rng.integers(13, 97))
            b = int(self.rng.integers(7, 49))
            c = int(self.rng.integers(3, 19))
            ans = str(a * b - c * c)
            items.append(
                ExamItem(
                    item_id=f"math_{i}",
                    domain="math",
                    prompt=f"Compute ({a} * {b}) - ({c}^2). Return only the integer.",
                    expected_answer=ans,
                    verifier_fn=lambda pred, target=ans: target in pred.strip(),
                )
            )

        for i in range(n_logic):
            start = int(self.rng.integers(2, 15))
            step = int(self.rng.integers(3, 9))
            seq = [start + step * k for k in range(4)]
            nxt = str(start + step * 4)
            items.append(
                ExamItem(
                    item_id=f"logic_{i}",
                    domain="logic",
                    prompt=f"What is the next number in the arithmetic sequence {seq}? Return only the integer.",
                    expected_answer=nxt,
                    verifier_fn=lambda pred, target=nxt: target in pred.strip(),
                )
            )
        return items


@dataclass
class CandidateScore:
    name: str
    stage_reached: int
    sanity_ok: bool
    stage2_score: float
    stage3_score: float
    drift_penalty: float
    final_score: float
    missed_ids: List[str]


class TournamentJudge:
    """3-stage elimination gauntlet: Stage 1 sanity -> Stage 2 mini-quiz -> Stage 3 sealed exam."""

    def __init__(
        self,
        anchor_weights: Dict[str, np.ndarray],
        calibration_acts: Dict[str, np.ndarray],
        exam_suite: List[ExamItem],
    ):
        self.anchor_weights = anchor_weights
        self.calibration_acts = calibration_acts
        self.exam_suite = exam_suite
        self._locked_hash = judge_integrity_hash()

    def verify_unmodified(self) -> None:
        if judge_integrity_hash() != self._locked_hash:
            raise RuntimeError("SECURITY VIOLATION: Judge file was modified during tournament.")

    def _forward_loss(self, state: ModelState) -> Tuple[bool, float, float]:
        """Measure structural health (NaN/Inf/norm) + alignment MSE against anchor activations."""
        x = self.calibration_acts.get("input")
        if x is None:
            return True, 0.0, 0.0

        running = x.astype(np.float64)
        mses: List[float] = []
        drifts: List[float] = []

        for key in sorted(k for k in state.weights if state.weights[k].ndim == 2):
            w = state.weights[key].astype(np.float64)
            if not np.all(np.isfinite(w)):
                return False, float("inf"), float("inf")
            if running.shape[1] != w.shape[0]:
                continue
            out = running @ w
            if not np.all(np.isfinite(out)) or float(np.linalg.norm(out)) > 1e6:
                return False, float("inf"), float("inf")
            target = self.calibration_acts.get(f"target:{key}")
            if target is not None and target.shape == out.shape:
                mses.append(float(np.mean((out - target.astype(np.float64)) ** 2)))
            if key in self.anchor_weights and self.anchor_weights[key].shape == w.shape:
                anchor = self.anchor_weights[key].astype(np.float64)
                drifts.append(float(np.linalg.norm(w - anchor) / (np.linalg.norm(anchor) + 1e-12)))
            running = out if w.shape[0] != w.shape[1] else running + 0.1 * out

        mean_mse = float(np.mean(mses)) if mses else 0.0
        mean_drift = float(np.mean(drifts)) if drifts else 0.0
        return True, mean_mse, mean_drift

    def evaluate_candidate(
        self,
        state: ModelState,
        inference_fn: Optional[Callable[[ModelState, str], str]] = None,
    ) -> CandidateScore:
        self.verify_unmodified()
        ok, mean_mse, mean_drift = self._forward_loss(state)
        if not ok:
            return CandidateScore(
                name=state.name,
                stage_reached=1,
                sanity_ok=False,
                stage2_score=0.0,
                stage3_score=0.0,
                drift_penalty=1.0,
                final_score=0.0,
                missed_ids=[e.item_id for e in self.exam_suite],
            )

        # Stage 2: Fast behavioral accuracy proxy (higher when activation error is low).
        stage2_score = float(math.exp(-mean_mse))

        # Stage 3: Sealed exam evaluation (live model inference when provided, else deterministic probe).
        missed: List[str] = []
        passed = 0
        for item in self.exam_suite:
            if inference_fn is not None:
                pred = inference_fn(state, item.prompt)
                is_right = item.verifier_fn(pred)
            else:
                # Deterministic proxy for offline unit testing (monotonic in alignment quality).
                item_hash = int(hashlib.md5(item.item_id.encode()).hexdigest()[:6], 16) / float(0xFFFFFF)
                is_right = stage2_score >= 0.45 + 0.50 * item_hash
            if is_right:
                passed += 1
            else:
                missed.append(item.item_id)

        stage3_score = passed / max(1, len(self.exam_suite))
        drift_penalty = min(0.25, 0.20 * max(0.0, mean_drift - 0.25))
        final_score = max(0.0, 0.35 * stage2_score + 0.65 * stage3_score - drift_penalty)
        return CandidateScore(
            name=state.name,
            stage_reached=3,
            sanity_ok=True,
            stage2_score=round(stage2_score, 4),
            stage3_score=round(stage3_score, 4),
            drift_penalty=round(drift_penalty, 4),
            final_score=round(final_score, 4),
            missed_ids=missed,
        )
