"""Core plugin interface and weight-space merging operators (TIES, DARE, SLERP, linear)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Protocol

import numpy as np


@dataclass
class ModelState:
    """Lightweight representation of a candidate model's weights and metadata."""

    name: str
    weights: Dict[str, np.ndarray]
    metadata: Dict[str, Any]


class FactoryPlugin(Protocol):
    name: str

    def apply(
        self,
        state: ModelState,
        config: Dict[str, Any],
        calibration_acts: Dict[str, np.ndarray],
    ) -> ModelState: ...


def compute_task_vector(
    specialist: Dict[str, np.ndarray],
    base: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Extract pure skill delta (specialist - base) for shared tensor keys."""
    return {
        k: specialist[k].astype(np.float32) - base[k].astype(np.float32)
        for k in specialist
        if k in base and specialist[k].shape == base[k].shape
    }


def ties_merge(
    base: Dict[str, np.ndarray],
    task_vectors: List[Dict[str, np.ndarray]],
    scales: List[float],
    trim_density: float = 0.25,
) -> Dict[str, np.ndarray]:
    """TIES-Merging: trim small deltas, elect majority sign, and average aligned values."""
    if not task_vectors:
        return {k: v.copy() for k, v in base.items()}

    merged: Dict[str, np.ndarray] = {}
    for key, base_w in base.items():
        deltas = []
        for tv, scale in zip(task_vectors, scales):
            if key not in tv:
                continue
            d = tv[key].astype(np.float32) * float(scale)
            if 0.0 < trim_density < 1.0:
                thresh = np.quantile(np.abs(d), 1.0 - trim_density)
                d = np.where(np.abs(d) >= thresh, d, 0.0)
            deltas.append(d)

        if not deltas:
            merged[key] = base_w.copy()
            continue

        stacked = np.stack(deltas, axis=0)
        elected_sign = np.sign(np.sum(stacked, axis=0))
        aligned_mask = (np.sign(stacked) == elected_sign) & (stacked != 0.0)
        counts = np.maximum(np.sum(aligned_mask, axis=0), 1)
        resolved = np.sum(np.where(aligned_mask, stacked, 0.0), axis=0) / counts
        merged[key] = (base_w.astype(np.float32) + resolved).astype(base_w.dtype)
    return merged


def dare_dropout_merge(
    base: Dict[str, np.ndarray],
    task_vectors: List[Dict[str, np.ndarray]],
    scales: List[float],
    drop_rate: float = 0.3,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """DARE: randomly drop redundant delta entries and rescale survivors by 1/(1-p)."""
    rng = np.random.default_rng(seed)
    keep_prob = max(1e-3, 1.0 - float(drop_rate))
    merged: Dict[str, np.ndarray] = {}
    for key, base_w in base.items():
        acc = np.zeros_like(base_w, dtype=np.float32)
        for tv, scale in zip(task_vectors, scales):
            if key not in tv:
                continue
            mask = rng.random(tv[key].shape) < keep_prob
            acc += (tv[key].astype(np.float32) * mask / keep_prob) * float(scale)
        merged[key] = (base_w.astype(np.float32) + acc).astype(base_w.dtype)
    return merged
