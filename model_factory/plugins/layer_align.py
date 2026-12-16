"""Fast zero-gradient sequential Ridge / Woodbury layer alignment plugin.

Eliminates compounding residual-stream drift after kitbashing or merging layers
from different donor models, using a trust-region damped closed-form solve.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from model_factory.plugins.merge_ops import ModelState


def solve_ridge_layer_update(
    x_drifted: np.ndarray,
    y_target: np.ndarray,
    w_current: np.ndarray,
    damping: float = 1e-1,
    max_rel_norm: float = 0.15,
) -> Tuple[np.ndarray, float, float]:
    """Closed-form damped ridge update to align a linear layer with zero gradients.

    Args:
        x_drifted: [N, d_in] activations arriving at this layer from assembled layers 1..l-1.
        y_target: [N, d_out] reference activations from the anchor donor.
        w_current: [d_in, d_out] current merged weight matrix.
        damping: Ridge regularization lambda preventing overfitting / noise blowup.
        max_rel_norm: Trust-region cap on ||delta_W||_F / ||W||_F.

    Returns:
        (w_aligned, mse_before, mse_after)
    """
    x = x_drifted.astype(np.float64)
    y = y_target.astype(np.float64)
    w = w_current.astype(np.float64)

    residual = y - x @ w
    mse_before = float(np.mean(residual ** 2))

    d_in = x.shape[1]
    gram = x.T @ x + float(damping) * np.eye(d_in, dtype=np.float64)
    rhs = x.T @ residual
    delta_w = np.linalg.solve(gram, rhs)

    w_norm = float(np.linalg.norm(w)) + 1e-12
    delta_norm = float(np.linalg.norm(delta_w))
    if delta_norm > max_rel_norm * w_norm:
        delta_w *= (max_rel_norm * w_norm) / (delta_norm + 1e-12)

    w_aligned = (w + delta_w).astype(w_current.dtype)
    mse_after = float(np.mean((y - x @ w_aligned.astype(np.float64)) ** 2))
    return w_aligned, mse_before, mse_after


class SequentialLayerAlignPlugin:
    name = "layer_align"

    def apply(
        self,
        state: ModelState,
        config: Dict[str, Any],
        calibration_acts: Dict[str, np.ndarray],
    ) -> ModelState:
        damping = float(config.get("damping", 0.1))
        max_rel_norm = float(config.get("max_rel_norm", 0.15))

        new_weights = {k: v.copy() for k, v in state.weights.items()}
        diagnostics: Dict[str, Dict[str, float]] = {}

        # Propagate sequentially through sorted layers so each layer absorbs upstream drift.
        layer_keys = sorted(k for k in new_weights if new_weights[k].ndim == 2)
        running_x = calibration_acts.get("input")
        for key in layer_keys:
            target_y = calibration_acts.get(f"target:{key}")
            if running_x is None or target_y is None:
                continue
            w = new_weights[key]
            if running_x.shape[1] != w.shape[0] or target_y.shape[1] != w.shape[1]:
                continue
            w_new, mse_before, mse_after = solve_ridge_layer_update(
                x_drifted=running_x,
                y_target=target_y,
                w_current=w,
                damping=damping,
                max_rel_norm=max_rel_norm,
            )
            new_weights[key] = w_new
            diagnostics[key] = {
                "mse_before": round(mse_before, 6),
                "mse_after": round(mse_after, 6),
            }
            # Advance activations through the newly aligned layer (residual block style).
            running_x = running_x @ w_new.astype(np.float64) if w_new.shape[0] != w_new.shape[1] else running_x + 0.1 * (running_x @ w_new.astype(np.float64))

        meta = dict(state.metadata)
        meta["layer_align_diagnostics"] = diagnostics
        return ModelState(name=state.name, weights=new_weights, metadata=meta)
