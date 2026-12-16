"""High-efficiency zero-gradient Woodbury layer alignment and cross-architecture bridging engine.

Pure NumPy implementation (with optional lazy JAX backend) providing:
1. `woodbury_ridge_solve`: Exact closed-form damped ridge alignment using the
   Woodbury matrix identity when N < d_in (O(N^3) dual Cholesky instead of
   O(d_in^3) primal Cholesky) and standard Cholesky when N >= d_in.
2. `fit_residual_bridge`: Closed-form low-rank Ridge / Procrustes affine
   interface bridge (B_in, B_out) aligning mismatched residual streams across
   distinct model families (e.g., Gemma-4 <-> Qwen4) without permuting neurons.
3. `streaming_sequential_align`: Layer-by-layer streaming alignment that
   propagates updated activations forward to eliminate compounding drift,
   returning aligned weights along with per-layer MSE reduction and runtime stats.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from model_factory.plugins.merge_ops import ModelState


def _cholesky_solve_np(spd_matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve A @ X = B for symmetric positive definite A using pure NumPy Cholesky."""
    chol = np.linalg.cholesky(spd_matrix)
    y = np.linalg.solve(chol, rhs)
    return np.linalg.solve(chol.T, y)


def _woodbury_or_cholesky_delta_jax(
    x: np.ndarray,
    residual: np.ndarray,
    damping: float,
    use_woodbury: bool,
) -> np.ndarray:
    """Optional lazy JAX implementation of the Woodbury / Cholesky ridge solve."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    x_j = jnp.asarray(x, dtype=jnp.float64)
    r_j = jnp.asarray(residual, dtype=jnp.float64)
    lam = float(damping)

    if use_woodbury:
        n = x_j.shape[0]
        dual_gram = x_j @ x_j.T + lam * jnp.eye(n, dtype=jnp.float64)
        chol = jnp.linalg.cholesky(dual_gram)
        y = jax.scipy.linalg.solve_triangular(chol, r_j, lower=True)
        alpha = jax.scipy.linalg.solve_triangular(chol.T, y, lower=False)
        delta_j = x_j.T @ alpha
    else:
        d_in = x_j.shape[1]
        gram = x_j.T @ x_j + lam * jnp.eye(d_in, dtype=jnp.float64)
        rhs = x_j.T @ r_j
        chol = jnp.linalg.cholesky(gram)
        y = jax.scipy.linalg.solve_triangular(chol, rhs, lower=True)
        delta_j = jax.scipy.linalg.solve_triangular(chol.T, y, lower=False)

    return np.asarray(delta_j, dtype=np.float64)


def _solve_ridge_matrix(
    x: np.ndarray,
    rhs_target: np.ndarray,
    damping: float,
    use_woodbury: Optional[bool] = None,
    backend: str = "numpy",
) -> Tuple[np.ndarray, str]:
    """Solve min_W ||X W - Y||_F^2 + damping * ||W||_F^2 in float64.

    Uses the Woodbury push-through identity:
        (X^T X + lambda I_{d_in})^{-1} X^T Y = X^T (X X^T + lambda I_N)^{-1} Y
    whenever N < d_in (unless overridden by `use_woodbury`).
    """
    n, d_in = x.shape
    lam = float(damping)
    if lam <= 0.0:
        raise ValueError(f"damping must be strictly positive, got {damping}")

    woodbury = (n < d_in) if use_woodbury is None else bool(use_woodbury)
    solver_name = "woodbury" if woodbury else "cholesky"

    if backend == "jax":
        delta = _woodbury_or_cholesky_delta_jax(x, rhs_target, lam, woodbury)
        return delta, solver_name
    if backend != "numpy":
        raise ValueError(f"Unsupported backend '{backend}'; expected 'numpy' or 'jax'.")

    if woodbury:
        dual_gram = x @ x.T
        dual_gram[np.diag_indices(n)] += lam
        alpha = _cholesky_solve_np(dual_gram, rhs_target)
        delta = x.T @ alpha
    else:
        gram = x.T @ x
        gram[np.diag_indices(d_in)] += lam
        rhs = x.T @ rhs_target
        delta = _cholesky_solve_np(gram, rhs)

    return delta, solver_name


def woodbury_ridge_solve(
    x_drifted: np.ndarray,
    y_target: np.ndarray,
    w_current: np.ndarray,
    damping: float = 1e-1,
    max_rel_norm: float = 0.15,
    *,
    use_woodbury: Optional[bool] = None,
    backend: str = "numpy",
) -> Tuple[np.ndarray, float, float]:
    """Closed-form damped ridge layer update using Woodbury when N < d_in.

    Solves:
        delta_W = argmin_D ||X D - (Y - X W)||_F^2 + damping * ||D||_F^2
    with trust-region norm clipping ||delta_W||_F <= max_rel_norm * ||W||_F.

    When N < d_in, solves an N x N Cholesky system via the Woodbury identity
    instead of a d_in x d_in system, yielding large speedups on wide layers
    (e.g., 2048-4096 dim MoE projections with 256 calibration prompts).

    Args:
        x_drifted: [N, d_in] activations arriving at this layer.
        y_target: [N, d_out] reference activations from the anchor model.
        w_current: [d_in, d_out] current weight matrix.
        damping: Strictly positive ridge regularization lambda.
        max_rel_norm: Trust-region cap on ||delta_W||_F / ||W||_F. Pass None or <= 0 to disable.
        use_woodbury: Force Woodbury (True) or primal Cholesky (False); None auto-selects N < d_in.
        backend: "numpy" (default) or "jax" (lazy-imported).

    Returns:
        (w_aligned, mse_before, mse_after)
    """
    if x_drifted.ndim != 2 or y_target.ndim != 2 or w_current.ndim != 2:
        raise ValueError("x_drifted, y_target, and w_current must all be 2D arrays.")
    if x_drifted.shape[0] != y_target.shape[0]:
        raise ValueError(
            f"Sample count mismatch: x_drifted has {x_drifted.shape[0]} rows, "
            f"y_target has {y_target.shape[0]} rows."
        )
    if x_drifted.shape[1] != w_current.shape[0] or y_target.shape[1] != w_current.shape[1]:
        raise ValueError(
            f"Shape mismatch: x_drifted {x_drifted.shape}, w_current {w_current.shape}, "
            f"y_target {y_target.shape}."
        )

    x = np.asarray(x_drifted, dtype=np.float64)
    y = np.asarray(y_target, dtype=np.float64)
    w = np.asarray(w_current, dtype=np.float64)

    residual = y - x @ w
    mse_before = float(np.mean(residual ** 2))

    delta_w, _ = _solve_ridge_matrix(
        x=x,
        rhs_target=residual,
        damping=damping,
        use_woodbury=use_woodbury,
        backend=backend,
    )

    if max_rel_norm is not None and max_rel_norm > 0.0:
        w_norm = float(np.linalg.norm(w)) + 1e-12
        delta_norm = float(np.linalg.norm(delta_w))
        if delta_norm > max_rel_norm * w_norm:
            delta_w = delta_w * ((max_rel_norm * w_norm) / (delta_norm + 1e-12))

    w_aligned = (w + delta_w).astype(w_current.dtype, copy=False)
    mse_after = float(np.mean((y - x @ w_aligned.astype(np.float64)) ** 2))
    return w_aligned, mse_before, mse_after


@dataclass
class ResidualBridge:
    """Low-rank affine interface bridge aligning two residual-stream spaces."""

    B_in: np.ndarray
    B_out: np.ndarray
    b_in: np.ndarray
    b_out: np.ndarray
    U_in: np.ndarray
    V_in: np.ndarray
    U_out: np.ndarray
    V_out: np.ndarray
    rank: int
    damping: float
    mode: str
    mse_src_to_dst_before: float
    mse_src_to_dst_after: float
    mse_dst_to_src_before: float
    mse_dst_to_src_after: float
    roundtrip_mse: float

    def transform_in(self, x_src: np.ndarray) -> np.ndarray:
        """Map source residual activations [N, d_src] -> target space [N, d_dst]."""
        x = np.asarray(x_src, dtype=np.float64)
        out = (x @ self.U_in) @ self.V_in + self.b_in
        return out.astype(x_src.dtype, copy=False)

    def transform_out(self, x_dst: np.ndarray) -> np.ndarray:
        """Map target residual activations [N, d_dst] -> source space [N, d_src]."""
        x = np.asarray(x_dst, dtype=np.float64)
        out = (x @ self.U_out) @ self.V_out + self.b_out
        return out.astype(x_dst.dtype, copy=False)

    def summary(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "rank": self.rank,
            "damping": self.damping,
            "src_dim": int(self.B_in.shape[0]),
            "dst_dim": int(self.B_in.shape[1]),
            "mse_src_to_dst_before": self.mse_src_to_dst_before,
            "mse_src_to_dst_after": self.mse_src_to_dst_after,
            "mse_dst_to_src_before": self.mse_dst_to_src_before,
            "mse_dst_to_src_after": self.mse_dst_to_src_after,
            "roundtrip_mse": self.roundtrip_mse,
        }


def _reduced_rank_ridge(
    x_centered: np.ndarray,
    y_centered: np.ndarray,
    rank: int,
    damping: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form Reduced-Rank Ridge Regression returning (B, U, V) with B = U @ V."""
    w_full, _ = _solve_ridge_matrix(x_centered, y_centered, damping=damping)
    y_hat = x_centered @ w_full
    _, _, vt = np.linalg.svd(y_hat, full_matrices=False)
    r = min(rank, vt.shape[0])
    v_r = vt[:r, :]  # [r, d_out]
    u_r = w_full @ v_r.T  # [d_in, r]
    b_mat = u_r @ v_r  # [d_in, d_out]
    return b_mat, u_r, v_r


def fit_residual_bridge(
    x_src: np.ndarray,
    x_dst: np.ndarray,
    rank: Optional[int] = None,
    damping: float = 1e-2,
    *,
    mode: str = "ridge",
) -> ResidualBridge:
    """Fit a closed-form low-rank Procrustes or Ridge affine bridge (B_in, B_out).

    Aligns mismatched residual streams across different model families
    (e.g., Gemma-4 <-> Qwen4, including unequal hidden widths d_src != d_dst)
    purely at the interface without permuting internal neurons.

    Args:
        x_src: [N, d_src] paired calibration activations from the source model.
        x_dst: [N, d_dst] paired calibration activations from the target model.
        rank: Bridge rank r. Defaults to min(N, d_src, d_dst).
        damping: Strictly positive ridge / scale damping parameter.
        mode: "ridge" (exact Reduced-Rank Ridge Regression, default) or
              "procrustes" (rank-r orthogonal Procrustes with damped isotropic scaling).

    Returns:
        ResidualBridge containing B_in, B_out, biases, low-rank factors, and MSE metrics.
    """
    if x_src.ndim != 2 or x_dst.ndim != 2:
        raise ValueError("x_src and x_dst must be 2D arrays of shape [N, d].")
    if x_src.shape[0] != x_dst.shape[0]:
        raise ValueError(
            f"Paired sample count mismatch: x_src has {x_src.shape[0]} rows, "
            f"x_dst has {x_dst.shape[0]} rows."
        )
    if damping <= 0.0:
        raise ValueError(f"damping must be strictly positive, got {damping}")

    xs = np.asarray(x_src, dtype=np.float64)
    xt = np.asarray(x_dst, dtype=np.float64)
    n, d_src = xs.shape
    d_dst = xt.shape[1]

    max_rank = min(n, d_src, d_dst)
    eff_rank = max_rank if rank is None else min(int(rank), max_rank)
    if eff_rank <= 0:
        raise ValueError(f"rank must be >= 1, got {rank}")

    mu_s = np.mean(xs, axis=0)
    mu_t = np.mean(xt, axis=0)
    xs_c = xs - mu_s
    xt_c = xt - mu_t

    if d_src == d_dst:
        mse_s2t_before = float(np.mean((xs - xt) ** 2))
        mse_t2s_before = mse_s2t_before
    else:
        # Baseline when dimensions differ: variance around target mean (zero-map baseline).
        mse_s2t_before = float(np.mean(xt_c ** 2))
        mse_t2s_before = float(np.mean(xs_c ** 2))

    if mode == "ridge":
        B_in, U_in, V_in = _reduced_rank_ridge(xs_c, xt_c, eff_rank, damping)
        B_out, U_out, V_out = _reduced_rank_ridge(xt_c, xs_c, eff_rank, damping)
    elif mode == "procrustes":
        cross_cov = xs_c.T @ xt_c  # [d_src, d_dst]
        u_full, s_full, vt_full = np.linalg.svd(cross_cov, full_matrices=False)
        r = min(eff_rank, s_full.shape[0])
        u_r = u_full[:, :r]  # [d_src, r]
        vt_r = vt_full[:r, :]  # [r, d_dst]
        s_sum = float(np.sum(s_full[:r]))

        # Damped isotropic scale preserves orthogonality while matching residual norms.
        xs_proj_energy = float(np.sum((xs_c @ u_r) ** 2))
        xt_proj_energy = float(np.sum((xt_c @ vt_r.T) ** 2))
        scale_in = s_sum / (xs_proj_energy + float(damping))
        scale_out = s_sum / (xt_proj_energy + float(damping))

        U_in = u_r * scale_in
        V_in = vt_r
        B_in = U_in @ V_in

        U_out = vt_r.T * scale_out
        V_out = u_r.T
        B_out = U_out @ V_out
        eff_rank = r
    else:
        raise ValueError(f"Unsupported mode '{mode}'; expected 'ridge' or 'procrustes'.")

    b_in = mu_t - mu_s @ B_in
    b_out = mu_s - mu_t @ B_out

    xt_pred = xs @ B_in + b_in
    xs_pred = xt @ B_out + b_out
    xs_roundtrip = xt_pred @ B_out + b_out

    mse_s2t_after = float(np.mean((xt - xt_pred) ** 2))
    mse_t2s_after = float(np.mean((xs - xs_pred) ** 2))
    roundtrip_mse = float(np.mean((xs - xs_roundtrip) ** 2))

    return ResidualBridge(
        B_in=B_in,
        B_out=B_out,
        b_in=b_in,
        b_out=b_out,
        U_in=U_in,
        V_in=V_in,
        U_out=U_out,
        V_out=V_out,
        rank=eff_rank,
        damping=float(damping),
        mode=mode,
        mse_src_to_dst_before=mse_s2t_before,
        mse_src_to_dst_after=mse_s2t_after,
        mse_dst_to_src_before=mse_t2s_before,
        mse_dst_to_src_after=mse_t2s_after,
        roundtrip_mse=roundtrip_mse,
    )


def streaming_sequential_align(
    weights: Mapping[str, np.ndarray],
    calibration_acts: Mapping[str, np.ndarray],
    *,
    damping: float = 1e-1,
    max_rel_norm: float = 0.15,
    layer_keys: Optional[Sequence[str]] = None,
    residual_scale: float = 0.0,
    step_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    use_woodbury: Optional[bool] = None,
    backend: str = "numpy",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Run layer-by-layer streaming alignment eliminating compounding drift.

    Propagates each newly aligned layer's output activations directly into the
    next layer so downstream layers adapt to the exact upstream distribution
    without ever materializing multi-layer Hessians.

    Args:
        weights: Mapping from parameter name to weight ndarray.
        calibration_acts: Must include `"input"` ([N, d_0]) and `"target:<key>"`
            for each layer `<key>` to align.
        damping: Strictly positive ridge regularization lambda.
        max_rel_norm: Trust-region cap on ||delta_W||_F / ||W||_F per layer.
        layer_keys: Explicit ordered layer names; defaults to sorted 2D weight keys.
        residual_scale: If non-zero and a layer is square (d_in == d_out), advance
            activations as `x + residual_scale * (x @ W_new)`. If 0.0, use `x @ W_new`.
        step_fn: Optional custom propagation function `(x_in, layer_out) -> x_next`.
        use_woodbury: Force Woodbury or primal Cholesky; None auto-selects N < d_in.
        backend: "numpy" (default) or "jax".

    Returns:
        (aligned_weights, stats) where `stats` contains `"layers"` (per-layer
        MSE reduction, solver path, relative weight delta, and runtime in ms)
        and `"summary"` aggregates.
    """
    t_total_start = time.perf_counter()
    aligned_weights: Dict[str, np.ndarray] = {k: v.copy() for k, v in weights.items()}

    ordered_keys = (
        list(layer_keys)
        if layer_keys is not None
        else sorted(k for k, v in aligned_weights.items() if v.ndim == 2)
    )

    running_x = calibration_acts.get("input")
    if running_x is not None:
        running_x = np.asarray(running_x, dtype=np.float64)

    per_layer_stats: Dict[str, Dict[str, Any]] = {}
    mse_before_list = []
    mse_after_list = []
    reduction_pct_list = []

    for key in ordered_keys:
        if key not in aligned_weights:
            continue
        w = aligned_weights[key]
        target_y = calibration_acts.get(f"target:{key}")
        if running_x is None or target_y is None or w.ndim != 2:
            continue
        if running_x.shape[1] != w.shape[0] or target_y.shape[1] != w.shape[1]:
            continue

        t0 = time.perf_counter()
        n_samples, d_in = running_x.shape
        solver_used = (
            ("woodbury" if n_samples < d_in else "cholesky")
            if use_woodbury is None
            else ("woodbury" if use_woodbury else "cholesky")
        )

        w_new, mse_before, mse_after = woodbury_ridge_solve(
            x_drifted=running_x,
            y_target=target_y,
            w_current=w,
            damping=damping,
            max_rel_norm=max_rel_norm,
            use_woodbury=use_woodbury,
            backend=backend,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        rel_delta = float(
            np.linalg.norm(w_new.astype(np.float64) - w.astype(np.float64))
            / (np.linalg.norm(w.astype(np.float64)) + 1e-12)
        )
        mse_reduction = mse_before - mse_after
        mse_reduction_pct = (
            (100.0 * mse_reduction / mse_before) if mse_before > 1e-15 else 0.0
        )

        aligned_weights[key] = w_new
        per_layer_stats[key] = {
            "shape": tuple(int(s) for s in w.shape),
            "n_samples": int(n_samples),
            "solver": solver_used,
            "mse_before": mse_before,
            "mse_after": mse_after,
            "mse_reduction": mse_reduction,
            "mse_reduction_pct": mse_reduction_pct,
            "rel_weight_delta": rel_delta,
            "elapsed_ms": elapsed_ms,
        }

        mse_before_list.append(mse_before)
        mse_after_list.append(mse_after)
        reduction_pct_list.append(mse_reduction_pct)

        layer_out = running_x @ w_new.astype(np.float64)
        if step_fn is not None:
            running_x = np.asarray(step_fn(running_x, layer_out), dtype=np.float64)
        elif residual_scale != 0.0 and w_new.shape[0] == w_new.shape[1]:
            running_x = running_x + float(residual_scale) * layer_out
        else:
            running_x = layer_out

    total_elapsed_ms = (time.perf_counter() - t_total_start) * 1000.0
    summary = {
        "layers_aligned": len(per_layer_stats),
        "total_elapsed_ms": total_elapsed_ms,
        "mean_mse_before": float(np.mean(mse_before_list)) if mse_before_list else 0.0,
        "mean_mse_after": float(np.mean(mse_after_list)) if mse_after_list else 0.0,
        "mean_mse_reduction_pct": (
            float(np.mean(reduction_pct_list)) if reduction_pct_list else 0.0
        ),
        "final_layer_mse_before": mse_before_list[-1] if mse_before_list else 0.0,
        "final_layer_mse_after": mse_after_list[-1] if mse_after_list else 0.0,
    }
    return aligned_weights, {"layers": per_layer_stats, "summary": summary}


class WoodburyLayerAlignPlugin:
    """Drop-in ModelState plugin wrapper around `streaming_sequential_align`."""

    name = "woodbury_align"

    def apply(
        self,
        state: ModelState,
        config: Dict[str, Any],
        calibration_acts: Dict[str, np.ndarray],
    ) -> ModelState:
        damping = float(config.get("damping", 0.1))
        max_rel_norm = float(config.get("max_rel_norm", 0.15))
        residual_scale = float(config.get("residual_scale", 0.1))
        layer_keys = config.get("layer_keys")
        backend = str(config.get("backend", "numpy"))

        new_weights, stats = streaming_sequential_align(
            weights=state.weights,
            calibration_acts=calibration_acts,
            damping=damping,
            max_rel_norm=max_rel_norm,
            layer_keys=layer_keys,
            residual_scale=residual_scale,
            backend=backend,
        )
        meta = dict(state.metadata)
        meta["woodbury_align_diagnostics"] = stats
        return ModelState(name=state.name, weights=new_weights, metadata=meta)
