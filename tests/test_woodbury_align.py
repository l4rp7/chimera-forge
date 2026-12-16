"""Comprehensive pytest suite for `model_factory.plugins.woodbury_align`."""

from __future__ import annotations

import time

import numpy as np
import pytest

from model_factory.plugins.layer_align import solve_ridge_layer_update
from model_factory.plugins.merge_ops import ModelState
from model_factory.plugins.woodbury_align import (
    WoodburyLayerAlignPlugin,
    fit_residual_bridge,
    streaming_sequential_align,
    woodbury_ridge_solve,
)


@pytest.mark.parametrize(
    "n_samples,d_in,d_out,damping,max_rel_norm",
    [
        (32, 128, 64, 1e-1, 0.50),   # N < d_in (auto Woodbury), unclipped
        (48, 256, 96, 5e-2, 0.10),   # N < d_in (auto Woodbury), trust-region clipped
        (128, 64, 48, 1e-1, 0.50),   # N >= d_in (auto Cholesky)
        (64, 64, 32, 2e-1, 0.25),    # N == d_in boundary
    ],
)
def test_woodbury_vs_direct_solve_equivalence(
    n_samples: int,
    d_in: int,
    d_out: int,
    damping: float,
    max_rel_norm: float,
):
    """Woodbury and direct primal solves must agree to < 1e-6 across all regimes."""
    rng = np.random.default_rng(100 + n_samples + d_in)
    x = rng.normal(0.0, 1.0, (n_samples, d_in))
    w_true = rng.normal(0.0, 0.2, (d_in, d_out))
    w_curr = w_true + rng.normal(0.0, 0.05, (d_in, d_out))
    y_target = x @ w_true + rng.normal(0.0, 0.01, (n_samples, d_out))

    w_wood, mse_b_wood, mse_a_wood = woodbury_ridge_solve(
        x_drifted=x,
        y_target=y_target,
        w_current=w_curr,
        damping=damping,
        max_rel_norm=max_rel_norm,
        use_woodbury=True,
    )
    w_chol, mse_b_chol, mse_a_chol = woodbury_ridge_solve(
        x_drifted=x,
        y_target=y_target,
        w_current=w_curr,
        damping=damping,
        max_rel_norm=max_rel_norm,
        use_woodbury=False,
    )
    w_ref, mse_b_ref, mse_a_ref = solve_ridge_layer_update(
        x_drifted=x,
        y_target=y_target,
        w_current=w_curr,
        damping=damping,
        max_rel_norm=max_rel_norm,
    )

    assert np.max(np.abs(w_wood - w_chol)) < 1e-6
    assert np.max(np.abs(w_wood - w_ref)) < 1e-6
    assert abs(mse_b_wood - mse_b_ref) < 1e-6
    assert abs(mse_a_wood - mse_a_ref) < 1e-6
    assert mse_a_wood < mse_b_wood


def test_woodbury_speedup_and_correctness_wide_moe_layer():
    """Verify N < d_in Woodbury path is strictly faster and matches direct solve on a wide layer."""
    rng = np.random.default_rng(42)
    n_samples, d_in, d_out = 96, 1536, 256
    x = rng.normal(0.0, 1.0, (n_samples, d_in))
    w_true = rng.normal(0.0, 0.05, (d_in, d_out))
    w_curr = w_true + rng.normal(0.0, 0.01, (d_in, d_out))
    y_target = x @ w_true

    # Warm up BLAS threads before timing.
    _ = woodbury_ridge_solve(x[:16, :64], y_target[:16, :16], w_curr[:64, :16], damping=0.1)

    t0 = time.perf_counter()
    w_auto, mse_b_auto, mse_a_auto = woodbury_ridge_solve(
        x_drifted=x,
        y_target=y_target,
        w_current=w_curr,
        damping=0.1,
        max_rel_norm=0.5,
    )
    t_woodbury = time.perf_counter() - t0

    t1 = time.perf_counter()
    w_direct, mse_b_dir, mse_a_dir = woodbury_ridge_solve(
        x_drifted=x,
        y_target=y_target,
        w_current=w_curr,
        damping=0.1,
        max_rel_norm=0.5,
        use_woodbury=False,
    )
    t_direct = time.perf_counter() - t1

    assert np.max(np.abs(w_auto - w_direct)) < 1e-6
    assert abs(mse_b_auto - mse_b_dir) < 1e-6
    assert abs(mse_a_auto - mse_a_dir) < 1e-6
    assert mse_a_auto < mse_b_auto * 0.05
    # Woodbury (96x96 Cholesky) should be substantially faster than 1536x1536 direct Cholesky.
    assert t_woodbury < t_direct * 0.5, (
        f"Expected Woodbury ({t_woodbury:.4f}s) to be >2x faster than direct ({t_direct:.4f}s)"
    )


@pytest.mark.parametrize("mode", ["ridge", "procrustes"])
def test_cross_architecture_residual_bridge_same_dim(mode: str):
    """Bridge aligns rotated, scaled, and shifted residual streams without neuron permutation."""
    rng = np.random.default_rng(7)
    n_train, n_test, d = 256, 64, 96
    latent = rng.normal(0.0, 1.0, (n_train + n_test, 32))

    # Build two mismatched residual spaces from shared semantic latents via random orthogonal maps.
    q_src, _ = np.linalg.qr(rng.normal(size=(d, 32)))
    q_dst, _ = np.linalg.qr(rng.normal(size=(d, 32)))
    shift_src = rng.normal(0.0, 0.5, (d,))
    shift_dst = rng.normal(0.0, 0.5, (d,))

    x_src_all = latent @ q_src.T + shift_src + rng.normal(0.0, 0.01, (n_train + n_test, d))
    x_dst_all = 1.8 * (latent @ q_dst.T) + shift_dst + rng.normal(0.0, 0.01, (n_train + n_test, d))

    x_src_tr, x_src_te = x_src_all[:n_train], x_src_all[n_train:]
    x_dst_tr, x_dst_te = x_dst_all[:n_train], x_dst_all[n_train:]

    bridge = fit_residual_bridge(x_src_tr, x_dst_tr, rank=32, damping=1e-2, mode=mode)

    assert bridge.B_in.shape == (d, d)
    assert bridge.B_out.shape == (d, d)
    assert np.linalg.matrix_rank(bridge.B_in) <= 32
    assert np.allclose(bridge.U_in @ bridge.V_in, bridge.B_in, atol=1e-10)
    assert np.allclose(bridge.U_out @ bridge.V_out, bridge.B_out, atol=1e-10)

    # Strong alignment error drop on train and held-out test sets.
    assert bridge.mse_src_to_dst_after < bridge.mse_src_to_dst_before * 0.05
    assert bridge.mse_dst_to_src_after < bridge.mse_dst_to_src_before * 0.05
    assert bridge.roundtrip_mse < bridge.mse_src_to_dst_before * 0.05

    pred_dst_te = bridge.transform_in(x_src_te)
    raw_te_mse = float(np.mean((x_src_te - x_dst_te) ** 2))
    aligned_te_mse = float(np.mean((pred_dst_te - x_dst_te) ** 2))
    assert aligned_te_mse < raw_te_mse * 0.05


def test_cross_architecture_residual_bridge_mismatched_dims():
    """Bridge aligns unequal hidden widths (e.g., Gemma-4 d=192 <-> Qwen4 d=256)."""
    rng = np.random.default_rng(19)
    n_train, n_test = 160, 48
    d_gemma, d_qwen, k_latent, bridge_rank = 192, 256, 36, 40

    z = rng.normal(0.0, 1.0, (n_train + n_test, k_latent))
    p_gemma = rng.normal(0.0, 1.0 / np.sqrt(k_latent), (k_latent, d_gemma))
    p_qwen = rng.normal(0.0, 1.0 / np.sqrt(k_latent), (k_latent, d_qwen))

    x_gemma = z @ p_gemma + 0.3 + rng.normal(0.0, 0.01, (n_train + n_test, d_gemma))
    x_qwen = z @ p_qwen - 0.4 + rng.normal(0.0, 0.01, (n_train + n_test, d_qwen))

    bridge = fit_residual_bridge(
        x_gemma[:n_train],
        x_qwen[:n_train],
        rank=bridge_rank,
        damping=1e-2,
        mode="ridge",
    )

    assert bridge.B_in.shape == (d_gemma, d_qwen)
    assert bridge.B_out.shape == (d_qwen, d_gemma)
    assert bridge.rank == bridge_rank
    assert np.linalg.matrix_rank(bridge.B_in) <= bridge_rank

    # Train and held-out MSE drop > 95% relative to mean-only baseline.
    assert bridge.mse_src_to_dst_after < bridge.mse_src_to_dst_before * 0.02
    assert bridge.mse_dst_to_src_after < bridge.mse_dst_to_src_before * 0.02

    pred_qwen_te = bridge.transform_in(x_gemma[n_train:])
    baseline_te = float(np.mean((x_qwen[n_train:] - np.mean(x_qwen[:n_train], axis=0)) ** 2))
    aligned_te = float(np.mean((pred_qwen_te - x_qwen[n_train:]) ** 2))
    assert aligned_te < baseline_te * 0.05

    # Round-trip Gemma -> Qwen -> Gemma reconstruction stays tight.
    recon_gemma_te = bridge.transform_out(pred_qwen_te)
    recon_err = float(np.mean((recon_gemma_te - x_gemma[n_train:]) ** 2))
    gemma_var = float(np.mean((x_gemma[n_train:] - np.mean(x_gemma[:n_train], axis=0)) ** 2))
    assert recon_err < gemma_var * 0.05


def test_streaming_sequential_align_eliminates_compounding_drift_across_6_layers():
    """Verify 6-layer sequential streaming alignment eliminates compounding residual drift."""
    rng = np.random.default_rng(2026)
    n_calib, n_eval = 96, 48
    dim = 128  # N=96 < d_in=128 exercises Woodbury on every layer.
    num_layers = 6
    residual_scale = 0.15

    x_calib = rng.normal(0.0, 1.0, (n_calib, dim))
    x_eval = rng.normal(0.0, 1.0, (n_eval, dim))

    anchor_weights = {}
    drifted_weights = {}
    layer_keys = [f"blocks.{i}.proj" for i in range(num_layers)]

    for key in layer_keys:
        w_true = rng.normal(0.0, 0.25 / np.sqrt(dim), (dim, dim))
        # Inject realistic kitbashing/merging weight perturbation per layer.
        w_drift = w_true + rng.normal(0.0, 0.06 / np.sqrt(dim), (dim, dim))
        anchor_weights[key] = w_true
        drifted_weights[key] = w_drift

    # Collect ground-truth per-layer anchor target outputs on calibration set.
    calib_acts = {"input": x_calib}
    h_true = x_calib.copy()
    for key in layer_keys:
        y_l = h_true @ anchor_weights[key]
        calib_acts[f"target:{key}"] = y_l
        h_true = h_true + residual_scale * y_l

    # Measure unaligned compounding drift across all 6 layers on calibration and held-out sets.
    def forward_stack(x0: np.ndarray, weights_map: dict[str, np.ndarray]) -> np.ndarray:
        h = x0.copy()
        for key in layer_keys:
            h = h + residual_scale * (h @ weights_map[key])
        return h

    anchor_out_calib = forward_stack(x_calib, anchor_weights)
    drifted_out_calib = forward_stack(x_calib, drifted_weights)
    unaligned_final_mse_calib = float(np.mean((anchor_out_calib - drifted_out_calib) ** 2))

    aligned_weights, stats = streaming_sequential_align(
        weights=drifted_weights,
        calibration_acts=calib_acts,
        damping=1e-2,
        max_rel_norm=0.40,
        layer_keys=layer_keys,
        residual_scale=residual_scale,
    )

    assert stats["summary"]["layers_aligned"] == num_layers
    assert stats["summary"]["total_elapsed_ms"] > 0.0
    assert len(stats["layers"]) == num_layers

    for key in layer_keys:
        layer_stat = stats["layers"][key]
        assert layer_stat["solver"] == "woodbury"
        assert layer_stat["mse_after"] < layer_stat["mse_before"] * 0.20
        assert layer_stat["mse_reduction"] > 0.0
        assert layer_stat["mse_reduction_pct"] > 80.0
        assert layer_stat["elapsed_ms"] >= 0.0

    aligned_out_calib = forward_stack(x_calib, aligned_weights)
    aligned_final_mse_calib = float(np.mean((anchor_out_calib - aligned_out_calib) ** 2))
    assert aligned_final_mse_calib < unaligned_final_mse_calib * 0.05

    # Also verify held-out evaluation drift drops significantly.
    anchor_out_eval = forward_stack(x_eval, anchor_weights)
    drifted_out_eval = forward_stack(x_eval, drifted_weights)
    aligned_out_eval = forward_stack(x_eval, aligned_weights)
    unaligned_eval_mse = float(np.mean((anchor_out_eval - drifted_out_eval) ** 2))
    aligned_eval_mse = float(np.mean((anchor_out_eval - aligned_out_eval) ** 2))
    assert aligned_eval_mse < unaligned_eval_mse * 0.40

    # Verify plugin wrapper produces identical diagnostics structure.
    plugin = WoodburyLayerAlignPlugin()
    state = ModelState(name="kitbashed_6l", weights=drifted_weights, metadata={})
    new_state = plugin.apply(
        state,
        config={"damping": 1e-2, "max_rel_norm": 0.40, "residual_scale": residual_scale},
        calibration_acts=calib_acts,
    )
    assert new_state.metadata["woodbury_align_diagnostics"]["summary"]["layers_aligned"] == 6


def test_validation_errors():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 8))
    y = rng.normal(size=(16, 4))
    w = rng.normal(size=(8, 4))

    with pytest.raises(ValueError, match="damping"):
        woodbury_ridge_solve(x, y, w, damping=0.0)

    with pytest.raises(ValueError, match="Shape mismatch"):
        woodbury_ridge_solve(x, y, rng.normal(size=(10, 4)), damping=0.1)

    with pytest.raises(ValueError, match="rank"):
        fit_residual_bridge(x, y, rank=0, damping=0.1)

    with pytest.raises(ValueError, match="Unsupported mode"):
        fit_residual_bridge(x, y, rank=4, damping=0.1, mode="invalid")
