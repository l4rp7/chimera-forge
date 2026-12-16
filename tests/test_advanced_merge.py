"""Comprehensive pytest suite for model_factory.plugins.advanced_merge."""

from __future__ import annotations

import numpy as np
import pytest

from model_factory.plugins.advanced_merge import (
    compute_merge_telemetry,
    della_merge,
    layer_splice,
    moe_router_blend,
    slerp_merge,
)


# ---------------------------------------------------------------------------
# 1. SLERP Merge Tests
# ---------------------------------------------------------------------------


def test_slerp_endpoints_tensor_and_dict():
    rng = np.random.default_rng(10)
    a = rng.normal(0.0, 1.0, (8, 8)).astype(np.float32)
    b = rng.normal(0.0, 1.0, (8, 8)).astype(np.float32)

    out_0 = slerp_merge(a, b, 0.0)
    out_1 = slerp_merge(a, b, 1.0)
    assert np.allclose(out_0, a)
    assert np.allclose(out_1, b)
    assert out_0.dtype == np.float32

    dict_a = {"l0": a, "only_a": np.ones(4, dtype=np.float32)}
    dict_b = {"l0": b}
    merged_0 = slerp_merge(dict_a, dict_b, 0.0)
    merged_1 = slerp_merge(dict_a, dict_b, 1.0)
    assert np.allclose(merged_0["l0"], a)
    assert np.allclose(merged_1["l0"], b)
    assert np.allclose(merged_1["only_a"], dict_a["only_a"])


def test_slerp_preserves_norm_on_orthogonal_vectors():
    a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)

    mid = slerp_merge(a, b, 0.5)
    assert np.isclose(np.linalg.norm(mid), 1.0, atol=1e-6)
    expected = np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0])
    assert np.allclose(mid, expected, atol=1e-6)


def test_slerp_collinear_and_zero_norm_fallback_stability():
    base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    # Nearly collinear (tiny perturbation)
    near_collinear = base * 2.0 + np.array([1e-9, 0.0, 0.0, 0.0])
    out_near = slerp_merge(base, near_collinear, 0.5)
    assert np.all(np.isfinite(out_near))
    assert np.allclose(out_near, 0.5 * base + 0.5 * near_collinear, atol=1e-6)

    # Exact anti-collinear
    anti = -base
    out_anti = slerp_merge(base, anti, 0.25)
    assert np.all(np.isfinite(out_anti))
    assert np.allclose(out_anti, 0.75 * base + 0.25 * anti, atol=1e-6)

    # Zero-norm vector fallback
    zeros = np.zeros_like(base)
    out_zero = slerp_merge(zeros, base, 0.4)
    assert np.all(np.isfinite(out_zero))
    assert np.allclose(out_zero, 0.4 * base, atol=1e-6)


def test_slerp_validation_errors():
    with pytest.raises(ValueError, match="shape mismatch"):
        slerp_merge(np.zeros((2, 3)), np.zeros((3, 2)), 0.5)
    with pytest.raises(TypeError):
        slerp_merge({"a": np.zeros(2)}, np.zeros(2), 0.5)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. DELLA-Merging Tests
# ---------------------------------------------------------------------------


def test_della_magnitude_aware_sparsity_and_unbiased_rescaling():
    n = 4000
    base = {"w": np.zeros(n, dtype=np.float64)}
    # First half: large magnitudes (10.0); second half: small magnitudes (0.01)
    tv_arr = np.concatenate([np.full(n // 2, 10.0), np.full(n // 2, 0.01)])
    tv = {"w": tv_arr}

    merged = della_merge(
        base=base,
        task_vectors=[tv],
        scales=[1.0],
        drop_rate=0.5,
        epsilon=0.3,
        seed=123,
    )
    w = merged["w"]
    large_keep_rate = float(np.mean(w[: n // 2] != 0.0))
    small_keep_rate = float(np.mean(w[n // 2 :] != 0.0))

    # MAGRUDE: large magnitudes must survive at a significantly higher rate than small magnitudes.
    assert large_keep_rate > small_keep_rate + 0.15
    # Overall sparsity should be close to drop_rate=0.5.
    overall_drop_rate = float(np.mean(w == 0.0))
    assert 0.42 <= overall_drop_rate <= 0.58

    # Unbiased expectation across multiple seeds for large-magnitude entries.
    trials = [
        della_merge(base, [tv], [1.0], drop_rate=0.5, epsilon=0.2, seed=s)["w"]
        for s in range(60)
    ]
    mean_est = np.mean(trials, axis=0)
    assert np.isclose(float(np.mean(mean_est[: n // 2])), 10.0, rtol=0.05)


def test_della_sign_election_and_disjoint_mean():
    base = {"w": np.zeros(4, dtype=np.float64)}
    # Two strong positive task vectors and one weaker negative dissenter -> elected sign is +1
    tv1 = {"w": np.array([2.0, 2.0, -4.0, -4.0])}
    tv2 = {"w": np.array([4.0, 4.0, -2.0, -2.0])}
    tv3 = {"w": np.array([-1.0, -1.0, 1.0, 1.0])}

    # drop_rate=0.0 isolates sign election & disjoint mean deterministically
    merged = della_merge(
        base=base,
        task_vectors=[tv1, tv2, tv3],
        scales=[1.0, 1.0, 1.0],
        drop_rate=0.0,
        epsilon=0.0,
        seed=7,
    )
    # Positive indices: mean of (2.0, 4.0) = 3.0 (dissenting -1.0 excluded)
    # Negative indices: mean of (-4.0, -2.0) = -3.0 (dissenting +1.0 excluded)
    expected = np.array([3.0, 3.0, -3.0, -3.0])
    assert np.allclose(merged["w"], expected, atol=1e-6)


def test_della_edge_cases_and_determinism():
    base = {"w": np.ones((4, 4), dtype=np.float32)}
    tv = {"w": np.full((4, 4), 0.5, dtype=np.float32)}

    m1 = della_merge(base, [tv], [1.0], drop_rate=0.4, epsilon=0.1, seed=99)
    m2 = della_merge(base, [tv], [1.0], drop_rate=0.4, epsilon=0.1, seed=99)
    assert np.array_equal(m1["w"], m2["w"])
    assert m1["w"].dtype == np.float32

    # drop_rate=1.0 returns unchanged base
    m_full_drop = della_merge(base, [tv], [1.0], drop_rate=1.0, epsilon=0.0, seed=1)
    assert np.allclose(m_full_drop["w"], base["w"])

    # Empty task_vectors returns base copy
    m_empty = della_merge(base, [], [], drop_rate=0.3, epsilon=0.1, seed=1)
    assert np.allclose(m_empty["w"], base["w"])

    with pytest.raises(ValueError, match="length"):
        della_merge(base, [tv], [1.0, 2.0])
    with pytest.raises(ValueError, match="drop_rate"):
        della_merge(base, [tv], [1.0], drop_rate=1.5)
    with pytest.raises(ValueError, match="epsilon"):
        della_merge(base, [tv], [1.0], drop_rate=0.3, epsilon=-0.1)


# ---------------------------------------------------------------------------
# 3. MoE Router Blend Tests
# ---------------------------------------------------------------------------


def test_moe_router_blend_preserves_row_norms_and_high_entropy():
    rng = np.random.default_rng(42)
    # Create two well-conditioned orthogonal-ish router matrices (8 experts, 32 dim)
    q1, _ = np.linalg.qr(rng.standard_normal((32, 8)))
    q2, _ = np.linalg.qr(rng.standard_normal((32, 8)))
    scales_1 = np.linspace(0.8, 1.6, 8)[:, None]
    scales_2 = np.linspace(1.2, 2.0, 8)[:, None]
    r1 = (q1.T * scales_1).astype(np.float32)
    r2 = (q2.T * scales_2).astype(np.float32)

    blended, telemetry = moe_router_blend([r1, r2], [0.7, 0.3])

    assert blended.shape == (8, 32)
    assert blended.dtype == np.float32
    expected_norms = 0.7 * np.linalg.norm(r1, axis=1) + 0.3 * np.linalg.norm(r2, axis=1)
    actual_norms = np.linalg.norm(blended, axis=1)
    assert np.allclose(actual_norms, expected_norms, rtol=1e-5)
    assert telemetry["max_row_norm_rel_error"] < 1e-6
    assert telemetry["normalized_entropy_after"] >= 0.85
    assert telemetry["collapse_mitigated"] is False


def test_moe_router_blend_mitigates_router_collapse():
    # Construct severely collapsed routers where expert 0 dominates with huge norm
    # and all other experts point in nearly the same direction.
    d_model = 32
    n_experts = 8
    base_dir = np.zeros(d_model, dtype=np.float64)
    base_dir[0] = 1.0

    r_collapsed = np.tile(base_dir, (n_experts, 1))
    r_collapsed[0] *= 25.0  # Extreme norm dominance triggers softmax collapse
    r_collapsed[1:] *= 1.0

    blended, telemetry = moe_router_blend([r_collapsed, r_collapsed], [0.5, 0.5], min_entropy_ratio=0.85)

    assert telemetry["collapse_mitigated"] is True
    assert telemetry["normalized_entropy_before"] < 0.85
    assert telemetry["normalized_entropy_after"] > telemetry["normalized_entropy_before"]
    # Row-wise target norms must still be preserved after anti-collapse stabilization.
    expected_norms = np.linalg.norm(r_collapsed, axis=1)
    assert np.allclose(np.linalg.norm(blended, axis=1), expected_norms, rtol=1e-5)


def test_moe_router_blend_validation_errors():
    r1 = np.ones((4, 8))
    r2 = np.ones((4, 16))
    with pytest.raises(ValueError, match="non-empty"):
        moe_router_blend([], [])
    with pytest.raises(ValueError, match="length"):
        moe_router_blend([r1], [0.5, 0.5])
    with pytest.raises(ValueError, match="non-negative"):
        moe_router_blend([r1], [-1.0])
    with pytest.raises(ValueError, match="shape mismatch"):
        moe_router_blend([r1, r2], [0.5, 0.5])


# ---------------------------------------------------------------------------
# 4. Layer Splice Tests
# ---------------------------------------------------------------------------


def test_layer_splice_exact_and_prefix_keys_with_telemetry():
    donor_a = {
        "layers.0.attn": np.full((4, 4), 1.0, dtype=np.float32),
        "layers.0.mlp": np.full((4, 4), 2.0, dtype=np.float32),
        "layers.1.attn": np.full((4, 4), 3.0, dtype=np.float32),
        "head": np.full((4, 2), 4.0, dtype=np.float32),
    }
    donor_b = {
        "layers.0.attn": np.full((4, 4), -1.0, dtype=np.float32),
        "layers.0.mlp": np.full((4, 4), -2.0, dtype=np.float32),
        "layers.1.attn": np.full((4, 4), -3.0, dtype=np.float32),
        "head": np.full((4, 2), -4.0, dtype=np.float32),
    }

    spliced, telemetry = layer_splice(
        donors={"a": donor_a, "b": donor_b},
        layer_map={
            "layers.0": "a",      # prefix splice (2 tensors)
            "layers.1.attn": "b", # exact splice (1 tensor)
            "head": "a",          # exact splice (1 tensor)
        },
    )

    assert set(spliced.keys()) == {"layers.0.attn", "layers.0.mlp", "layers.1.attn", "head"}
    assert np.allclose(spliced["layers.0.attn"], donor_a["layers.0.attn"])
    assert np.allclose(spliced["layers.0.mlp"], donor_a["layers.0.mlp"])
    assert np.allclose(spliced["layers.1.attn"], donor_b["layers.1.attn"])
    assert np.allclose(spliced["head"], donor_a["head"])

    assert telemetry["num_tensors"] == 4
    assert telemetry["total_params"] == 16 + 16 + 16 + 8
    assert telemetry["donor_counts"] == {"a": 3, "b": 1}
    assert np.isclose(telemetry["donor_param_fractions"]["a"], 40 / 56)
    assert np.isclose(telemetry["donor_param_fractions"]["b"], 16 / 56)
    assert telemetry["boundary_transitions"] == 1


def test_layer_splice_validation_errors():
    donor_a = {"l0": np.ones((4, 4)), "l1": np.ones((4, 4))}
    donor_bad_shape = {"l0": np.ones((4, 4)), "l1": np.ones((4, 8))}
    donor_nan = {"l0": np.array([[np.nan, 1.0], [1.0, 1.0]])}

    with pytest.raises(KeyError, match="Unknown donor"):
        layer_splice({"a": donor_a}, {"l0": "missing"})
    with pytest.raises(KeyError, match="not found"):
        layer_splice({"a": donor_a}, {"l99": "a"})
    with pytest.raises(ValueError, match="Shape mismatch"):
        layer_splice({"a": donor_a, "b": donor_bad_shape}, {"l0": "a", "l1": "b"})
    with pytest.raises(ValueError, match="Non-finite"):
        layer_splice({"bad": donor_nan}, {"l0": "bad"})


# ---------------------------------------------------------------------------
# 5. Merge Telemetry Tests
# ---------------------------------------------------------------------------


def test_compute_merge_telemetry_identity_and_analytic_shifts():
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 1.0, (16, 16))
    base = {"l0": w, "bias": np.ones(16)}

    # Identical weights -> zero shift, unit cosine, zero effective rank delta
    t_same = compute_merge_telemetry(base, base)
    assert np.isclose(t_same["relative_l2_shift"], 0.0, atol=1e-12)
    assert np.isclose(t_same["cosine_similarity"], 1.0, atol=1e-12)
    assert np.isclose(t_same["effective_rank"]["delta_mean"], 0.0, atol=1e-12)
    assert t_same["shared_tensors"] == 2

    # Analytic 90-degree shift on a 1D tensor: base=[3, 0], merged=[0, 4]
    # ||diff|| = 5, ||base|| = 3 -> rel_l2 = 5/3, cos = 0.0
    t_orth = compute_merge_telemetry(np.array([3.0, 0.0]), np.array([0.0, 4.0]))
    assert np.isclose(t_orth["relative_l2_shift"], 5.0 / 3.0, atol=1e-6)
    assert np.isclose(t_orth["cosine_similarity"], 0.0, atol=1e-6)


def test_compute_merge_telemetry_effective_rank_accuracy():
    # Rank-1 matrix has effective rank == 1.0; Identity matrix I_8 has effective rank == 8.0
    u = np.ones((8, 1), dtype=np.float64)
    rank1 = u @ u.T
    eye8 = np.eye(8, dtype=np.float64)

    telemetry = compute_merge_telemetry({"w": rank1}, {"w": eye8})
    er = telemetry["effective_rank"]
    assert np.isclose(er["base_mean"], 1.0, atol=1e-6)
    assert np.isclose(er["merged_mean"], 8.0, atol=1e-6)
    assert np.isclose(er["delta_mean"], 7.0, atol=1e-6)
    assert np.isclose(er["per_layer"]["w"]["merged_effective_rank"], 8.0, atol=1e-6)


def test_compute_merge_telemetry_shape_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_merge_telemetry({"w": np.zeros((2, 2))}, {"w": np.zeros((2, 3))})
