"""Comprehensive pytest suite for TPU v5e-8 HF/Safetensors loader and PartsBinWarehouse."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

from model_factory.runtime import (
    TPUV5E8_TOPOLOGY,
    MemoryBudgetExceededError,
    PartsBinWarehouse,
    TPUMemoryPlanner,
    load_hf_weights_lazy,
)


def test_no_torch_imported_at_module_level() -> None:
    assert "torch" not in sys.modules


def test_gemma4_26b_a4b_hbm_budget_and_sharding() -> None:
    planner = TPUMemoryPlanner(TPUV5E8_TOPOLOGY)
    plan = planner.build_plan("google/gemma-4-26B-A4B-it")

    assert plan.topology.num_chips == 8
    assert plan.topology.total_hbm_gb == 128.0
    assert plan.mesh.total_chips == 8
    assert plan.mesh.as_dict() == {"ep": 4, "tp": 2}
    assert plan.cpu_offload_modules == ()

    mem = plan.memory
    assert mem.dtype == "bfloat16"
    # 25.2B * 2 bytes / 1024^3 = ~46.9387 GiB total -> ~5.8673 GiB/chip
    assert 46.5 < mem.tpu_weights_total_gb < 47.5
    assert 5.8 < mem.tpu_weights_per_chip_gb < 6.0
    assert mem.cpu_offload_total_gb == 0.0
    assert mem.total_hbm_per_chip_gb < 14.5
    assert mem.within_safety_ceiling is True
    assert planner.validate_plan(plan) is True

    # Sharding axis assignments
    assert plan.resolve_placement("model.layers.0.mlp.experts.gate_proj.weight") == "tpu_hbm"
    assert plan.resolve_partition_spec("model.layers.0.mlp.experts.gate_proj.weight", ndim=3) == (
        "ep",
        "tp",
        None,
    )
    assert plan.resolve_partition_spec("model.layers.0.self_attn.q_proj.weight", ndim=2) == (
        "tp",
        "ep",
    )
    assert plan.resolve_partition_spec("model.layers.0.input_layernorm.weight", ndim=1) == (None,)


def test_qwen4_35b_a3b_fp8_cpu_offload_keeps_hbm_under_ceiling() -> None:
    planner = TPUMemoryPlanner()
    plan = planner.build_plan("Qwen/Qwen4-35B-A3B-FP8")

    assert plan.mesh.total_chips == 8
    assert "model.ngram_embeddings" in plan.cpu_offload_modules
    assert "model.layers.2.ngram_embeddings" in plan.cpu_offload_modules

    mem = plan.memory
    assert mem.dtype == "float8_e4m3fn"
    # 35B * 1 byte / 1024^3 = ~32.5963 GiB total -> ~4.0745 GiB/chip
    assert 32.0 < mem.tpu_weights_total_gb < 33.2
    assert 4.0 < mem.tpu_weights_per_chip_gb < 4.2
    # 20B layer-2 n-gram table in BF16 = 40e9 / 1024^3 = ~37.2529 GiB offloaded to CPU RAM
    assert 37.0 < mem.cpu_offload_total_gb < 37.6
    assert mem.total_hbm_per_chip_gb < 14.5
    assert mem.within_safety_ceiling is True
    assert planner.validate_plan(plan) is True

    # Placement check for offloaded n-gram tables vs TPU MoE experts
    assert plan.resolve_placement("model.ngram_embeddings.weight") == "cpu_ram"
    assert plan.resolve_placement("model.layers.2.ngram_embeddings.weight") == "cpu_ram"
    assert plan.resolve_partition_spec("model.layers.2.ngram_embeddings.weight", ndim=2) == (
        None,
        None,
    )
    assert plan.resolve_placement("model.layers.2.mlp.experts.up_proj.weight") == "tpu_hbm"


def test_qwen4_35b_a3b_bf16_requires_cpu_offload_to_stay_under_14_5_gb() -> None:
    planner = TPUMemoryPlanner()

    # With CPU offload enabled: fits safely under 14.5 GiB/chip
    plan_offloaded = planner.build_plan("Qwen/Qwen4-35B-A3B", dtype="bfloat16", enable_cpu_offload=True)
    assert plan_offloaded.memory.total_hbm_per_chip_gb < 14.5
    assert plan_offloaded.memory.cpu_offload_total_gb > 37.0
    assert plan_offloaded.memory.within_safety_ceiling is True

    # Without CPU offload: 35B + 20B = 55B in BF16 (~102.4 GiB -> 12.81 GiB/chip weights + runtime > 14.5)
    with pytest.raises(MemoryBudgetExceededError):
        planner.build_plan("Qwen/Qwen4-35B-A3B", dtype="bfloat16", enable_cpu_offload=False, strict=True)

    plan_no_offload = planner.build_plan(
        "Qwen/Qwen4-35B-A3B", dtype="bfloat16", enable_cpu_offload=False, strict=False
    )
    assert plan_no_offload.memory.total_hbm_per_chip_gb >= 14.5
    assert plan_no_offload.memory.within_safety_ceiling is False
    assert planner.validate_plan(plan_no_offload) is False


def test_planner_resolves_config_keys_and_rejects_unknown() -> None:
    planner = TPUMemoryPlanner()
    gemma_plan = planner.build_plan("gemma4_26b_a4b")
    qwen_plan = planner.build_plan("qwen4_35b_a3b_fp8")
    assert gemma_plan.repo_id == "google/gemma-4-26B-A4B-it"
    assert qwen_plan.repo_id == "Qwen/Qwen4-35B-A3B-FP8"

    with pytest.raises(ValueError, match="Unsupported model"):
        planner.build_plan("unknown-org/nonexistent-999B")


def test_load_hf_weights_lazy_synthetic_fallback_and_determinism() -> None:
    w1 = load_hf_weights_lazy(
        "Qwen/Qwen4-35B-A3B-FP8",
        allow_network=False,
        synthetic_fallback=True,
        synthetic_layers=4,
        synthetic_hidden_dim=32,
        seed=123,
    )
    w2 = load_hf_weights_lazy(
        "Qwen/Qwen4-35B-A3B-FP8",
        allow_network=False,
        synthetic_fallback=True,
        synthetic_layers=4,
        synthetic_hidden_dim=32,
        seed=123,
    )

    assert w1.is_synthetic is True
    assert w1.backend == "synthetic_lazy"
    assert w1.layer_indices() == [0, 1, 2, 3]
    assert "model.layers.2.ngram_embeddings.weight" in w1

    # Deterministic tensor generation
    t1 = w1.get_tensor("model.layers.2.self_attn.q_proj.weight")
    t2 = w2.get_tensor("model.layers.2.self_attn.q_proj.weight")
    assert t1.shape == (32, 32)
    np.testing.assert_array_equal(t1, t2)

    # Layer-by-layer streaming honors CPU-offload filter
    layer2_tpu = w1.get_layer(2, include_cpu_offloaded=False)
    assert "model.layers.2.ngram_embeddings.weight" not in layer2_tpu
    assert "model.layers.2.self_attn.q_proj.weight" in layer2_tpu

    layer2_all = w1.get_layer(2, include_cpu_offloaded=True)
    assert "model.layers.2.ngram_embeddings.weight" in layer2_all

    # Strict offline without fallback raises
    with pytest.raises(FileNotFoundError):
        load_hf_weights_lazy("google/gemma-4-26B-A4B-it", allow_network=False, synthetic_fallback=False)


def test_load_hf_weights_lazy_from_local_npz(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "gemma_ckpt"
    ckpt_dir.mkdir()
    q_w = np.ones((16, 16), dtype=np.float32) * 0.5
    o_w = np.eye(16, dtype=np.float32)
    np.savez(
        ckpt_dir / "shard_00001.npz",
        **{
            "model.layers.0.self_attn.q_proj.weight": q_w,
            "model.layers.0.self_attn.o_proj.weight": o_w,
        },
    )

    weights = load_hf_weights_lazy(
        "google/gemma-4-26B-A4B-it",
        local_dir=ckpt_dir,
        allow_network=False,
        synthetic_fallback=False,
    )
    assert weights.is_synthetic is False
    assert weights.backend == "npz_lazy"
    assert weights.layer_indices() == [0]
    layer0 = weights.get_layer(0)
    np.testing.assert_allclose(layer0["model.layers.0.self_attn.q_proj.weight"], q_w)
    np.testing.assert_allclose(layer0["model.layers.0.self_attn.o_proj.weight"], o_w)


def test_parts_bin_warehouse_streaming_eviction_and_winner_promotion(tmp_path: Path) -> None:
    # Tiny active buffer cap to test LRU eviction deterministically (~120 KB)
    warehouse = PartsBinWarehouse(
        max_active_buffer_gb=120_000 / (1024**3),
        storage_dir=tmp_path / "parts_bin",
    )

    gemma_entry = warehouse.load_donor(
        "donor_gemma4",
        "google/gemma-4-26B-A4B-it",
        synthetic_layers=4,
        synthetic_hidden_dim=32,
        seed=7,
    )
    qwen_entry = warehouse.load_donor(
        "donor_qwen4",
        "Qwen/Qwen4-35B-A3B-FP8",
        synthetic_layers=4,
        synthetic_hidden_dim=32,
        seed=11,
    )

    assert gemma_entry.is_promoted_winner is False
    assert qwen_entry.is_promoted_winner is False
    # Loading donors must NOT populate the active TPU buffer eagerly
    assert warehouse.active_buffer.current_bytes == 0
    assert warehouse.stats()["stream_count"] == 0

    # Stream only layer 2 of Qwen4 (CPU-offloaded n-gram table excluded by default)
    qwen_l2 = warehouse.stream_layer("donor_qwen4", 2)
    assert "model.layers.2.self_attn.q_proj.weight" in qwen_l2
    assert "model.layers.2.ngram_embeddings.weight" not in qwen_l2
    assert warehouse.active_buffer.current_bytes > 0

    # Stream multiple layers to trigger bounded LRU eviction
    for idx in range(4):
        warehouse.stream_layer("donor_gemma4", idx)
    assert warehouse.active_buffer.eviction_count >= 1
    assert warehouse.active_buffer.current_bytes <= warehouse.active_buffer.max_bytes

    # Promote a merged tournament winner (in-memory CPU RAM)
    gemma_l0 = warehouse.stream_layer("donor_gemma4", 0)
    qwen_l0 = warehouse.stream_layer("donor_qwen4", 0)
    merged_l0 = {
        name: 0.6 * gemma_l0[name] + 0.4 * qwen_l0[name]
        for name in gemma_l0
        if name in qwen_l0 and gemma_l0[name].shape == qwen_l0[name].shape
    }

    winner = warehouse.promote_winner(
        winner_id="round1_champ_alpha",
        tensors=merged_l0,
        parent_ids=("donor_gemma4", "donor_qwen4"),
        score=0.914,
        base_repo_id="google/gemma-4-26B-A4B-it",
        persist_to_disk=False,
        metadata={"round": 1, "merge_op": "ties_dare"},
    )
    assert winner.is_promoted_winner is True
    assert winner.parent_ids == ("donor_gemma4", "donor_qwen4")
    assert winner.score == pytest.approx(0.914)
    assert warehouse.list_models(winners_only=True) == ["round1_champ_alpha"]

    # Stream layer 0 back from the newly promoted winner and verify exact numerical match
    streamed_winner_l0 = warehouse.stream_layer("round1_champ_alpha", 0)
    for k, expected in merged_l0.items():
        np.testing.assert_allclose(streamed_winner_l0[k], expected)

    # Also test persisted winner promotion (disk mmap / npz fallback)
    persisted_winner = warehouse.promote_winner(
        winner_id="round2_champ_beta",
        tensors=merged_l0,
        parent_ids=("round1_champ_alpha", "donor_qwen4"),
        score=0.942,
        persist_to_disk=True,
    )
    assert persisted_winner.storage_mode in {"safetensors_mmap", "npz_lazy"}
    assert set(warehouse.list_models(winners_only=True)) == {
        "round1_champ_alpha",
        "round2_champ_beta",
    }
    streamed_persisted = warehouse.stream_layer("round2_champ_beta", 0)
    np.testing.assert_allclose(
        streamed_persisted["model.layers.0.self_attn.q_proj.weight"],
        merged_l0["model.layers.0.self_attn.q_proj.weight"],
    )

    # Release active buffer
    released = warehouse.release_active_buffer()
    assert released >= 1
    assert warehouse.active_buffer.current_bytes == 0
    warehouse.close()
