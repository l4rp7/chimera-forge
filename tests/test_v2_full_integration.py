"""Regression & full-stack integration tests verifying all audit fixes and 10-module wiring."""

from __future__ import annotations

import pathlib

from model_factory.config import FactoryConfig
from model_factory.factory.live_paper_scout import LivePaperCandidate
from model_factory.judge.sandbox_exec import check_ast_safety
from model_factory.run_hour import run_factory_pipeline


def test_judge_sandbox_blocks_all_redteam_escape_payloads():
    payloads = [
        "x = ().__class__.__base__.__subclasses__()",
        "f = getattr(__builtins__, '__import__')('os')",
        "import importlib; importlib.import_module('os')",
        "def f(): pass\ng = f.__globals__",
        "import builtins; builtins.open('/etc/passwd')",
        "compile('import os', '<x>', 'exec')",
        "breakpoint()",
    ]
    for code in payloads:
        ok, reason = check_ast_safety(code)
        assert ok is False, f"Sandbox failed to block payload: {code}"
        assert reason is not None


def test_full_10_module_v2_pipeline_end_to_end(tmp_path: pathlib.Path):
    mock_papers = [
        LivePaperCandidate(
            arxiv_id="2612.88888",
            title="Training-Free Spectral Weight-Space Merging for Sparse MoE Models",
            summary="A zero-gradient model merging and expert routing method.",
            light="GREEN",
            score=0.92,
        )
    ]
    cfg = FactoryConfig(
        primary_model_key="qwen4_35b_a3b_fp8",
        tournament_rounds=2,
        candidates_per_round=8,
        stage2_survivors=4,
        stage3_finalists=3,
        output_dir=str(tmp_path / "full_v2_out"),
        enable_wsp_boost=True,
        seed=42,
    )
    scorecard = run_factory_pipeline(config=cfg, mock_catalog={}, mock_papers=mock_papers)

    # 1) TPU v5e-8 memory plan validated (with CPU offload for Qwen4 n-gram table)
    assert scorecard["tpu_memory_plan"]["fits_hbm"] is True
    assert scorecard["tpu_memory_plan"]["per_chip_total_gb"] < 14.5

    # 2) Full Judge directory SHA-256 lock verified
    assert scorecard["judge_integrity"]["verified"] is True
    assert len(scorecard["judge_integrity"]["digest"]) == 64

    # 3) LivePaperScout AST-validated & admitted plugin
    assert len(scorecard["admitted_scout_plugins"]) == 1

    # 4) Behavioral cards & QD MAP-Elites archive active + Successive Halving pruned candidates
    assert scorecard["behavioral_cards_count"] >= 4
    assert scorecard["qd_archive_elites"] >= 1
    assert scorecard["tournament_rounds"][0]["stage3_finalists"] <= 3
    assert (tmp_path / "full_v2_out" / "cards.json").exists()

    # 5) JEPA polisher & WSP/MSP engine ran cleanly with strict promotion/rollback gates
    assert scorecard["jepa_polish"]["steps_run"] == 20
    assert scorecard["wsp_boost"]["enabled"] is True
    assert scorecard["wsp_boost"]["structural_diff_passed"] is True

    # 6) Final champion strictly beats starting base model
    assert scorecard["final_champion"]["beat_base_model"] is True
    assert scorecard["final_champion"]["score_delta_vs_base"] > 0.0
