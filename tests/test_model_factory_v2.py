"""End-to-end verification tests for Model Factory V2."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from model_factory.config import FactoryConfig, KaggleAPIRouter
from model_factory.factory.paper_scout import PaperCandidate, smoke_test_plugin_code
from model_factory.factory.wsp_booster import WSPBooster
from model_factory.judge.exams import ExamMaker, TournamentJudge, judge_integrity_hash
from model_factory.plugins.layer_align import solve_ridge_layer_update
from model_factory.plugins.merge_ops import ModelState
from model_factory.run_hour import build_synthetic_v2_parts_bin, run_factory_pipeline


def test_kaggle_api_router_selects_heavy_and_fast_and_enforces_budget():
    mock_catalog = {
        "deepseek-ai/deepseek-v4-flash": lambda p: "fast_ok",
        "deepseek-ai/deepseek-v4-pro": lambda p: "heavy_ok",
        "google/gemini-3-pro": lambda p: "gem_ok",
    }
    cfg = FactoryConfig(daily_api_budget_usd=0.50)
    router = KaggleAPIRouter(cfg, mock_catalog=mock_catalog)
    assert router.heavy_model_id == "deepseek-ai/deepseek-v4-pro"
    assert router.fast_model_id == "deepseek-ai/deepseek-v4-flash"
    assert router.prompt("hello", tier="heavy", estimated_cost_usd=0.30) == "heavy_ok"
    assert router.prompt("hello", tier="fast", estimated_cost_usd=0.30) is None  # Over $0.50 budget


def test_ridge_layer_alignment_reduces_activation_mse():
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, (64, 16))
    w_true = rng.normal(0.0, 0.3, (16, 16))
    w_drifted = w_true + rng.normal(0.0, 0.04, (16, 16))
    y_target = x @ w_true

    _, mse_before, mse_after = solve_ridge_layer_update(
        x_drifted=x,
        y_target=y_target,
        w_current=w_drifted,
        damping=0.05,
        max_rel_norm=0.25,
    )
    assert mse_after < mse_before * 0.25


def test_paper_scout_smoke_test_rejects_bad_and_accepts_good_plugin(tmp_path: pathlib.Path):
    good = tmp_path / "good_plugin.py"
    good.write_text(
        "def apply_weights(weights, config):\n"
        "    return {k: v * 0.99 for k, v in weights.items()}\n",
        encoding="utf-8",
    )
    ok_good, _, _ = smoke_test_plugin_code(good)
    assert ok_good is True

    bad = tmp_path / "bad_plugin.py"
    bad.write_text(
        "import numpy as np\n"
        "def apply_weights(weights, config):\n"
        "    return {k: v * np.nan for k, v in weights.items()}\n",
        encoding="utf-8",
    )
    ok_bad, _, _ = smoke_test_plugin_code(bad)
    assert ok_bad is False


def test_wsp_booster_rejects_overlapping_calibration_and_heldout_ids():
    parts, calib = build_synthetic_v2_parts_bin(seed=11)
    suite = ExamMaker(seed=11).build_fresh_suite(n_math=4, n_logic=4)
    judge = TournamentJudge(parts["gemma4_26b_a4b_base"], calib, suite)
    champ = ModelState("champ", parts["gemma4_26b_a4b_base"], {})
    score = judge.evaluate_candidate(champ)

    wsp = WSPBooster(judge)
    with pytest.raises(ValueError, match="overlap"):
        wsp.boost(champ, score, calib, {"math_0", "calib_1"}, {"math_0", "logic_0"})


def test_full_v2_pipeline_end_to_end_beats_base_and_exports_artifacts(tmp_path: pathlib.Path):
    assert len(judge_integrity_hash()) == 64
    mock_papers = [
        PaperCandidate(
            arxiv_id="2612.99999",
            title="Training-Free Spectral Weight-Space Merging for Sparse MoE",
            summary="A zero-gradient model merging trick that shrinks noisy singular values.",
            light="GREEN",
        )
    ]
    cfg = FactoryConfig(
        tournament_rounds=2,
        candidates_per_round=6,
        output_dir=str(tmp_path / "champion_out"),
        enable_wsp_boost=True,
        seed=42,
    )
    scorecard = run_factory_pipeline(config=cfg, mock_catalog={}, mock_papers=mock_papers)

    assert len(scorecard["admitted_scout_plugins"]) == 1
    assert scorecard["final_champion"]["final_score"] >= scorecard["base_model_score"]
    assert scorecard["wsp_boost"]["enabled"] is True
    assert (tmp_path / "champion_out" / "scorecard.json").exists()
    assert (tmp_path / "champion_out" / "champion_weights.npz").exists()
