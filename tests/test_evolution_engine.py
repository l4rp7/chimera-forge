"""Comprehensive pytest suite for the Quality-Diversity Tournament Evolution Engine."""

from __future__ import annotations

import json
import pathlib
from typing import Dict, List

import numpy as np
import pytest

from model_factory.factory.builder import ModelBuilder, ModelRecipe
from model_factory.factory.evolution_engine import (
    AdaptiveMutator,
    BehavioralCardIndex,
    QualityDiversityArchive,
    SuccessiveHalvingScheduler,
)
from model_factory.judge.exams import CandidateScore, ExamMaker, TournamentJudge
from model_factory.run_hour import build_synthetic_v2_parts_bin


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_score(
    name: str,
    final_score: float,
    drift_penalty: float = 0.02,
    stage3_score: float = 0.75,
    sanity_ok: bool = True,
    missed_ids: List[str] | None = None,
) -> CandidateScore:
    return CandidateScore(
        name=name,
        stage_reached=3 if sanity_ok else 1,
        sanity_ok=sanity_ok,
        stage2_score=round(min(1.0, final_score + 0.05), 4),
        stage3_score=round(stage3_score, 4),
        drift_penalty=round(drift_penalty, 4),
        final_score=round(final_score, 4),
        missed_ids=list(missed_ids or []),
    )


def _make_recipe(
    recipe_id: str,
    merge_method: str = "ties",
    mix_parts: List[Dict[str, object]] | None = None,
    trim_density: float = 0.4,
    align_damping: float = 0.1,
    align_max_rel_norm: float = 0.15,
    scout_plugins: List[Dict[str, object]] | None = None,
) -> ModelRecipe:
    return ModelRecipe(
        recipe_id=recipe_id,
        base_model="gemma4_26b_a4b_base",
        mix_parts=mix_parts
        if mix_parts is not None
        else [
            {"name": "gemma4_26b_a4b_coder", "weight": 0.4},
            {"name": "gemma4_26b_a4b_reasoner", "weight": 0.35},
        ],
        merge_method=merge_method,
        trim_density=trim_density,
        enable_layer_align=True,
        align_damping=align_damping,
        align_max_rel_norm=align_max_rel_norm,
        scout_plugins=list(scout_plugins or []),
    )


# ---------------------------------------------------------------------------
# 1. BehavioralCardIndex tests
# ---------------------------------------------------------------------------


def test_behavioral_card_index_computes_signatures_and_retrieves_complementary_parts():
    parts_bin, calib = build_synthetic_v2_parts_bin(d_model=16, n_layers=3, n_calib=24, seed=7)
    probes = calib["input"][:12]

    index = BehavioralCardIndex(probe_inputs=probes, signature_dim=24, seed=7)
    cards = index.index_parts_bin(
        parts_bin,
        domain_scores_map={
            "gemma4_26b_a4b_coder": {"code": 0.92, "math": 0.55},
            "gemma4_26b_a4b_reasoner": {"code": 0.50, "math": 0.94},
        },
    )

    assert set(cards.keys()) == set(parts_bin.keys())
    for card in cards.values():
        sig = np.asarray(card.signature, dtype=np.float64)
        assert sig.shape == (24,)
        assert np.all(np.isfinite(sig))
        assert np.isclose(np.linalg.norm(sig), 1.0, atol=1e-5)
        assert set(card.layer_norms.keys()) == {"layer_0", "layer_1", "layer_2"}

    # Construct a target weakness pointing directly toward the reasoner's behavioral delta from base.
    base_sig = np.asarray(index.cards["gemma4_26b_a4b_base"].signature)
    reasoner_sig = np.asarray(index.cards["gemma4_26b_a4b_reasoner"].signature)
    weakness_delta = reasoner_sig - base_sig

    matches = index.retrieve_complementary(
        target_weakness=weakness_delta,
        top_k=2,
        reference_part="gemma4_26b_a4b_base",
    )
    assert len(matches) == 2
    assert matches[0][0] == "gemma4_26b_a4b_reasoner"
    assert matches[0][1] > 0.999
    assert all(name != "gemma4_26b_a4b_base" for name, _ in matches)

    # Direct signature retrieval with explicit exclusion
    direct = index.retrieve_complementary(
        target_weakness=index.cards["gemma4_26b_a4b_coder"].signature,
        top_k=2,
        exclude={"gemma4_26b_a4b_base"},
    )
    assert direct[0][0] == "gemma4_26b_a4b_coder"
    assert direct[0][1] > 0.999


def test_behavioral_card_index_json_roundtrip(tmp_path: pathlib.Path):
    parts_bin, calib = build_synthetic_v2_parts_bin(d_model=16, n_layers=2, n_calib=16, seed=13)
    index = BehavioralCardIndex(probe_inputs=calib["input"], signature_dim=16, seed=13)
    index.index_parts_bin(
        parts_bin,
        domain_scores_map={"gemma4_26b_a4b_coder": {"code": 0.88}},
    )

    saved_path = index.save(tmp_path)
    assert saved_path == tmp_path / "cards.json"
    assert saved_path.exists()

    raw_json = json.loads(saved_path.read_text(encoding="utf-8"))
    assert raw_json["signature_dim"] == 16
    assert set(raw_json["cards"].keys()) == set(parts_bin.keys())

    reloaded = BehavioralCardIndex.load(saved_path)
    assert reloaded.signature_dim == index.signature_dim
    assert set(reloaded.cards.keys()) == set(index.cards.keys())
    for name in index.cards:
        assert np.allclose(reloaded.cards[name].signature, index.cards[name].signature)
        assert reloaded.cards[name].layer_norms == index.cards[name].layer_norms
        assert reloaded.cards[name].domain_scores == index.cards[name].domain_scores

    query = np.asarray(index.cards["gemma4_26b_a4b_reasoner"].signature)
    assert reloaded.retrieve_complementary(query, top_k=3) == index.retrieve_complementary(query, top_k=3)


# ---------------------------------------------------------------------------
# 2. SuccessiveHalvingScheduler tests
# ---------------------------------------------------------------------------


def test_successive_halving_scheduler_filters_stages_and_limits_compute():
    candidates = [_make_recipe(f"cand_{i}") for i in range(12)]
    # cand_0 fails sanity; cand_1..cand_11 have distinct scores across stages
    s1_scores = {f"cand_{i}": (i != 0, float(i) * 0.08) for i in range(12)}
    # Among top 5 from stage 1 (cand_11, cand_10, cand_9, cand_8, cand_7), stage 2 re-ranks them
    s2_scores = {
        "cand_7": 0.91,
        "cand_8": 0.40,
        "cand_9": 0.85,
        "cand_10": 0.95,
        "cand_11": 0.50,
    }
    # Top 2 from stage 2 should be cand_10 and cand_7
    s3_scores = {
        "cand_10": _make_score("cand_10", 0.88),
        "cand_7": _make_score("cand_7", 0.93),
    }

    scheduler = SuccessiveHalvingScheduler(k1=5, k2=2)
    result = scheduler.run(
        candidates=candidates,
        stage1_fn=lambda r: s1_scores[r.recipe_id],
        stage2_fn=lambda r: s2_scores[r.recipe_id],
        stage3_fn=lambda r: s3_scores[r.recipe_id],
    )

    assert result.eval_counts == {"stage1": 12, "stage2": 5, "stage3": 2}
    assert len(result.stage1_survivors) == 5
    assert len(result.stage2_survivors) == 2
    assert [r.recipe_id for r, _ in result.finalists] == ["cand_7", "cand_10"]
    assert "cand_0" in result.stage_reports[0].eliminated_ids
    assert result.stage_reports[1].survivors == 2


def test_successive_halving_handles_all_invalid_and_validates_params():
    with pytest.raises(ValueError):
        SuccessiveHalvingScheduler(k1=2, k2=4)

    scheduler = SuccessiveHalvingScheduler(k1=4, k2=2)
    cands = [_make_recipe("bad_0"), _make_recipe("bad_1")]
    res = scheduler.run(
        candidates=cands,
        stage1_fn=lambda _: (False, float("nan")),
        stage2_fn=lambda _: 1.0,
        stage3_fn=lambda _: 1.0,
    )
    assert res.finalists == []
    assert res.eval_counts == {"stage1": 2, "stage2": 0, "stage3": 0}


def test_successive_halving_with_builder_and_judge():
    parts_bin, calib = build_synthetic_v2_parts_bin(d_model=16, n_layers=2, n_calib=24, seed=19)
    suite = ExamMaker(seed=19).build_fresh_suite(n_math=4, n_logic=4)
    judge = TournamentJudge(parts_bin["gemma4_26b_a4b_base"], calib, suite)
    builder = ModelBuilder(parts_bin)

    recipes = [
        _make_recipe(f"r0_{i}", merge_method="ties" if i % 2 == 0 else "dare", trim_density=0.3 + 0.08 * i)
        for i in range(6)
    ]
    scheduler = SuccessiveHalvingScheduler(k1=3, k2=2)
    res = scheduler.run_tournament_round(recipes, builder, judge, calib, seed=19)

    assert res.eval_counts == {"stage1": 6, "stage2": 3, "stage3": 2}
    assert len(res.finalists) == 2
    assert res.finalists[0][1].final_score >= res.finalists[1][1].final_score


# ---------------------------------------------------------------------------
# 3. QualityDiversityArchive tests
# ---------------------------------------------------------------------------


def test_qd_archive_maintains_cell_diversity_and_updates_stronger_elites():
    archive = QualityDiversityArchive(regression_tolerance=0.0)

    gen0 = [
        (_make_recipe("m_ties_weak", merge_method="ties"), _make_score("m_ties_weak", 0.72, drift_penalty=0.05)),
        (_make_recipe("m_ties_strong", merge_method="ties"), _make_score("m_ties_strong", 0.81, drift_penalty=0.03)),
        (_make_recipe("l_dare", merge_method="dare"), _make_score("l_dare", 0.78, drift_penalty=0.01)),
        (_make_recipe("b_ties", merge_method="ties"), _make_score("b_ties", 0.75, drift_penalty=0.02)),
    ]
    accs = {
        "m_ties_weak": {"math": 0.90, "logic": 0.60},
        "m_ties_strong": {"math": 0.92, "logic": 0.62},
        "l_dare": {"math": 0.60, "logic": 0.90},
        "b_ties": {"math": 0.78, "logic": 0.77},
    }

    res0 = archive.commit_generation(generation=0, evaluated=gen0, domain_accuracies_map=accs)
    assert res0.accepted is True
    assert res0.rolled_back is False
    assert len(archive.cells) == 3
    assert ("math_specialist", "ties") in archive.cells
    assert ("logic_specialist", "dare") in archive.cells
    assert ("balanced", "ties") in archive.cells
    # Stronger candidate won the ("math_specialist", "ties") cell
    assert archive.cells[("math_specialist", "ties")].recipe.recipe_id == "m_ties_strong"
    assert archive.best_score() == 0.81

    # Pareto front on (final_score, -drift_penalty): m_ties_strong (0.81, 0.03) and l_dare (0.78, 0.01) are non-dominated
    front_ids = {e.recipe.recipe_id for e in archive.pareto_front()}
    assert "m_ties_strong" in front_ids
    assert "l_dare" in front_ids


def test_qd_archive_automatic_rollback_on_regression():
    archive = QualityDiversityArchive(regression_tolerance=0.01)

    gen0 = [
        (_make_recipe("elite_ties", merge_method="ties"), _make_score("elite_ties", 0.85)),
        (_make_recipe("elite_dare", merge_method="dare"), _make_score("elite_dare", 0.80)),
    ]
    res0 = archive.commit_generation(
        generation=0,
        evaluated=gen0,
        domain_bins={"elite_ties": "math_specialist", "elite_dare": "logic_specialist"},
    )
    assert res0.accepted is True
    assert archive.best_score() == 0.85

    # Generation 1 regresses severely (peak 0.60 < 0.85 - 0.01) and tries to inject a new cell
    gen1_regressed = [
        (_make_recipe("regressed_1", merge_method="ties"), _make_score("regressed_1", 0.60)),
        (_make_recipe("regressed_new_cell", merge_method="dare"), _make_score("regressed_new_cell", 0.55)),
    ]
    res1 = archive.commit_generation(
        generation=1,
        evaluated=gen1_regressed,
        domain_bins={"regressed_1": "math_specialist", "regressed_new_cell": "code_specialist"},
    )
    assert res1.accepted is False
    assert res1.rolled_back is True
    assert archive.rollback_count == 1
    assert archive.best_score() == 0.85
    # Pre-generation archive state is fully preserved without polluted regressed cells
    assert len(archive.cells) == 2
    assert ("code_specialist", "dare") not in archive.cells

    # Generation 2 improves to 0.89 -> accepted; manual rollback restores gen 0 snapshot
    gen2 = [(_make_recipe("champ_g2", merge_method="ties"), _make_score("champ_g2", 0.89))]
    res2 = archive.commit_generation(generation=2, evaluated=gen2, domain_bins={"champ_g2": "math_specialist"})
    assert res2.accepted is True
    assert archive.best_score() == 0.89
    assert archive.rollback(steps=1) is True
    assert archive.best_score() == 0.85


# ---------------------------------------------------------------------------
# 4. AdaptiveMutator tests
# ---------------------------------------------------------------------------


def test_adaptive_mutator_crossover_blends_two_elites():
    parent_a = _make_recipe(
        "pa",
        merge_method="ties",
        mix_parts=[
            {"name": "donor_shared", "weight": 0.80},
            {"name": "donor_a_only", "weight": 0.40},
        ],
        trim_density=0.20,
        align_damping=0.02,
        align_max_rel_norm=0.10,
        scout_plugins=[{"path": "/tmp/plugin_a.py", "config": {"strength": 0.05}}],
    )
    parent_b = _make_recipe(
        "pb",
        merge_method="dare",
        mix_parts=[
            {"name": "donor_shared", "weight": 0.20},
            {"name": "donor_b_only", "weight": 0.60},
        ],
        trim_density=0.80,
        align_damping=0.50,
        align_max_rel_norm=0.30,
        scout_plugins=[{"path": "/tmp/plugin_b.py", "config": {"strength": 0.08}}],
    )

    mutator = AdaptiveMutator(seed=101)
    child = mutator.crossover(parent_a, parent_b, child_id="child_0")

    assert child.recipe_id == "child_0"
    assert child.merge_method in {"ties", "dare"}
    child_weights = {p["name"]: p["weight"] for p in child.mix_parts}
    assert set(child_weights.keys()) == {"donor_shared", "donor_a_only", "donor_b_only"}
    assert 0.20 <= child_weights["donor_shared"] <= 0.80
    assert 0.20 <= child.trim_density <= 0.80
    assert 0.02 <= child.align_damping <= 0.50
    assert 0.10 <= child.align_max_rel_norm <= 0.30
    plugin_paths = {p["path"] for p in child.scout_plugins}
    assert plugin_paths == {"/tmp/plugin_a.py", "/tmp/plugin_b.py"}


def test_adaptive_mutator_gaussian_jitter_and_plugin_toggling():
    plugins = [
        {"plugin_path": "/tmp/p1.py"},
        {"plugin_path": "/tmp/p2.py"},
    ]
    base_recipe = _make_recipe(
        "base_rec",
        trim_density=0.50,
        align_damping=0.10,
        align_max_rel_norm=0.15,
        scout_plugins=[{"path": "/tmp/p1.py", "config": {"strength": 0.05}}],
    )

    # With toggle_prob=1.0, p1 should be toggled OFF and p2 should be toggled ON.
    mutator = AdaptiveMutator(
        available_plugins=plugins,
        plugin_toggle_prob=1.0,
        method_flip_prob=0.0,
        seed=5,
    )
    mutated = mutator.mutate(base_recipe, mutation_scale=1.0)
    active_paths = {p["path"] for p in mutated.scout_plugins}
    assert active_paths == {"/tmp/p2.py"}

    # Bounds and Gaussian perturbation checks
    assert 0.15 <= mutated.trim_density <= 0.95
    assert 1e-3 <= mutated.align_damping <= 5.0
    assert 0.05 <= mutated.align_max_rel_norm <= 0.35
    for part in mutated.mix_parts:
        assert 0.05 <= part["weight"] <= 0.90
    assert (
        mutated.trim_density != base_recipe.trim_density
        or mutated.align_damping != base_recipe.align_damping
        or mutated.mix_parts != base_recipe.mix_parts
    )


def test_adaptive_mutator_propose_offspring_integrates_archive_and_card_index():
    parts_bin, calib = build_synthetic_v2_parts_bin(d_model=16, n_layers=2, n_calib=16, seed=23)
    card_index = BehavioralCardIndex(probe_inputs=calib["input"], signature_dim=16, seed=23)
    card_index.index_parts_bin(parts_bin)

    archive = QualityDiversityArchive()
    r1 = _make_recipe(
        "e1",
        merge_method="ties",
        mix_parts=[{"name": "gemma4_26b_a4b_coder", "weight": 0.45}],
    )
    r2 = _make_recipe(
        "e2",
        merge_method="dare",
        mix_parts=[{"name": "gemma4_26b_a4b_coder", "weight": 0.35}],
    )
    archive.commit_generation(
        generation=0,
        evaluated=[(r1, _make_score("e1", 0.82)), (r2, _make_score("e2", 0.80))],
        domain_bins={"e1": "code_specialist", "e2": "balanced"},
    )

    target_weakness = np.asarray(card_index.cards["gemma4_26b_a4b_reasoner"].signature)
    mutator = AdaptiveMutator(available_plugins=[{"plugin_path": "/tmp/spec.py"}], seed=23)
    children = mutator.propose_offspring(
        archive=archive,
        round_idx=1,
        n_children=4,
        card_index=card_index,
        target_weakness=target_weakness,
    )

    assert len(children) == 4
    assert [c.recipe_id for c in children] == [f"qd_r1_cand_{i}" for i in range(4)]
    # At least one child should have received the complementary reasoner donor from BehavioralCardIndex
    injected = any(
        any(p["name"] == "gemma4_26b_a4b_reasoner" for p in c.mix_parts) for c in children
    )
    assert injected is True
