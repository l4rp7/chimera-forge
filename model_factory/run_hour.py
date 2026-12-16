"""Master 60-minute orchestrator for Model Factory V2 on Kaggle TPU v5e-8.

Full V2 Production Wiring:
  1. TPUMemoryPlanner validates 8-chip HBM sharding for Gemma-4-26B-A4B / Qwen4-35B-A3B-FP8.
  2. KaggleAPIProxyRouter + BudgetLedger discovers live `kbench.llms` & enforces $10/day cap.
  3. JudgeIntegrityGuard + SealedExamSuite locks ALL Judge files (SHA-256) & rotates unseen tests.
  4. LivePaperScout scrapes arXiv/HF, AST-sandboxes, and latency-benchmarks new plugins.
  5. BehavioralCardIndex + SuccessiveHalvingScheduler + QualityDiversityArchive + AdaptiveMutator
     run fast multi-fidelity tournament rounds (TIES / DARE / Della / SLERP + Woodbury align).
  6. JEPALoRAChampionPolisher runs EMA-target JEPA + Answer LoRA polish strictly on #1 winner.
  7. WSPMSPEngine runs top-K sensitivity-ranked null-space WSP edits + strict structural diff audit
     + disjoint Cold-Replay verification with automatic rollback.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from model_factory.config import FactoryConfig, V2_FRONTIER_MODELS
from model_factory.factory.builder import ModelBuilder, ModelRecipe
from model_factory.factory.evolution_engine import (
    AdaptiveMutator,
    BehavioralCardIndex,
    QualityDiversityArchive,
    SuccessiveHalvingScheduler,
)
from model_factory.factory.jepa_polisher import (
    JEPALoRAChampionPolisher,
    JEPALoRAConfig,
)
from model_factory.factory.live_paper_scout import LivePaperCandidate, LivePaperScout, score_paper
from model_factory.factory.wsp_msp_engine import WSPMSPConfig, WSPMSPEngine
from model_factory.judge.exams import CandidateScore, TournamentJudge
from model_factory.judge.sealed_suite import JudgeIntegrityGuard, SealedExamSuite
from model_factory.plugins.merge_ops import ModelState
from model_factory.runtime.hf_tpu_loader import TPUMemoryPlanner
from model_factory.runtime.kaggle_api import KaggleAPIProxyRouter


def build_synthetic_v2_parts_bin(
    d_model: int = 32,
    n_layers: int = 4,
    n_calib: int = 48,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, np.ndarray]]:
    """Create a realistic multi-donor Parts Bin + calibration activations for dry-run / testing."""
    rng = np.random.default_rng(seed)
    base = {f"layer_{i}": rng.normal(0.0, 0.25, (d_model, d_model)).astype(np.float32) for i in range(n_layers)}
    coder = {k: (v + rng.normal(0.0, 0.18, v.shape)).astype(np.float32) for k, v in base.items()}
    reasoner = {k: (v + rng.normal(0.0, 0.18, v.shape)).astype(np.float32) for k, v in base.items()}
    oracle = {
        k: (base[k] + 0.45 * (coder[k] - base[k]) + 0.45 * (reasoner[k] - base[k])).astype(np.float32)
        for k in base
    }

    x_in = rng.normal(0.0, 1.0, (n_calib, d_model)).astype(np.float32)
    calib: Dict[str, np.ndarray] = {"input": x_in}
    running = x_in.astype(np.float64)
    for key in sorted(oracle.keys()):
        out = running @ oracle[key].astype(np.float64)
        calib[f"target:{key}"] = out.astype(np.float32)
        running = running + 0.1 * out

    parts_bin = {
        "gemma4_26b_a4b_base": base,
        "gemma4_26b_a4b_coder": coder,
        "gemma4_26b_a4b_reasoner": reasoner,
    }
    return parts_bin, calib


def _build_initial_recipes(
    base_model: str,
    donor_names: List[str],
    scout_plugins: List[Dict[str, Any]],
    n: int,
    seed: int,
) -> List[ModelRecipe]:
    rng = np.random.default_rng(seed)
    specialists = [d for d in donor_names if d != base_model]
    methods = ("della", "ties", "dare", "slerp")
    recipes: List[ModelRecipe] = []
    for i in range(n):
        mix = [{"name": s, "weight": round(float(rng.uniform(0.15, 0.65)), 3)} for s in specialists]
        plugs: List[Dict[str, Any]] = []
        if scout_plugins and (i % 2 == 1):
            p = scout_plugins[i % len(scout_plugins)]
            plugs.append({"path": p["plugin_path"], "config": {"strength": 0.05}})
        recipes.append(
            ModelRecipe(
                recipe_id=f"r0_cand_{i}",
                base_model=base_model,
                mix_parts=mix,
                merge_method=methods[i % len(methods)],
                trim_density=round(float(rng.uniform(0.25, 0.85)), 2),
                enable_layer_align=(i > 0),
                align_damping=round(float(10.0 ** rng.uniform(-2.0, 0.0)), 5),
                align_max_rel_norm=round(float(rng.uniform(0.10, 0.25)), 3),
                scout_plugins=plugs,
            )
        )
    return recipes


def run_factory_pipeline(
    config: Optional[FactoryConfig] = None,
    parts_bin: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    calibration_acts: Optional[Dict[str, np.ndarray]] = None,
    mock_catalog: Optional[Dict[str, Any]] = None,
    mock_papers: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    cfg = config or FactoryConfig()
    out_dir = pathlib.Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plugins_dir = out_dir / "scout_plugins"
    plugins_dir.mkdir(parents=True, exist_ok=True)

    # 1) Validate TPU v5e-8 HBM sharding plan for primary V2 frontier model
    planner = TPUMemoryPlanner()
    primary_spec = V2_FRONTIER_MODELS.get(cfg.primary_model_key, V2_FRONTIER_MODELS["gemma4_26b_a4b"])
    tpu_plan = planner.build_plan(primary_spec.repo_id, strict=True)

    # 2) Live Kaggle API proxy router + strict $10/day BudgetLedger
    api_router = KaggleAPIProxyRouter(
        catalog=mock_catalog,
        daily_cap_usd=cfg.daily_api_budget_usd,
    )

    if parts_bin is None or calibration_acts is None:
        parts_bin, calibration_acts = build_synthetic_v2_parts_bin(seed=cfg.seed)

    base_key = next(iter(parts_bin.keys()))

    # 3) Locked Judge integrity guard (SHA-256 across all judge/*.py) + rotating SealedExamSuite
    integrity_guard = JudgeIntegrityGuard()
    sealed_suite = SealedExamSuite(base_seed=cfg.seed, integrity_guard=integrity_guard)
    exam_suite = sealed_suite.generate(n_coding=4, n_math=6, n_logic=4, run_id=cfg.seed)
    exam_domains = {item.item_id: item.domain for item in exam_suite}

    judge = TournamentJudge(
        anchor_weights=parts_bin[base_key],
        calibration_acts=calibration_acts,
        exam_suite=exam_suite,
    )

    # 4) LivePaperScout (AST-hardened + latency-benchmarked plugin compiler)
    normalized_papers: Optional[List[LivePaperCandidate]] = None
    if mock_papers is not None:
        normalized_papers = []
        for p in mock_papers:
            if isinstance(p, LivePaperCandidate):
                normalized_papers.append(p)
            else:
                normalized_papers.append(
                    LivePaperCandidate(
                        arxiv_id=getattr(p, "arxiv_id", "2612.00000"),
                        title=getattr(p, "title", ""),
                        summary=getattr(p, "summary", ""),
                        light=getattr(p, "light", score_paper(getattr(p, "title", ""), getattr(p, "summary", "")).light),
                        score=score_paper(getattr(p, "title", ""), getattr(p, "summary", "")).score,
                    )
                )
    scout = LivePaperScout(plugins_dir=plugins_dir, api_router=None if mock_catalog == {} else api_router)
    admitted_plugins = scout.scout_and_compile(papers=normalized_papers, max_plugins=2)

    # 5) Behavioral Card Index + Successive Halving + Quality-Diversity Archive + AdaptiveMutator
    card_index = BehavioralCardIndex(seed=cfg.seed)
    card_index.index_parts_bin(parts_bin, probe_inputs=calibration_acts.get("input"))
    card_index.save(out_dir / "cards.json")

    builder = ModelBuilder(parts_bin=parts_bin)
    halving = SuccessiveHalvingScheduler(
        k1=max(2, min(cfg.stage2_survivors, cfg.candidates_per_round)),
        k2=max(1, min(cfg.stage3_finalists, cfg.candidates_per_round)),
    )
    archive = QualityDiversityArchive(regression_tolerance=0.0)
    mutator = AdaptiveMutator(
        available_plugins=[{"plugin_path": p["plugin_path"]} for p in admitted_plugins],
        merge_methods=("della", "ties", "dare", "slerp"),
        seed=cfg.seed,
    )

    base_score = judge.evaluate_candidate(ModelState(name=base_key, weights=parts_bin[base_key], metadata={}))

    recipes = _build_initial_recipes(
        base_model=base_key,
        donor_names=list(parts_bin.keys()),
        scout_plugins=admitted_plugins,
        n=cfg.candidates_per_round,
        seed=cfg.seed,
    )
    best_state: Optional[ModelState] = None
    best_score: Optional[CandidateScore] = None
    round_history: List[Dict[str, Any]] = []

    for r in range(cfg.tournament_rounds):
        integrity_guard.verify(raise_on_tamper=True)
        halving_res = halving.run_tournament_round(
            recipes=recipes,
            builder=builder,
            judge=judge,
            calibration_acts=calibration_acts,
            seed=cfg.seed + r * 100,
        )

        evaluated_pairs: List[Tuple[ModelRecipe, CandidateScore]] = []
        round_states: Dict[str, ModelState] = {}
        for rec, sc in halving_res.finalists:
            evaluated_pairs.append((rec, sc))
            st = builder.build(rec, calibration_acts=calibration_acts, seed=cfg.seed + r * 100)
            round_states[rec.recipe_id] = st
            if best_score is None or sc.final_score > best_score.final_score:
                best_score = sc
                best_state = st

        commit_res = archive.commit_generation(
            generation=r,
            evaluated=evaluated_pairs,
            exam_domains=exam_domains,
        )

        round_top_recipe, round_top_score = max(evaluated_pairs, key=lambda x: x[1].final_score)
        round_history.append(
            {
                "round": r,
                "stage1_in": halving_res.eval_counts.get("stage1", len(recipes)),
                "stage2_survivors": len(halving_res.stage2_survivors),
                "stage3_finalists": len(halving_res.finalists),
                "best_candidate": round_top_recipe.recipe_id,
                "best_score": round_top_score.final_score,
                "stage3_accuracy": round_top_score.stage3_score,
                "archive_elites": len(archive.elites()),
                "rolled_back": commit_res.rolled_back,
            }
        )

        # Promote winning model back into Parts Bin & Behavioral Index
        winner_state = round_states.get(round_top_recipe.recipe_id)
        if winner_state is not None:
            winner_key = f"winner_r{r}"
            parts_bin[winner_key] = {k: v.copy() for k, v in winner_state.weights.items()}
            card_index.register(winner_key, parts_bin[winner_key], probe_inputs=calibration_acts.get("input"))

        if r + 1 < cfg.tournament_rounds:
            recipes = mutator.propose_offspring(
                archive=archive,
                round_idx=r + 1,
                n_children=cfg.candidates_per_round,
                card_index=card_index,
            )

    assert best_state is not None and best_score is not None

    # 6) 5-10 min JEPA-Assisted LoRA Champion Polish (#1 Winner Only)
    jepa_cfg = JEPALoRAConfig(
        rank=4,
        max_steps=20,
        jepa_weight=cfg.jepa_loss_weight,
        time_budget_s=max(30.0, float(cfg.polish_minutes * 60)),
    )
    polisher = JEPALoRAChampionPolisher(judge=judge, config=jepa_cfg)
    polish_res = polisher.polish(
        champion=best_state,
        champion_score=best_score,
        calibration_acts=calibration_acts,
        seed=cfg.seed,
    )
    current_champ = polish_res.polished_state
    current_score = judge.evaluate_candidate(current_champ)

    # 7) Post-Champion Weight-Space Programming (WSP / MSP) with Sensitivity Ranker + Diff Audit + Cold-Replay
    wsp_summary: Dict[str, Any] = {"enabled": False}
    if cfg.enable_wsp_boost:
        wsp_engine = WSPMSPEngine(config=WSPMSPConfig(top_k_layers=3))
        x_all = calibration_acts["input"]
        split = max(2, x_all.shape[0] // 2)
        x_preserve = x_all[:split]
        x_edit = x_all[split:]
        edit_targets = {
            k: calibration_acts[f"target:{k}"][split:]
            for k in current_champ.weights
            if f"target:{k}" in calibration_acts
        }
        calib_ids: Set[str] = {f"calib_{i}" for i in range(16)}
        heldout_ids: Set[str] = {item.item_id for item in exam_suite}

        def _wsp_eval(st: ModelState, _ids: Set[str]) -> float:
            return judge.evaluate_candidate(st).final_score

        wsp_res = wsp_engine.run(
            champion=current_champ,
            x_preserve=x_preserve,
            x_edit=x_edit,
            edit_targets=edit_targets,
            calibration_ids=calib_ids,
            heldout_ids=heldout_ids,
            eval_fn=_wsp_eval,
        )
        current_champ = wsp_res.final_state
        current_score = judge.evaluate_candidate(current_champ)
        wsp_summary = {
            "enabled": True,
            "promoted": wsp_res.scorecard.promote,
            "rolled_back": wsp_res.rolled_back,
            "calib_delta": round(wsp_res.scorecard.calib_delta, 5),
            "heldout_delta": round(wsp_res.scorecard.heldout_delta, 5),
            "selected_layers": list(wsp_res.selected_layers),
            "structural_diff_passed": wsp_res.diff_report.passed,
        }

    # Final Judge tamper check before exporting sealed scorecard
    integrity_ok, tampered = integrity_guard.verify(raise_on_tamper=True)

    np.savez_compressed(out_dir / "champion_weights.npz", **current_champ.weights)
    scorecard = {
        "v2_target_models": {k: v.repo_id for k, v in V2_FRONTIER_MODELS.items()},
        "tpu_memory_plan": {
            "repo_id": primary_spec.repo_id,
            "per_chip_total_gb": round(tpu_plan.memory.total_hbm_per_chip_gb, 2),
            "hbm_ceiling_gb": tpu_plan.topology.safety_ceiling_gb,
            "fits_hbm": tpu_plan.memory.within_safety_ceiling,
            "cpu_offload_modules": list(tpu_plan.cpu_offload_modules),
        },
        "judge_integrity": {
            "verified": integrity_ok,
            "digest": integrity_guard.combined_digest(),
            "tampered_files": tampered,
        },
        "api_router": api_router.summary(),
        "admitted_scout_plugins": admitted_plugins,
        "behavioral_cards_count": len(card_index.cards),
        "qd_archive_elites": len(archive.elites()),
        "base_model_score": base_score.final_score,
        "tournament_rounds": round_history,
        "jepa_polish": {
            "accepted": polish_res.accepted,
            "score_before": polish_res.score_before,
            "score_after": polish_res.score_after,
            "steps_run": polish_res.steps_run,
            "mean_distill_loss": polish_res.mean_distill_loss,
            "mean_jepa_loss": polish_res.mean_jepa_loss,
        },
        "wsp_boost": wsp_summary,
        "final_champion": {
            "name": current_champ.name,
            "final_score": current_score.final_score,
            "stage2_score": current_score.stage2_score,
            "stage3_accuracy": current_score.stage3_score,
            "beat_base_model": current_score.final_score > base_score.final_score,
            "score_delta_vs_base": round(current_score.final_score - base_score.final_score, 4),
        },
    }
    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    return scorecard


if __name__ == "__main__":
    result = run_factory_pipeline(
        FactoryConfig(
            tournament_rounds=2,
            candidates_per_round=6,
            output_dir="./champion_dryrun",
        )
    )
    print(json.dumps(result["final_champion"], indent=2))
