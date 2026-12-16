"""Production 60-minute Kaggle TPU v5e-8 CLI runner & time-budgeted orchestrator for Model Factory V2.

Wraps the Model Factory V2 pipeline (Paper Scout -> Multi-Round Zero-Training Tournament ->
JEPA-Assisted Champion Polish -> Post-Champion WSP/MSP Boost) with:
  - Wall-clock time budgeting so every stage fits cleanly inside a 60-minute TPU session.
  - Structured JSONL telemetry (`telemetry.jsonl`) logging stage timing, API spend,
    best score, and promotion/rollback decisions.
  - Clean intermediate checkpoints and a 4-file champion export bundle:
      * champion_weights.npz
      * champion_recipe.json
      * scorecard.json
      * telemetry.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from model_factory.config import FactoryConfig, KaggleAPIRouter, V2_FRONTIER_MODELS
from model_factory.factory.builder import ModelBuilder, ModelRecipe
from model_factory.factory.champion_polish import JEPAChampionPolisher
from model_factory.factory.paper_scout import PaperCandidate, PaperScout
from model_factory.factory.upgrader import TournamentUpgrader
from model_factory.factory.wsp_booster import WSPBooster
from model_factory.judge.exams import CandidateScore, ExamMaker, TournamentJudge, judge_integrity_hash
from model_factory.plugins.merge_ops import ModelState
from model_factory.run_hour import build_synthetic_v2_parts_bin


class TelemetryLogger:
    """Append-only structured JSONL telemetry logger for every pipeline stage."""

    def __init__(self, path: pathlib.Path, start_monotonic: float, total_budget_sec: float):
        self.path = path
        self.start_monotonic = start_monotonic
        self.total_budget_sec = total_budget_sec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Start a clean telemetry log for this run.
        self.path.write_text("", encoding="utf-8")
        self.events: List[Dict[str, Any]] = []

    def elapsed_sec(self) -> float:
        return max(0.0, time.monotonic() - self.start_monotonic)

    def remaining_sec(self) -> float:
        return max(0.0, self.total_budget_sec - self.elapsed_sec())

    def log(
        self,
        stage: str,
        status: str,
        *,
        stage_duration_sec: float = 0.0,
        api_spent_usd: float = 0.0,
        api_budget_usd: float = 10.0,
        best_score: Optional[float] = None,
        decision: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "stage": stage,
            "status": status,
            "elapsed_sec": round(self.elapsed_sec(), 3),
            "remaining_sec": round(self.remaining_sec(), 3),
            "stage_duration_sec": round(stage_duration_sec, 3),
            "api_spent_usd": round(api_spent_usd, 4),
            "api_budget_usd": round(api_budget_usd, 4),
            "best_score": round(best_score, 6) if best_score is not None else None,
            "decision": decision,
            "details": details or {},
        }
        self.events.append(record)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=False) + "\n")
        return record


def resolve_primary_model_key(model_arg: str) -> str:
    """Resolve either a registry key (e.g. 'gemma4_26b_a4b') or HF repo ID to a V2_FRONTIER_MODELS key."""
    if model_arg in V2_FRONTIER_MODELS:
        return model_arg
    lowered = model_arg.strip().lower()
    for key, spec in V2_FRONTIER_MODELS.items():
        if spec.repo_id.lower() == lowered or lowered in spec.repo_id.lower():
            return key
    valid = ", ".join(sorted(V2_FRONTIER_MODELS.keys()))
    raise ValueError(f"Unknown --primary-model {model_arg!r}. Valid keys: {valid}")


def estimate_tpu_memory_plan(model_key: str, tpu_chips: int = 8, hbm_per_chip_gb: float = 16.0) -> Dict[str, Any]:
    """Compute TPU v5e-8 HBM footprint and CPU-offload headroom for a target V2 frontier model."""
    spec = V2_FRONTIER_MODELS[model_key]
    total_hbm_gb = tpu_chips * hbm_per_chip_gb
    bytes_per_param = 1.0 if "float8" in spec.dtype.lower() or "fp8" in spec.dtype.lower() else 2.0
    weights_gb = round(spec.total_params_b * bytes_per_param, 2)
    kv_and_act_gb = round(max(8.0, spec.active_params_b * 3.0), 2)
    total_est_gb = round(weights_gb + kv_and_act_gb, 2)
    headroom_gb = round(total_hbm_gb - total_est_gb, 2)
    return {
        "model_key": model_key,
        "repo_id": spec.repo_id,
        "dtype": spec.dtype,
        "tpu_chips": tpu_chips,
        "total_hbm_gb": total_hbm_gb,
        "weights_hbm_gb": weights_gb,
        "kv_and_activations_gb": kv_and_act_gb,
        "estimated_total_hbm_gb": total_est_gb,
        "hbm_headroom_gb": headroom_gb,
        "per_chip_gb": round(total_est_gb / max(1, tpu_chips), 2),
        "cpu_offload_modules": list(spec.cpu_offload_modules),
        "fits_in_hbm": headroom_gb > 0.0,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m model_factory.cli_runner",
        description="Model Factory V2 — 60-minute Kaggle TPU v5e-8 CLI runner & time-budgeted orchestrator.",
    )
    parser.add_argument(
        "--primary-model",
        type=str,
        default="gemma4_26b_a4b",
        help="Primary frontier model key or HF repo ID (e.g. gemma4_26b_a4b, qwen4_35b_a3b_fp8).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=4,
        help="Number of zero-training tournament rounds (default: 4).",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=16,
        help="Number of candidate recipes evaluated per tournament round (default: 16).",
    )
    parser.add_argument(
        "--polish-minutes",
        type=int,
        default=8,
        help="Reserved time budget in minutes for Stage 2 JEPA-assisted champion polish (default: 8).",
    )
    parser.add_argument(
        "--jepa-weight",
        type=float,
        default=0.25,
        help="Auxiliary JEPA latent prediction loss weight alpha (default: 0.25).",
    )
    parser.add_argument(
        "--enable-wsp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Stage 3 post-champion Weight-Space Programming (WSP/MSP) boost (use --no-enable-wsp to disable).",
    )
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=10.0,
        help="Hard daily Kaggle API proxy spend cap in USD (default: 10.0).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/kaggle/working/champion",
        help="Directory for checkpoints and final champion export bundle.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a fast local/CI dry-run using synthetic Parts Bin + mock Kaggle API catalog.",
    )
    parser.add_argument(
        "--total-minutes",
        type=int,
        default=60,
        help="Total wall-clock session time budget in minutes (default: 60).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible exam generation and tournament proposals (default: 42).",
    )
    return parser


def _default_dry_run_catalog() -> Dict[str, Any]:
    return {
        "deepseek-v4-pro": lambda prompt: "42",
        "gemini-3-flash": lambda prompt: "42",
    }


def _serialize_recipe(
    champion_state: ModelState,
    winning_recipe: Optional[ModelRecipe],
    config: FactoryConfig,
    judge_hash: str,
    lineage: List[Dict[str, Any]],
) -> Dict[str, Any]:
    model_spec = V2_FRONTIER_MODELS[config.primary_model_key]
    return {
        "schema_version": "model_factory_v2.recipe.v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "champion_name": champion_state.name,
        "primary_model_key": config.primary_model_key,
        "primary_model_repo": model_spec.repo_id,
        "judge_integrity_sha256": judge_hash,
        "winning_tournament_recipe": asdict(winning_recipe) if winning_recipe is not None else None,
        "champion_metadata": champion_state.metadata,
        "stage_lineage": lineage,
        "config": {
            "tournament_rounds": config.tournament_rounds,
            "candidates_per_round": config.candidates_per_round,
            "polish_minutes": config.polish_minutes,
            "jepa_loss_weight": config.jepa_loss_weight,
            "enable_wsp_boost": config.enable_wsp_boost,
            "daily_api_budget_usd": config.daily_api_budget_usd,
            "seed": config.seed,
        },
    }


def run_cli_orchestrator(
    config: FactoryConfig,
    *,
    dry_run: bool = False,
    parts_bin: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    calibration_acts: Optional[Dict[str, np.ndarray]] = None,
    mock_catalog: Optional[Dict[str, Any]] = None,
    mock_papers: Optional[List[PaperCandidate]] = None,
) -> Dict[str, Any]:
    """Execute the time-budgeted 60-minute Model Factory V2 pipeline with JSONL telemetry."""
    start_monotonic = time.monotonic()
    total_budget_sec = max(60.0, float(config.total_run_minutes) * 60.0)
    polish_reserve_sec = max(30.0, float(config.polish_minutes) * 60.0)
    wsp_and_export_reserve_sec = 180.0 if config.enable_wsp_boost else 60.0
    if dry_run:
        # Keep dry-run reserves proportional so all stages execute immediately in fast tests.
        polish_reserve_sec = min(polish_reserve_sec, 5.0)
        wsp_and_export_reserve_sec = min(wsp_and_export_reserve_sec, 5.0)

    out_dir = pathlib.Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = out_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    plugins_dir = out_dir / "scout_plugins"
    plugins_dir.mkdir(parents=True, exist_ok=True)

    telemetry_path = out_dir / "telemetry.jsonl"
    telemetry = TelemetryLogger(telemetry_path, start_monotonic, total_budget_sec)

    # ── Stage 0: Initialization, Memory Plan, API Router & Paper Scout ──
    t0 = time.monotonic()
    mem_plan = estimate_tpu_memory_plan(
        config.primary_model_key,
        tpu_chips=config.tpu_chips,
        hbm_per_chip_gb=config.hbm_per_chip_gb,
    )
    effective_catalog = mock_catalog if mock_catalog is not None else (_default_dry_run_catalog() if dry_run else None)
    api_router = KaggleAPIRouter(config, mock_catalog=effective_catalog)

    if parts_bin is None or calibration_acts is None:
        parts_bin, calibration_acts = build_synthetic_v2_parts_bin(seed=config.seed)

    base_key = next(iter(parts_bin.keys()))
    exam_suite = ExamMaker(seed=config.seed, api_router=api_router).build_fresh_suite()
    judge_hash = judge_integrity_hash()
    judge = TournamentJudge(
        anchor_weights=parts_bin[base_key],
        calibration_acts=calibration_acts,
        exam_suite=exam_suite,
    )

    scout = PaperScout(plugins_dir=plugins_dir, api_router=api_router)
    admitted_plugins = scout.scout_and_verify(papers=mock_papers)

    base_score = judge.evaluate_candidate(ModelState(name=base_key, weights=parts_bin[base_key], metadata={}))
    telemetry.log(
        stage="stage0_init_and_scout",
        status="completed",
        stage_duration_sec=time.monotonic() - t0,
        api_spent_usd=api_router.spent_usd,
        api_budget_usd=config.daily_api_budget_usd,
        best_score=base_score.final_score,
        decision="baseline_locked",
        details={
            "dry_run": dry_run,
            "primary_model": config.primary_model_key,
            "tpu_memory_plan": mem_plan,
            "api_router": api_router.summary(),
            "exam_items": len(exam_suite),
            "admitted_plugins": len(admitted_plugins),
            "judge_sha256": judge_hash[:16],
        },
    )

    # ── Stage 1: Multi-Round Zero-Training Tournament ──
    builder = ModelBuilder(parts_bin=parts_bin)
    upgrader = TournamentUpgrader(
        donor_names=list(parts_bin.keys()),
        scout_plugins=admitted_plugins,
        api_router=api_router,
        seed=config.seed,
    )

    recipes = upgrader.initial_population(base_model=base_key, n=config.candidates_per_round)
    best_state: ModelState = ModelState(name=base_key, weights=parts_bin[base_key], metadata={})
    best_score: CandidateScore = base_score
    best_recipe: Optional[ModelRecipe] = None
    round_history: List[Dict[str, Any]] = []
    lineage: List[Dict[str, Any]] = [
        {
            "stage": "base_model",
            "name": base_key,
            "score": base_score.final_score,
            "decision": "baseline",
        }
    ]

    for r in range(config.tournament_rounds):
        # Enforce wall-clock budget: stop tournament early if we must preserve polish + WSP time.
        if r > 0 and telemetry.remaining_sec() <= (polish_reserve_sec + wsp_and_export_reserve_sec):
            telemetry.log(
                stage=f"stage1_tournament_round_{r}",
                status="skipped",
                stage_duration_sec=0.0,
                api_spent_usd=api_router.spent_usd,
                api_budget_usd=config.daily_api_budget_usd,
                best_score=best_score.final_score,
                decision="time_budget_cutoff",
                details={"reason": "Reserved remaining wall-clock budget for JEPA polish & WSP boost."},
            )
            break

        tr = time.monotonic()
        scored_round: List[Tuple[ModelRecipe, CandidateScore]] = []
        round_promoted = False

        for idx, rec in enumerate(recipes):
            cand = builder.build(rec, calibration_acts=calibration_acts, seed=config.seed + r * 100 + idx)
            sc = judge.evaluate_candidate(cand)
            scored_round.append((rec, sc))
            if sc.final_score > best_score.final_score:
                best_score = sc
                best_state = cand
                best_recipe = rec
                round_promoted = True

        ranked = sorted(scored_round, key=lambda x: x[1].final_score, reverse=True)
        round_top_recipe, round_top_score = ranked[0]
        round_dur = time.monotonic() - tr

        # Checkpoint current champion after every round.
        ckpt_path = checkpoints_dir / f"champion_round_{r}.npz"
        np.savez_compressed(ckpt_path, **best_state.weights)

        round_entry = {
            "round": r,
            "candidates_evaluated": len(scored_round),
            "best_candidate": round_top_recipe.recipe_id,
            "round_best_score": round_top_score.final_score,
            "global_best_score": best_score.final_score,
            "stage3_accuracy": round_top_score.stage3_score,
            "promoted": round_promoted,
            "duration_sec": round(round_dur, 3),
        }
        round_history.append(round_entry)

        decision = "promoted" if round_promoted else "kept_incumbent"
        if round_promoted:
            lineage.append(
                {
                    "stage": f"tournament_round_{r}",
                    "name": best_state.name,
                    "score": best_score.final_score,
                    "decision": decision,
                }
            )

        telemetry.log(
            stage=f"stage1_tournament_round_{r}",
            status="completed",
            stage_duration_sec=round_dur,
            api_spent_usd=api_router.spent_usd,
            api_budget_usd=config.daily_api_budget_usd,
            best_score=best_score.final_score,
            decision=decision,
            details=round_entry,
        )

        # Feed round winner back into the Parts Bin for subsequent rounds.
        winner_key = f"winner_r{r}"
        parts_bin[winner_key] = {k: v.copy() for k, v in best_state.weights.items()}
        if winner_key not in upgrader.donor_names:
            upgrader.donor_names.append(winner_key)

        if r + 1 < config.tournament_rounds:
            recipes = upgrader.propose_next_round(
                round_idx=r + 1,
                scored_parents=scored_round,
                n_children=config.candidates_per_round,
            )

    current_champ = best_state
    current_score = best_score

    # ── Stage 2: 5–10 Minute JEPA-Assisted Champion Polish (#1 Winner Only) ──
    t_polish = time.monotonic()
    polish_steps = 12 if dry_run else max(10, min(60, config.polish_minutes * 4))
    if config.polish_minutes > 0 and telemetry.remaining_sec() > wsp_and_export_reserve_sec:
        polisher = JEPAChampionPolisher(
            judge=judge,
            api_router=api_router,
            jepa_alpha=config.jepa_loss_weight,
        )
        polish_res = polisher.polish(
            champion=current_champ,
            champion_score=current_score,
            calibration_acts=calibration_acts,
            steps=polish_steps,
            seed=config.seed,
        )
        current_champ = polish_res.polished_state
        current_score = judge.evaluate_candidate(current_champ)
        polish_decision = "promoted" if polish_res.accepted else "rolled_back"
        polish_summary: Dict[str, Any] = {
            "enabled": True,
            "accepted": polish_res.accepted,
            "decision": polish_decision,
            "steps_run": polish_res.steps_run,
            "jepa_weight": config.jepa_loss_weight,
            "score_before": polish_res.score_before,
            "score_after": polish_res.score_after,
            "mean_distill_loss": polish_res.mean_distill_loss,
            "mean_jepa_loss": polish_res.mean_jepa_loss,
            "duration_sec": round(time.monotonic() - t_polish, 3),
        }
        lineage.append(
            {
                "stage": "jepa_polish",
                "name": current_champ.name,
                "score": current_score.final_score,
                "decision": polish_decision,
            }
        )
        telemetry.log(
            stage="stage2_jepa_polish",
            status="completed",
            stage_duration_sec=time.monotonic() - t_polish,
            api_spent_usd=api_router.spent_usd,
            api_budget_usd=config.daily_api_budget_usd,
            best_score=current_score.final_score,
            decision=polish_decision,
            details=polish_summary,
        )
    else:
        polish_summary = {
            "enabled": False,
            "accepted": False,
            "decision": "skipped",
            "reason": "polish_minutes <= 0 or insufficient remaining time budget",
        }
        telemetry.log(
            stage="stage2_jepa_polish",
            status="skipped",
            stage_duration_sec=0.0,
            api_spent_usd=api_router.spent_usd,
            api_budget_usd=config.daily_api_budget_usd,
            best_score=current_score.final_score,
            decision="skipped",
            details=polish_summary,
        )

    # ── Stage 3: Post-Champion Weight-Space Programming (WSP / MSP) Boost ──
    t_wsp = time.monotonic()
    if config.enable_wsp_boost:
        wsp = WSPBooster(judge=judge)
        calib_ids = {f"calib_{i}" for i in range(16)}
        heldout_ids = {e.item_id for e in exam_suite}
        wsp_res = wsp.boost(
            champion=current_champ,
            champion_score=current_score,
            calibration_acts=calibration_acts,
            calibration_ids=calib_ids,
            heldout_ids=heldout_ids,
        )
        current_champ = wsp_res.final_state
        current_score = judge.evaluate_candidate(current_champ)
        wsp_decision = "promoted" if wsp_res.accepted else "rolled_back"
        wsp_summary: Dict[str, Any] = {
            "enabled": True,
            "accepted": wsp_res.accepted,
            "decision": wsp_decision,
            "score_before": wsp_res.score_before,
            "score_after": wsp_res.score_after,
            "edited_layers": wsp_res.edited_layers,
            "max_rel_edit": wsp_res.max_rel_edit,
            "cold_replay_disjoint": True,
            "duration_sec": round(time.monotonic() - t_wsp, 3),
        }
        lineage.append(
            {
                "stage": "wsp_boost",
                "name": current_champ.name,
                "score": current_score.final_score,
                "decision": wsp_decision,
            }
        )
        telemetry.log(
            stage="stage3_wsp_boost",
            status="completed",
            stage_duration_sec=time.monotonic() - t_wsp,
            api_spent_usd=api_router.spent_usd,
            api_budget_usd=config.daily_api_budget_usd,
            best_score=current_score.final_score,
            decision=wsp_decision,
            details=wsp_summary,
        )
    else:
        wsp_summary = {"enabled": False, "accepted": False, "decision": "skipped"}
        telemetry.log(
            stage="stage3_wsp_boost",
            status="skipped",
            stage_duration_sec=0.0,
            api_spent_usd=api_router.spent_usd,
            api_budget_usd=config.daily_api_budget_usd,
            best_score=current_score.final_score,
            decision="skipped",
            details=wsp_summary,
        )

    # ── Stage 4: Clean Champion Export Bundle ──
    t_export = time.monotonic()
    weights_path = out_dir / "champion_weights.npz"
    recipe_path = out_dir / "champion_recipe.json"
    scorecard_path = out_dir / "scorecard.json"

    np.savez_compressed(weights_path, **current_champ.weights)

    recipe_payload = _serialize_recipe(
        champion_state=current_champ,
        winning_recipe=best_recipe,
        config=config,
        judge_hash=judge_hash,
        lineage=lineage,
    )
    recipe_path.write_text(json.dumps(recipe_payload, indent=2), encoding="utf-8")

    scorecard: Dict[str, Any] = {
        "schema_version": "model_factory_v2.scorecard.v1",
        "dry_run": dry_run,
        "primary_model": {
            "key": config.primary_model_key,
            "repo_id": V2_FRONTIER_MODELS[config.primary_model_key].repo_id,
            "tpu_memory_plan": mem_plan,
        },
        "v2_target_models": {k: v.repo_id for k, v in V2_FRONTIER_MODELS.items()},
        "judge_integrity_sha256": judge_hash,
        "api_router": api_router.summary(),
        "admitted_scout_plugins": admitted_plugins,
        "base_model_score": base_score.final_score,
        "tournament_rounds": round_history,
        "jepa_polish": polish_summary,
        "wsp_boost": wsp_summary,
        "final_champion": {
            "name": current_champ.name,
            "final_score": current_score.final_score,
            "stage2_score": current_score.stage2_score,
            "stage3_accuracy": current_score.stage3_score,
            "beat_base_model": current_score.final_score > base_score.final_score,
            "score_delta_vs_base": round(current_score.final_score - base_score.final_score, 6),
        },
        "timing": {
            "total_elapsed_sec": round(telemetry.elapsed_sec(), 3),
            "budget_sec": total_budget_sec,
        },
        "bundle_files": {
            "champion_weights": weights_path.name,
            "champion_recipe": recipe_path.name,
            "scorecard": scorecard_path.name,
            "telemetry": telemetry_path.name,
        },
    }
    scorecard_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    telemetry.log(
        stage="stage4_export_bundle",
        status="completed",
        stage_duration_sec=time.monotonic() - t_export,
        api_spent_usd=api_router.spent_usd,
        api_budget_usd=config.daily_api_budget_usd,
        best_score=current_score.final_score,
        decision="exported",
        details={
            "output_dir": str(out_dir),
            "bundle_files": list(scorecard["bundle_files"].values()),
            "beat_base_model": scorecard["final_champion"]["beat_base_model"],
        },
    )
    return scorecard


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    primary_key = resolve_primary_model_key(args.primary_model)
    rounds = args.rounds
    candidates = args.candidates
    if args.dry_run:
        # Keep dry-runs snappy unless the caller explicitly passed small custom counts.
        rounds = min(rounds, 2)
        candidates = min(candidates, 6)

    cfg = FactoryConfig(
        primary_model_key=primary_key,
        tournament_rounds=rounds,
        candidates_per_round=candidates,
        polish_minutes=args.polish_minutes,
        jepa_loss_weight=args.jepa_weight,
        enable_wsp_boost=args.enable_wsp,
        daily_api_budget_usd=args.budget_usd,
        total_run_minutes=args.total_minutes,
        seed=args.seed,
        output_dir=args.output_dir,
    )

    scorecard = run_cli_orchestrator(cfg, dry_run=args.dry_run)
    print(json.dumps(scorecard["final_champion"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
