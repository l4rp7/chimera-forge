"""Quality-Diversity (MAP-Elites / Pareto Archive) Tournament Evolution Engine.

Pure Python + NumPy implementation providing:
  - BehavioralCardIndex: compact forward-pass behavioral signatures on a fixed probe
    set, JSON persistence (`cards.json`), and cosine-similarity retrieval of
    complementary parts for a target weakness.
  - SuccessiveHalvingScheduler: multi-fidelity 3-stage elimination
    (Stage 1: all N -> Stage 2: top K1 -> Stage 3: top K2).
  - QualityDiversityArchive: MAP-Elites + Pareto archive indexed by
    `(domain_strength_bin, merge_method)` cells with automatic rollback on regression.
  - AdaptiveMutator: two-parent elite crossover, Gaussian hyperparameter jitter,
    and scout plugin toggling.
"""

from __future__ import annotations

import copy
import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar, Union

import numpy as np

from model_factory.factory.builder import ModelBuilder, ModelRecipe
from model_factory.judge.exams import CandidateScore, TournamentJudge
from model_factory.plugins.merge_ops import ModelState

T = TypeVar("T")


# ---------------------------------------------------------------------------
# 1. BehavioralCardIndex
# ---------------------------------------------------------------------------


@dataclass
class BehavioralCard:
    """Compact behavioral signature for a donor or tournament winner in `parts_bin`."""

    part_name: str
    signature: List[float]
    layer_norms: Dict[str, float] = field(default_factory=dict)
    domain_scores: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "part_name": self.part_name,
            "signature": [float(x) for x in self.signature],
            "layer_norms": {k: float(v) for k, v in self.layer_norms.items()},
            "domain_scores": {k: float(v) for k, v in self.domain_scores.items()},
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BehavioralCard":
        return cls(
            part_name=str(data["part_name"]),
            signature=[float(x) for x in data["signature"]],
            layer_norms={str(k): float(v) for k, v in data.get("layer_norms", {}).items()},
            domain_scores={str(k): float(v) for k, v in data.get("domain_scores", {}).items()},
            metadata=dict(data.get("metadata", {})),
        )


class BehavioralCardIndex:
    """Computes, stores, serializes, and queries behavioral cards for `parts_bin`."""

    def __init__(
        self,
        probe_inputs: Optional[np.ndarray] = None,
        signature_dim: int = 32,
        n_probes: int = 16,
        seed: int = 42,
    ):
        if signature_dim <= 0:
            raise ValueError("signature_dim must be positive")
        self.signature_dim = int(signature_dim)
        self.n_probes = int(n_probes)
        self.seed = int(seed)
        self._probe_inputs: Optional[np.ndarray] = (
            np.asarray(probe_inputs, dtype=np.float64) if probe_inputs is not None else None
        )
        self.cards: Dict[str, BehavioralCard] = {}

    @staticmethod
    def cosine_similarity(vec_a: Union[np.ndarray, Sequence[float]], vec_b: Union[np.ndarray, Sequence[float]]) -> float:
        a = np.asarray(vec_a, dtype=np.float64).ravel()
        b = np.asarray(vec_b, dtype=np.float64).ravel()
        if a.shape != b.shape:
            raise ValueError(f"Vector dimension mismatch: {a.shape} vs {b.shape}")
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-12:
            return 0.0
        return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))

    def _get_probe_inputs(self, input_dim: int) -> np.ndarray:
        if self._probe_inputs is not None and self._probe_inputs.shape[1] == input_dim:
            return self._probe_inputs
        rng = np.random.default_rng(self.seed)
        probes = rng.normal(0.0, 1.0, (self.n_probes, input_dim)).astype(np.float64)
        if self._probe_inputs is None:
            self._probe_inputs = probes
        return probes

    def _project_to_signature(self, raw_features: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_features, dtype=np.float64).ravel()
        if raw.size == 0 or not np.all(np.isfinite(raw)):
            return np.zeros(self.signature_dim, dtype=np.float64)
        if raw.size == self.signature_dim:
            proj = raw.copy()
        else:
            # Deterministic random projection keyed to (seed, raw.size, signature_dim).
            proj_rng = np.random.default_rng(self.seed + 1009 * raw.size + 37 * self.signature_dim)
            mat = proj_rng.normal(0.0, 1.0 / math.sqrt(self.signature_dim), (raw.size, self.signature_dim))
            proj = raw @ mat
        norm = float(np.linalg.norm(proj))
        if norm < 1e-12 or not math.isfinite(norm):
            return np.zeros(self.signature_dim, dtype=np.float64)
        return proj / norm

    def compute_signature(
        self,
        weights: Dict[str, np.ndarray],
        probe_inputs: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Run a deterministic forward pass on fixed probes and return (unit_signature, layer_norms)."""
        two_d_keys = sorted(k for k, v in weights.items() if isinstance(v, np.ndarray) and v.ndim == 2)
        if not two_d_keys:
            return np.zeros(self.signature_dim, dtype=np.float64), {}

        first_w = weights[two_d_keys[0]]
        x = (
            np.asarray(probe_inputs, dtype=np.float64)
            if probe_inputs is not None
            else self._get_probe_inputs(int(first_w.shape[0]))
        )
        running = x.copy()
        layer_norms: Dict[str, float] = {}
        feature_chunks: List[np.ndarray] = []

        for key in two_d_keys:
            w = np.asarray(weights[key], dtype=np.float64)
            layer_norms[key] = float(np.linalg.norm(w))
            if not np.all(np.isfinite(w)) or running.shape[1] != w.shape[0]:
                continue
            out = running @ w
            if not np.all(np.isfinite(out)):
                return np.zeros(self.signature_dim, dtype=np.float64), layer_norms
            # Capture per-feature mean and std across probes for compact behavioral profile.
            feature_chunks.append(np.mean(out, axis=0))
            feature_chunks.append(np.std(out, axis=0))
            running = out if w.shape[0] != w.shape[1] else running + 0.1 * out

        feature_chunks.append(np.mean(running, axis=0))
        feature_chunks.append(np.std(running, axis=0))
        raw_features = np.concatenate(feature_chunks) if feature_chunks else np.zeros(self.signature_dim)
        signature = self._project_to_signature(raw_features)
        return signature, layer_norms

    def register(
        self,
        part_name: str,
        weights: Dict[str, np.ndarray],
        domain_scores: Optional[Dict[str, float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        probe_inputs: Optional[np.ndarray] = None,
    ) -> BehavioralCard:
        sig, layer_norms = self.compute_signature(weights, probe_inputs=probe_inputs)
        card = BehavioralCard(
            part_name=part_name,
            signature=[round(float(x), 8) for x in sig],
            layer_norms={k: round(float(v), 6) for k, v in layer_norms.items()},
            domain_scores={k: float(v) for k, v in (domain_scores or {}).items()},
            metadata=dict(metadata or {}),
        )
        self.cards[part_name] = card
        return card

    def index_parts_bin(
        self,
        parts_bin: Dict[str, Dict[str, np.ndarray]],
        domain_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
        probe_inputs: Optional[np.ndarray] = None,
    ) -> Dict[str, BehavioralCard]:
        """Compute and store behavioral cards for every donor/winner in `parts_bin`."""
        scores_map = domain_scores_map or {}
        for name, weights in parts_bin.items():
            self.register(
                part_name=name,
                weights=weights,
                domain_scores=scores_map.get(name),
                probe_inputs=probe_inputs,
            )
        return dict(self.cards)

    def retrieve_complementary(
        self,
        target_weakness: Union[np.ndarray, Sequence[float]],
        top_k: int = 3,
        exclude: Optional[Iterable[str]] = None,
        reference_part: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """Retrieve parts whose behavioral signature best aligns with a target weakness vector.

        If `reference_part` is provided and exists in `self.cards`, each candidate's
        behavioral delta `(cand_sig - ref_sig)` is scored by cosine similarity against
        `target_weakness`, directly identifying parts that move the reference model
        toward closing the weakness. Otherwise, raw candidate signatures are compared
        by cosine similarity to `target_weakness`.
        """
        excluded = set(exclude or ())
        if reference_part is not None:
            excluded.add(reference_part)

        target_vec = np.asarray(target_weakness, dtype=np.float64).ravel()
        ref_vec: Optional[np.ndarray] = None
        if reference_part is not None and reference_part in self.cards:
            ref_vec = np.asarray(self.cards[reference_part].signature, dtype=np.float64)

        scored: List[Tuple[str, float]] = []
        for name, card in self.cards.items():
            if name in excluded:
                continue
            cand_vec = np.asarray(card.signature, dtype=np.float64)
            query_vec = cand_vec - ref_vec if ref_vec is not None else cand_vec
            sim = self.cosine_similarity(query_vec, target_vec)
            scored.append((name, round(sim, 6)))

        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[: max(0, top_k)]

    def save(self, path: Union[str, pathlib.Path]) -> pathlib.Path:
        """Persist the behavioral card index to `cards.json` (or an explicit JSON file path)."""
        target = pathlib.Path(path)
        if target.suffix.lower() != ".json":
            target.mkdir(parents=True, exist_ok=True)
            target = target / "cards.json"
        else:
            target.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "version": 1,
            "signature_dim": self.signature_dim,
            "n_probes": self.n_probes,
            "seed": self.seed,
            "cards": {name: card.to_dict() for name, card in sorted(self.cards.items())},
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(
        cls,
        path: Union[str, pathlib.Path],
        probe_inputs: Optional[np.ndarray] = None,
    ) -> "BehavioralCardIndex":
        """Load a behavioral card index from `cards.json`."""
        target = pathlib.Path(path)
        if target.is_dir():
            target = target / "cards.json"
        payload = json.loads(target.read_text(encoding="utf-8"))
        idx = cls(
            probe_inputs=probe_inputs,
            signature_dim=int(payload["signature_dim"]),
            n_probes=int(payload.get("n_probes", 16)),
            seed=int(payload.get("seed", 42)),
        )
        for name, card_dict in payload.get("cards", {}).items():
            idx.cards[name] = BehavioralCard.from_dict(card_dict)
        return idx


# ---------------------------------------------------------------------------
# 2. SuccessiveHalvingScheduler
# ---------------------------------------------------------------------------


@dataclass
class HalvingStageReport:
    stage: int
    evaluated: int
    survivors: int
    eliminated_ids: List[str]


@dataclass
class HalvingResult:
    finalists: List[Tuple[Any, Any]]
    stage1_survivors: List[Tuple[Any, float]]
    stage2_survivors: List[Tuple[Any, float]]
    stage_reports: List[HalvingStageReport]
    eval_counts: Dict[str, int]


class SuccessiveHalvingScheduler:
    """Multi-fidelity 3-stage elimination: Stage 1 (N) -> Stage 2 (K1) -> Stage 3 (K2)."""

    def __init__(self, k1: int = 6, k2: int = 3):
        if k1 <= 0 or k2 <= 0:
            raise ValueError("k1 and k2 must be positive integers")
        if k2 > k1:
            raise ValueError(f"k2 ({k2}) must be <= k1 ({k1})")
        self.k1 = int(k1)
        self.k2 = int(k2)

    @staticmethod
    def _candidate_id(candidate: Any, fallback_idx: int) -> str:
        if hasattr(candidate, "recipe_id"):
            return str(candidate.recipe_id)
        if hasattr(candidate, "name"):
            return str(candidate.name)
        return f"cand_{fallback_idx}"

    def run(
        self,
        candidates: Sequence[T],
        stage1_fn: Callable[[T], Tuple[bool, float]],
        stage2_fn: Callable[[T], float],
        stage3_fn: Callable[[T], Any],
        stage3_score_key: Optional[Callable[[Any], float]] = None,
    ) -> HalvingResult:
        """Execute 3-stage successive halving over arbitrary candidates.

        - `stage1_fn(c)` returns `(sanity_ok, fast_score)`. Insane/non-finite candidates
          are dropped immediately; top `k1` advance to Stage 2.
        - `stage2_fn(c)` returns a medium-fidelity float score; top `k2` advance to Stage 3.
        - `stage3_fn(c)` returns a full-fidelity score (float or `CandidateScore`).
        """
        eval_counts = {"stage1": 0, "stage2": 0, "stage3": 0}
        if not candidates:
            return HalvingResult(
                finalists=[],
                stage1_survivors=[],
                stage2_survivors=[],
                stage_reports=[
                    HalvingStageReport(1, 0, 0, []),
                    HalvingStageReport(2, 0, 0, []),
                    HalvingStageReport(3, 0, 0, []),
                ],
                eval_counts=eval_counts,
            )

        # Stage 1: evaluate all N candidates
        s1_valid: List[Tuple[int, T, float]] = []
        s1_invalid_ids: List[str] = []
        for idx, cand in enumerate(candidates):
            eval_counts["stage1"] += 1
            ok, sc = stage1_fn(cand)
            if ok and math.isfinite(sc):
                s1_valid.append((idx, cand, float(sc)))
            else:
                s1_invalid_ids.append(self._candidate_id(cand, idx))

        s1_valid.sort(key=lambda item: (-item[2], item[0]))
        s1_kept = s1_valid[: self.k1]
        s1_dropped = [self._candidate_id(c, i) for i, c, _ in s1_valid[self.k1 :]]
        stage1_eliminated = s1_invalid_ids + s1_dropped
        stage1_survivors = [(c, sc) for _, c, sc in s1_kept]
        rep1 = HalvingStageReport(
            stage=1,
            evaluated=eval_counts["stage1"],
            survivors=len(stage1_survivors),
            eliminated_ids=stage1_eliminated,
        )

        # Stage 2: evaluate top K1 survivors
        s2_scored: List[Tuple[int, T, float]] = []
        for idx, (cand, _) in enumerate(stage1_survivors):
            eval_counts["stage2"] += 1
            sc2 = float(stage2_fn(cand))
            if math.isfinite(sc2):
                s2_scored.append((idx, cand, sc2))

        s2_scored.sort(key=lambda item: (-item[2], item[0]))
        s2_kept = s2_scored[: self.k2]
        stage2_eliminated = [self._candidate_id(c, i) for i, c, _ in s2_scored[self.k2 :]]
        stage2_survivors = [(c, sc) for _, c, sc in s2_kept]
        rep2 = HalvingStageReport(
            stage=2,
            evaluated=eval_counts["stage2"],
            survivors=len(stage2_survivors),
            eliminated_ids=stage2_eliminated,
        )

        # Stage 3: full evaluation on top K2 finalists
        def _default_key(val: Any) -> float:
            if isinstance(val, CandidateScore):
                return float(val.final_score)
            return float(val)

        key_fn = stage3_score_key or _default_key
        s3_results: List[Tuple[int, T, Any]] = []
        for idx, (cand, _) in enumerate(stage2_survivors):
            eval_counts["stage3"] += 1
            res = stage3_fn(cand)
            s3_results.append((idx, cand, res))

        s3_results.sort(key=lambda item: (-key_fn(item[2]), item[0]))
        finalists = [(c, res) for _, c, res in s3_results]
        rep3 = HalvingStageReport(
            stage=3,
            evaluated=eval_counts["stage3"],
            survivors=len(finalists),
            eliminated_ids=[],
        )

        return HalvingResult(
            finalists=finalists,
            stage1_survivors=stage1_survivors,
            stage2_survivors=stage2_survivors,
            stage_reports=[rep1, rep2, rep3],
            eval_counts=eval_counts,
        )

    def run_tournament_round(
        self,
        recipes: Sequence[ModelRecipe],
        builder: ModelBuilder,
        judge: TournamentJudge,
        calibration_acts: Dict[str, np.ndarray],
        seed: int = 42,
        inference_fn: Optional[Callable[[ModelState, str], str]] = None,
    ) -> HalvingResult:
        """Convenience wrapper integrating ModelBuilder + TournamentJudge."""
        built_cache: Dict[str, ModelState] = {}

        def _get_state(recipe: ModelRecipe) -> ModelState:
            if recipe.recipe_id not in built_cache:
                idx = next((i for i, r in enumerate(recipes) if r.recipe_id == recipe.recipe_id), 0)
                built_cache[recipe.recipe_id] = builder.build(
                    recipe,
                    calibration_acts=calibration_acts,
                    seed=seed + idx,
                )
            return built_cache[recipe.recipe_id]

        def stage1_fn(recipe: ModelRecipe) -> Tuple[bool, float]:
            state = _get_state(recipe)
            ok, mean_mse, mean_drift = judge._forward_loss(state)
            if not ok:
                return False, 0.0
            fast_proxy = float(math.exp(-mean_mse)) - min(0.25, 0.20 * max(0.0, mean_drift - 0.25))
            return True, fast_proxy

        def stage2_fn(recipe: ModelRecipe) -> float:
            state = _get_state(recipe)
            ok, mean_mse, _ = judge._forward_loss(state)
            return float(math.exp(-mean_mse)) if ok else 0.0

        def stage3_fn(recipe: ModelRecipe) -> CandidateScore:
            state = _get_state(recipe)
            return judge.evaluate_candidate(state, inference_fn=inference_fn)

        return self.run(
            candidates=recipes,
            stage1_fn=stage1_fn,
            stage2_fn=stage2_fn,
            stage3_fn=stage3_fn,
        )


# ---------------------------------------------------------------------------
# 3. QualityDiversityArchive (MAP-Elites + Pareto + Automatic Rollback)
# ---------------------------------------------------------------------------


@dataclass
class ArchiveEntry:
    recipe: ModelRecipe
    score: CandidateScore
    domain_strength_bin: str
    merge_method: str
    generation: int
    domain_accuracies: Dict[str, float] = field(default_factory=dict)

    @property
    def cell_key(self) -> Tuple[str, str]:
        return (self.domain_strength_bin, self.merge_method)


@dataclass
class GenerationCommitResult:
    generation: int
    accepted: bool
    rolled_back: bool
    prev_best_score: Optional[float]
    generation_best_score: Optional[float]
    inserted_cells: List[Tuple[str, str]]
    archive_size: int


class QualityDiversityArchive:
    """MAP-Elites archive indexed by `(domain_strength_bin, merge_method)` with rollback."""

    def __init__(self, regression_tolerance: float = 0.0):
        if regression_tolerance < 0.0:
            raise ValueError("regression_tolerance must be non-negative")
        self.regression_tolerance = float(regression_tolerance)
        self.cells: Dict[Tuple[str, str], ArchiveEntry] = {}
        self._snapshots: List[Dict[Tuple[str, str], ArchiveEntry]] = []
        self.rollback_count: int = 0
        self.history: List[GenerationCommitResult] = []

    @staticmethod
    def classify_domain_strength_bin(
        score: CandidateScore,
        domain_accuracies: Optional[Dict[str, float]] = None,
        exam_domains: Optional[Dict[str, str]] = None,
        dominance_margin: float = 0.08,
    ) -> str:
        """Assign a deterministic `domain_strength_bin` label for MAP-Elites indexing."""
        accs: Dict[str, float] = {}
        if domain_accuracies:
            accs = {str(k): float(v) for k, v in domain_accuracies.items()}
        elif exam_domains:
            missed_set = set(score.missed_ids)
            totals: Dict[str, int] = {}
            passed: Dict[str, int] = {}
            for item_id, domain in exam_domains.items():
                totals[domain] = totals.get(domain, 0) + 1
                if item_id not in missed_set:
                    passed[domain] = passed.get(domain, 0) + 1
            accs = {d: passed.get(d, 0) / max(1, tot) for d, tot in totals.items()}

        if accs:
            ranked = sorted(accs.items(), key=lambda kv: (-kv[1], kv[0]))
            top_domain, top_val = ranked[0]
            if len(ranked) == 1 or (top_val - ranked[1][1]) >= dominance_margin:
                return f"{top_domain}_specialist"
            return "balanced"

        # Fallback tiering based on stage3_score when per-domain breakdown is absent.
        if score.stage3_score >= 0.80:
            return "high_accuracy"
        if score.stage3_score >= 0.50:
            return "mid_accuracy"
        return "low_accuracy"

    def best_entry(self) -> Optional[ArchiveEntry]:
        if not self.cells:
            return None
        return max(
            self.cells.values(),
            key=lambda e: (e.score.final_score, -e.score.drift_penalty, e.recipe.recipe_id),
        )

    def best_score(self) -> Optional[float]:
        best = self.best_entry()
        return best.score.final_score if best is not None else None

    def _insert_candidate(
        self,
        recipe: ModelRecipe,
        score: CandidateScore,
        generation: int,
        domain_strength_bin: Optional[str] = None,
        domain_accuracies: Optional[Dict[str, float]] = None,
        exam_domains: Optional[Dict[str, str]] = None,
    ) -> Optional[Tuple[str, str]]:
        if not score.sanity_ok:
            return None
        bin_name = domain_strength_bin or self.classify_domain_strength_bin(
            score,
            domain_accuracies=domain_accuracies,
            exam_domains=exam_domains,
        )
        cell_key = (bin_name, recipe.merge_method)
        existing = self.cells.get(cell_key)
        is_better = existing is None or (
            score.final_score > existing.score.final_score
            or (
                math.isclose(score.final_score, existing.score.final_score, abs_tol=1e-9)
                and score.drift_penalty < existing.score.drift_penalty
            )
        )
        if not is_better:
            return None

        self.cells[cell_key] = ArchiveEntry(
            recipe=copy.deepcopy(recipe),
            score=copy.deepcopy(score),
            domain_strength_bin=bin_name,
            merge_method=recipe.merge_method,
            generation=generation,
            domain_accuracies=dict(domain_accuracies or {}),
        )
        return cell_key

    def commit_generation(
        self,
        generation: int,
        evaluated: Sequence[Tuple[ModelRecipe, CandidateScore]],
        domain_bins: Optional[Dict[str, str]] = None,
        domain_accuracies_map: Optional[Dict[str, Dict[str, float]]] = None,
        exam_domains: Optional[Dict[str, str]] = None,
    ) -> GenerationCommitResult:
        """Commit a generation's winners to MAP-Elites cells, rolling back if peak quality regresses."""
        pre_snapshot = copy.deepcopy(self.cells)
        prev_best = self.best_score()

        sane_scores = [sc.final_score for _, sc in evaluated if sc.sanity_ok]
        gen_best = max(sane_scores) if sane_scores else None

        # Automatic regression protection: if the entire generation regressed below the
        # archive's previous peak beyond tolerance, roll back to the pre-generation snapshot.
        if prev_best is not None and (
            gen_best is None or gen_best < (prev_best - self.regression_tolerance)
        ):
            self.cells = pre_snapshot
            self.rollback_count += 1
            res = GenerationCommitResult(
                generation=generation,
                accepted=False,
                rolled_back=True,
                prev_best_score=prev_best,
                generation_best_score=gen_best,
                inserted_cells=[],
                archive_size=len(self.cells),
            )
            self.history.append(res)
            return res

        self._snapshots.append(pre_snapshot)
        inserted: List[Tuple[str, str]] = []
        bins_map = domain_bins or {}
        accs_map = domain_accuracies_map or {}

        for recipe, score in evaluated:
            cell = self._insert_candidate(
                recipe=recipe,
                score=score,
                generation=generation,
                domain_strength_bin=bins_map.get(recipe.recipe_id),
                domain_accuracies=accs_map.get(recipe.recipe_id),
                exam_domains=exam_domains,
            )
            if cell is not None:
                inserted.append(cell)

        res = GenerationCommitResult(
            generation=generation,
            accepted=True,
            rolled_back=False,
            prev_best_score=prev_best,
            generation_best_score=gen_best,
            inserted_cells=inserted,
            archive_size=len(self.cells),
        )
        self.history.append(res)
        return res

    def rollback(self, steps: int = 1) -> bool:
        """Manually roll back the archive by `steps` committed generations."""
        if steps <= 0 or len(self._snapshots) < steps:
            return False
        target_snapshot: Optional[Dict[Tuple[str, str], ArchiveEntry]] = None
        for _ in range(steps):
            target_snapshot = self._snapshots.pop()
        if target_snapshot is not None:
            self.cells = target_snapshot
            self.rollback_count += 1
            return True
        return False

    def elites(self) -> List[ArchiveEntry]:
        """Return all archive elites sorted by `final_score` descending."""
        return sorted(
            self.cells.values(),
            key=lambda e: (-e.score.final_score, e.score.drift_penalty, e.cell_key),
        )

    def pareto_front(self) -> List[ArchiveEntry]:
        """Return non-dominated elites maximizing `final_score` and minimizing `drift_penalty`."""
        entries = self.elites()
        front: List[ArchiveEntry] = []
        for cand in entries:
            dominated = False
            for other in entries:
                if other is cand:
                    continue
                ge_score = other.score.final_score >= cand.score.final_score
                le_drift = other.score.drift_penalty <= cand.score.drift_penalty
                strict = (
                    other.score.final_score > cand.score.final_score
                    or other.score.drift_penalty < cand.score.drift_penalty
                )
                if ge_score and le_drift and strict:
                    dominated = True
                    break
            if not dominated:
                front.append(cand)
        return front

    def sample_elite_pair(self, rng: np.random.Generator) -> Tuple[ArchiveEntry, ArchiveEntry]:
        """Sample two elites from the archive, preferring distinct cells when available."""
        entries = self.elites()
        if not entries:
            raise ValueError("Cannot sample from an empty QualityDiversityArchive")
        if len(entries) == 1:
            return entries[0], entries[0]
        idx_a, idx_b = rng.choice(len(entries), size=2, replace=False)
        return entries[int(idx_a)], entries[int(idx_b)]


# ---------------------------------------------------------------------------
# 4. AdaptiveMutator
# ---------------------------------------------------------------------------


class AdaptiveMutator:
    """Combines two-elite crossover, Gaussian hyperparameter jitter, and plugin toggling."""

    def __init__(
        self,
        available_plugins: Optional[List[Dict[str, str]]] = None,
        merge_methods: Sequence[str] = ("ties", "dare"),
        weight_sigma: float = 0.06,
        density_sigma: float = 0.07,
        norm_sigma: float = 0.025,
        damping_log_sigma: float = 0.25,
        plugin_toggle_prob: float = 0.30,
        method_flip_prob: float = 0.15,
        seed: int = 42,
    ):
        self.available_plugins = list(available_plugins or [])
        self.merge_methods = tuple(merge_methods)
        self.weight_sigma = float(weight_sigma)
        self.density_sigma = float(density_sigma)
        self.norm_sigma = float(norm_sigma)
        self.damping_log_sigma = float(damping_log_sigma)
        self.plugin_toggle_prob = float(plugin_toggle_prob)
        self.method_flip_prob = float(method_flip_prob)
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _plugin_path(plugin_entry: Dict[str, Any]) -> str:
        return str(plugin_entry.get("path") or plugin_entry.get("plugin_path") or "")

    def crossover(
        self,
        parent_a: ModelRecipe,
        parent_b: ModelRecipe,
        child_id: str,
    ) -> ModelRecipe:
        """Uniform + arithmetic crossover between two archive elite recipes."""
        alpha = float(self.rng.uniform(0.25, 0.75))

        parts_a = {p["name"]: float(p["weight"]) for p in parent_a.mix_parts}
        parts_b = {p["name"]: float(p["weight"]) for p in parent_b.mix_parts}
        all_names = sorted(set(parts_a.keys()) | set(parts_b.keys()))

        child_mix: List[Dict[str, Any]] = []
        for name in all_names:
            if name in parts_a and name in parts_b:
                w = alpha * parts_a[name] + (1.0 - alpha) * parts_b[name]
            elif name in parts_a:
                w = parts_a[name] * alpha
            else:
                w = parts_b[name] * (1.0 - alpha)
            child_mix.append({"name": name, "weight": round(float(np.clip(w, 0.05, 0.90)), 3)})

        merge_method = parent_a.merge_method if self.rng.random() < 0.5 else parent_b.merge_method
        trim_density = alpha * parent_a.trim_density + (1.0 - alpha) * parent_b.trim_density
        align_damping = math.exp(
            alpha * math.log(max(1e-4, parent_a.align_damping))
            + (1.0 - alpha) * math.log(max(1e-4, parent_b.align_damping))
        )
        align_max_rel_norm = (
            alpha * parent_a.align_max_rel_norm + (1.0 - alpha) * parent_b.align_max_rel_norm
        )
        enable_layer_align = bool(
            parent_a.enable_layer_align if self.rng.random() < 0.5 else parent_b.enable_layer_align
        )

        # Union plugins from both parents, deduplicated by path.
        merged_plugins: Dict[str, Dict[str, Any]] = {}
        for plug in list(parent_a.scout_plugins) + list(parent_b.scout_plugins):
            p_path = self._plugin_path(plug)
            if p_path and p_path not in merged_plugins:
                merged_plugins[p_path] = copy.deepcopy(plug)

        return ModelRecipe(
            recipe_id=child_id,
            base_model=parent_a.base_model,
            mix_parts=child_mix,
            merge_method=merge_method,
            trim_density=round(float(np.clip(trim_density, 0.15, 0.95)), 3),
            enable_layer_align=enable_layer_align,
            align_damping=round(float(np.clip(align_damping, 1e-3, 5.0)), 5),
            align_max_rel_norm=round(float(np.clip(align_max_rel_norm, 0.05, 0.35)), 4),
            scout_plugins=list(merged_plugins.values()),
        )

    def mutate(
        self,
        recipe: ModelRecipe,
        mutation_scale: float = 1.0,
        complementary_donor: Optional[str] = None,
    ) -> ModelRecipe:
        """Apply Gaussian hyperparameter jitter, optional method flip, and plugin toggling."""
        scale = max(0.1, float(mutation_scale))
        mutated = copy.deepcopy(recipe)

        # 1) Gaussian jitter on donor mix weights
        new_mix: List[Dict[str, Any]] = []
        present_names = set()
        for part in mutated.mix_parts:
            jitter = float(self.rng.normal(0.0, self.weight_sigma * scale))
            new_w = float(np.clip(float(part["weight"]) + jitter, 0.05, 0.90))
            new_mix.append({"name": part["name"], "weight": round(new_w, 3)})
            present_names.add(part["name"])

        if complementary_donor and complementary_donor not in present_names and complementary_donor != mutated.base_model:
            new_mix.append(
                {
                    "name": complementary_donor,
                    "weight": round(float(self.rng.uniform(0.15, 0.45)), 3),
                }
            )
        mutated.mix_parts = new_mix

        # 2) Gaussian jitter on continuous merge/alignment hyperparameters
        mutated.trim_density = round(
            float(np.clip(mutated.trim_density + self.rng.normal(0.0, self.density_sigma * scale), 0.15, 0.95)),
            3,
        )
        log_damp = math.log(max(1e-4, mutated.align_damping)) + float(
            self.rng.normal(0.0, self.damping_log_sigma * scale)
        )
        mutated.align_damping = round(float(np.clip(math.exp(log_damp), 1e-3, 5.0)), 5)
        mutated.align_max_rel_norm = round(
            float(np.clip(mutated.align_max_rel_norm + self.rng.normal(0.0, self.norm_sigma * scale), 0.05, 0.35)),
            4,
        )

        # 3) Optional merge method flip to explore neighboring MAP-Elites columns
        if len(self.merge_methods) > 1 and self.rng.random() < self.method_flip_prob:
            alternatives = [m for m in self.merge_methods if m != mutated.merge_method]
            mutated.merge_method = str(alternatives[int(self.rng.integers(0, len(alternatives)))])

        # 4) Plugin toggling (add/remove available plugins + jitter active strength)
        if self.available_plugins:
            active_by_path: Dict[str, Dict[str, Any]] = {
                self._plugin_path(p): copy.deepcopy(p) for p in mutated.scout_plugins if self._plugin_path(p)
            }
            for avail in self.available_plugins:
                p_path = self._plugin_path(avail)
                if not p_path:
                    continue
                if self.rng.random() < self.plugin_toggle_prob:
                    if p_path in active_by_path:
                        del active_by_path[p_path]
                    else:
                        active_by_path[p_path] = {
                            "path": p_path,
                            "config": {"strength": round(float(self.rng.uniform(0.02, 0.15)), 3)},
                        }
            # Jitter strengths of remaining active plugins
            for p_entry in active_by_path.values():
                cfg = dict(p_entry.get("config", {}))
                if "strength" in cfg:
                    s_new = float(np.clip(float(cfg["strength"]) + self.rng.normal(0.0, 0.015 * scale), 0.01, 0.30))
                    cfg["strength"] = round(s_new, 3)
                    p_entry["config"] = cfg
            mutated.scout_plugins = list(active_by_path.values())

        return mutated

    def propose_offspring(
        self,
        archive: QualityDiversityArchive,
        round_idx: int,
        n_children: int = 8,
        mutation_scale: Optional[float] = None,
        card_index: Optional[BehavioralCardIndex] = None,
        target_weakness: Optional[Union[np.ndarray, Sequence[float]]] = None,
    ) -> List[ModelRecipe]:
        """Generate `n_children` recipes via elite crossover + adaptive Gaussian mutation + plugin toggling."""
        if mutation_scale is None:
            # Automatically widen exploration if the archive recently rolled back.
            recent_rollback = bool(archive.history and archive.history[-1].rolled_back)
            mutation_scale = 1.35 if recent_rollback else 1.0

        complementary_pool: List[str] = []
        if card_index is not None and target_weakness is not None:
            retrieved = card_index.retrieve_complementary(target_weakness, top_k=3)
            complementary_pool = [name for name, _ in retrieved]

        children: List[ModelRecipe] = []
        for i in range(n_children):
            parent_a, parent_b = archive.sample_elite_pair(self.rng)
            child = self.crossover(
                parent_a.recipe,
                parent_b.recipe,
                child_id=f"qd_r{round_idx}_cand_{i}",
            )
            donor_hint = complementary_pool[i % len(complementary_pool)] if complementary_pool else None
            child = self.mutate(
                child,
                mutation_scale=mutation_scale,
                complementary_donor=donor_hint,
            )
            children.append(child)
        return children
