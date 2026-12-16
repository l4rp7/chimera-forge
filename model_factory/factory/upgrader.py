"""Tournament Upgrader: reads Judge failure logs and mutates recipes for the next round."""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from model_factory.config import KaggleAPIRouter
from model_factory.factory.builder import ModelRecipe
from model_factory.judge.exams import CandidateScore


class TournamentUpgrader:
    """Evolves top-performing recipes across tournament rounds using API critique + mutation."""

    def __init__(
        self,
        donor_names: List[str],
        scout_plugins: List[Dict[str, str]],
        api_router: Optional[KaggleAPIRouter] = None,
        seed: int = 42,
    ):
        self.donor_names = donor_names
        self.scout_plugins = scout_plugins
        self.api_router = api_router
        self.rng = np.random.default_rng(seed)

    def initial_population(self, base_model: str, n: int = 8) -> List[ModelRecipe]:
        recipes: List[ModelRecipe] = []
        specialists = [d for d in self.donor_names if d != base_model]
        for i in range(n):
            mix = []
            for s in specialists:
                w = float(np.round(self.rng.uniform(0.10, 0.65), 3))
                mix.append({"name": s, "weight": w})
            plugs = []
            if self.scout_plugins and (i % 2 == 1):
                p = self.scout_plugins[i % len(self.scout_plugins)]
                plugs.append({"path": p["plugin_path"], "config": {"strength": 0.05}})
            recipes.append(
                ModelRecipe(
                    recipe_id=f"r0_cand_{i}",
                    base_model=base_model,
                    mix_parts=mix,
                    merge_method="ties" if i % 2 == 0 else "dare",
                    trim_density=float(np.round(self.rng.uniform(0.25, 0.85), 2)),
                    enable_layer_align=(i > 0),  # Keep candidate 0 unaligned as a control baseline
                    align_damping=float(10.0 ** self.rng.uniform(-2.0, 0.0)),
                    align_max_rel_norm=float(np.round(self.rng.uniform(0.08, 0.25), 3)),
                    scout_plugins=plugs,
                )
            )
        return recipes

    def propose_next_round(
        self,
        round_idx: int,
        scored_parents: List[Tuple[ModelRecipe, CandidateScore]],
        n_children: int = 8,
    ) -> List[ModelRecipe]:
        ranked = sorted(scored_parents, key=lambda pair: pair[1].final_score, reverse=True)
        elites = ranked[: max(2, min(4, len(ranked)))]

        # Optional API critique to guide damping/merge bias (budget-capped).
        api_hint: Optional[str] = None
        if self.api_router is not None:
            summary = [
                {
                    "id": r.recipe_id,
                    "score": s.final_score,
                    "drift": s.drift_penalty,
                    "missed": len(s.missed_ids),
                    "method": r.merge_method,
                    "damping": round(r.align_damping, 4),
                }
                for r, s in elites
            ]
            api_hint = self.api_router.prompt(
                f"Round {round_idx} elite tournament results: {json.dumps(summary)}. "
                "Suggest in one short sentence whether to tighten damping or raise merge weights.",
                tier="heavy",
                estimated_cost_usd=0.20,
            )

        tighten_damping = bool(api_hint and "tight" in api_hint.lower())
        children: List[ModelRecipe] = []
        for i in range(n_children):
            parent_recipe, _ = elites[i % len(elites)]
            new_mix = []
            for part in parent_recipe.mix_parts:
                jitter = float(self.rng.normal(0.0, 0.07))
                new_w = float(np.clip(part["weight"] + jitter, 0.05, 0.90))
                new_mix.append({"name": part["name"], "weight": round(new_w, 3)})

            damp_factor = float(self.rng.uniform(1.0, 1.8) if tighten_damping else self.rng.uniform(0.6, 1.5))
            new_damping = float(np.clip(parent_recipe.align_damping * damp_factor, 1e-3, 5.0))
            new_norm = float(np.clip(parent_recipe.align_max_rel_norm + self.rng.normal(0.0, 0.03), 0.05, 0.35))
            new_density = float(np.clip(parent_recipe.trim_density + self.rng.normal(0.0, 0.08), 0.15, 0.95))

            children.append(
                ModelRecipe(
                    recipe_id=f"r{round_idx}_cand_{i}",
                    base_model=parent_recipe.base_model,
                    mix_parts=new_mix,
                    merge_method=parent_recipe.merge_method,
                    trim_density=round(new_density, 2),
                    enable_layer_align=True,
                    align_damping=round(new_damping, 5),
                    align_max_rel_norm=round(new_norm, 3),
                    scout_plugins=list(parent_recipe.scout_plugins),
                )
            )
        return children
