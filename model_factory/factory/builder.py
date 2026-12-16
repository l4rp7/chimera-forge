"""Model Builder: compiles a JSON recipe into an assembled, Woodbury-aligned candidate model.

Upgraded V2 Builder:
  - Supports TIES, DARE, Della-Merging (magnitude-aware adaptive pruning), and SLERP.
  - Uses fast WoodburyLayerAlignPlugin (O(N^3) Woodbury fast path when N < d_in).
  - Caches imported Paper Scout plugin modules to avoid repeated disk/import overhead.
  - Attaches exact merge telemetry (relative L2 shift, cosine similarity, effective rank).
"""

from __future__ import annotations

import importlib.util
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from model_factory.plugins.advanced_merge import (
    compute_merge_telemetry,
    della_merge,
    slerp_merge,
)
from model_factory.plugins.merge_ops import (
    ModelState,
    compute_task_vector,
    dare_dropout_merge,
    ties_merge,
)
from model_factory.plugins.woodbury_align import WoodburyLayerAlignPlugin


@dataclass
class ModelRecipe:
    recipe_id: str
    base_model: str
    mix_parts: List[Dict[str, Any]] = field(default_factory=list)
    merge_method: str = "della"  # "ties", "dare", "della", or "slerp"
    trim_density: float = 0.35
    enable_layer_align: bool = True
    align_damping: float = 0.1
    align_max_rel_norm: float = 0.15
    scout_plugins: List[Dict[str, Any]] = field(default_factory=list)


class ModelBuilder:
    """Executes ModelRecipe over the in-RAM Parts Bin + Plugins without any SGD."""

    def __init__(self, parts_bin: Dict[str, Dict[str, np.ndarray]]):
        self.parts_bin = parts_bin
        self.layer_aligner = WoodburyLayerAlignPlugin()
        self._plugin_cache: Dict[str, Any] = {}

    def _load_scout_plugin(self, plug_path: pathlib.Path) -> Any:
        key = str(plug_path.resolve())
        if key in self._plugin_cache:
            return self._plugin_cache[key]
        if not plug_path.exists():
            return None
        spec = importlib.util.spec_from_file_location(plug_path.stem, str(plug_path))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._plugin_cache[key] = mod
            return mod
        return None

    def build(
        self,
        recipe: ModelRecipe,
        calibration_acts: Dict[str, np.ndarray],
        seed: int = 42,
    ) -> ModelState:
        if recipe.base_model not in self.parts_bin:
            raise KeyError(f"Base model {recipe.base_model!r} not found in parts_bin")

        base_w = self.parts_bin[recipe.base_model]
        task_vectors: List[Dict[str, np.ndarray]] = []
        scales: List[float] = []
        donor_dicts: List[Dict[str, np.ndarray]] = []

        for part in recipe.mix_parts:
            part_name = part["name"]
            if part_name not in self.parts_bin:
                continue
            donor_w = self.parts_bin[part_name]
            donor_dicts.append(donor_w)
            tv = compute_task_vector(donor_w, base_w)
            task_vectors.append(tv)
            scales.append(float(part.get("weight", 0.3)))

        method = recipe.merge_method.lower()
        if method == "slerp" and donor_dicts:
            merged = {k: v.copy() for k, v in base_w.items()}
            for donor_w, scale in zip(donor_dicts, scales):
                t = float(np.clip(scale, 0.0, 1.0))
                merged = slerp_merge(merged, donor_w, t=t)
        elif method == "della":
            merged = della_merge(
                base_w,
                task_vectors,
                scales,
                drop_rate=max(0.05, min(0.85, 1.0 - recipe.trim_density)),
                epsilon=0.1,
                seed=seed,
            )
        elif method == "dare":
            merged = dare_dropout_merge(
                base_w,
                task_vectors,
                scales,
                drop_rate=max(0.05, 1.0 - recipe.trim_density),
                seed=seed,
            )
        else:
            merged = ties_merge(
                base_w,
                task_vectors,
                scales,
                trim_density=recipe.trim_density,
            )

        telemetry = compute_merge_telemetry(base_w, merged)
        state = ModelState(
            name=recipe.recipe_id,
            weights=merged,
            metadata={
                "recipe": recipe.__dict__.copy(),
                "merge_telemetry": telemetry,
            },
        )

        # Apply any Paper Scout plugins that passed AST + latency smoke testing.
        for plug in recipe.scout_plugins:
            mod = self._load_scout_plugin(pathlib.Path(plug["path"]))
            if mod is not None and hasattr(mod, "apply_weights"):
                state = ModelState(
                    name=state.name,
                    weights=mod.apply_weights(state.weights, plug.get("config", {})),
                    metadata=state.metadata,
                )

        # Run fast zero-gradient Woodbury/Cholesky sequential layer alignment.
        if recipe.enable_layer_align:
            state = self.layer_aligner.apply(
                state,
                config={
                    "damping": recipe.align_damping,
                    "max_rel_norm": recipe.align_max_rel_norm,
                },
                calibration_acts=calibration_acts,
            )
        return state
