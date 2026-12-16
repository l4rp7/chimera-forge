"""Configuration and Kaggle API / TPU v5e-8 routing for Model Factory V2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    total_params_b: float
    active_params_b: float
    dtype: str = "bfloat16"
    cpu_offload_modules: tuple[str, ...] = ()
    context_length: int = 262144
    notes: str = ""


V2_FRONTIER_MODELS: Dict[str, ModelSpec] = {
    "qwen4_35b_a3b": ModelSpec(
        repo_id="Qwen/Qwen4-35B-A3B",
        total_params_b=35.0,
        active_params_b=3.0,
        dtype="float8_e4m3fn",
        cpu_offload_modules=("model.ngram_embeddings",),
        context_length=1048576,
        notes="Hybrid Gated DeltaNet + Qwen Sparse Attention + 256-expert MoE; offload 20B layer-2 n-gram table to Kaggle CPU RAM.",
    ),
    "qwen4_35b_a3b_fp8": ModelSpec(
        repo_id="Qwen/Qwen4-35B-A3B-FP8",
        total_params_b=35.0,
        active_params_b=3.0,
        dtype="float8_e4m3fn",
        cpu_offload_modules=("model.ngram_embeddings",),
        context_length=1048576,
        notes="Pre-quantized FP8 checkpoint for fast TPU v5e-8 sharding.",
    ),
    "gemma4_26b_a4b": ModelSpec(
        repo_id="google/gemma-4-26B-A4B-it",
        total_params_b=25.2,
        active_params_b=3.8,
        dtype="bfloat16",
        cpu_offload_modules=(),
        context_length=262144,
        notes="Apache 2.0 sparse MoE (~50 GB in BF16 across 8 TPU chips; ~78 GB HBM headroom).",
    ),
}


@dataclass
class FactoryConfig:
    primary_model_key: str = "gemma4_26b_a4b"
    secondary_model_key: str = "qwen4_35b_a3b_fp8"
    tpu_chips: int = 8
    hbm_per_chip_gb: float = 16.0
    total_run_minutes: int = 60
    tournament_rounds: int = 4
    candidates_per_round: int = 16
    stage2_survivors: int = 6
    stage3_finalists: int = 3
    polish_minutes: int = 8
    jepa_loss_weight: float = 0.25
    enable_wsp_boost: bool = True
    daily_api_budget_usd: float = 10.0
    seed: int = 42
    output_dir: str = "/kaggle/working/champion"
    heavy_model_preferences: List[str] = field(
        default_factory=lambda: [
            "deepseek-v4-pro",
            "claude-opus",
            "claude-sonnet",
            "gemini-3-pro",
            "gemini-2.5-pro",
            "gpt-5",
            "gpt-4o",
        ]
    )
    fast_model_preferences: List[str] = field(
        default_factory=lambda: [
            "deepseek-v4-flash",
            "gemini-3-flash",
            "gemini-2.5-flash",
            "claude-haiku",
            "gpt-5-mini",
            "gpt-4o-mini",
        ]
    )


class KaggleAPIRouter:
    """Dynamically discovers and routes Kaggle's live `kaggle_benchmarks` LLM catalog."""

    def __init__(self, config: FactoryConfig, mock_catalog: Optional[Dict[str, Any]] = None):
        self.config = config
        self.spent_usd: float = 0.0
        self.catalog: Dict[str, Any] = {}
        self.heavy_model_id: Optional[str] = None
        self.fast_model_id: Optional[str] = None
        self._discover_catalog(mock_catalog)

    def _discover_catalog(self, mock_catalog: Optional[Dict[str, Any]]) -> None:
        if mock_catalog is not None:
            self.catalog = dict(mock_catalog)
        else:
            try:
                import kaggle_benchmarks as kbench  # type: ignore

                self.catalog = dict(getattr(kbench, "llms", {}))
            except Exception:
                self.catalog = {}

        keys = list(self.catalog.keys())
        self.heavy_model_id = self._match_preference(keys, self.config.heavy_model_preferences)
        self.fast_model_id = self._match_preference(keys, self.config.fast_model_preferences)

    @staticmethod
    def _match_preference(keys: List[str], preferences: List[str]) -> Optional[str]:
        lowered = [(k, k.lower()) for k in keys]
        for pref in preferences:
            p = pref.lower()
            for orig, low in lowered:
                if p in low:
                    return orig
        return keys[0] if keys else None

    def summary(self) -> Dict[str, Any]:
        return {
            "available_count": len(self.catalog),
            "heavy_model": self.heavy_model_id,
            "fast_model": self.fast_model_id,
            "budget_usd": self.config.daily_api_budget_usd,
            "spent_usd": round(self.spent_usd, 4),
        }

    def prompt(self, text: str, tier: str = "fast", estimated_cost_usd: float = 0.05) -> Optional[str]:
        """Call Kaggle's live model proxy while enforcing the daily dollar budget."""
        if self.spent_usd + estimated_cost_usd > self.config.daily_api_budget_usd:
            return None
        model_id = self.heavy_model_id if tier == "heavy" else self.fast_model_id
        if not model_id or model_id not in self.catalog:
            return None
        llm = self.catalog[model_id]
        self.spent_usd += estimated_cost_usd
        if callable(llm):
            return str(llm(text))
        if hasattr(llm, "prompt"):
            return str(llm.prompt(text))
        return None
