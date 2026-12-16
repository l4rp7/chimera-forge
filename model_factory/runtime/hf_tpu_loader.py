"""Production Hugging Face + Safetensors + TPU v5e-8 sharded model loader and Parts Bin warehouse.

Designed for Kaggle TPU v5e-8 (8 chips, 16 GB HBM/chip, 128 GB total HBM, ~330 GB host CPU RAM)
with zero module-level `torch` imports. Uses pure NumPy with optional lazy imports of `jax`,
`safetensors`, and `huggingface_hub`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from model_factory.config import V2_FRONTIER_MODELS

GIB = float(1024**3)

DTYPE_BYTES: Dict[str, float] = {
    "float32": 4.0,
    "fp32": 4.0,
    "bfloat16": 2.0,
    "bf16": 2.0,
    "float16": 2.0,
    "fp16": 2.0,
    "float8_e4m3fn": 1.0,
    "float8_e5m2": 1.0,
    "fp8": 1.0,
    "int8": 1.0,
    "uint8": 1.0,
    "int4": 0.5,
    "nf4": 0.5,
    "fp4": 0.5,
}

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


class MemoryBudgetExceededError(RuntimeError):
    """Raised when a model's planned per-chip HBM usage exceeds the TPU safety ceiling."""


@dataclass(frozen=True)
class TPUTopology:
    """Physical TPU slice specification and safety limits."""

    name: str = "tpu-v5e-8"
    num_chips: int = 8
    hbm_per_chip_gb: float = 16.0
    safety_ceiling_gb: float = 14.5
    host_cpu_ram_gb: float = 330.0

    @property
    def total_hbm_gb(self) -> float:
        return self.num_chips * self.hbm_per_chip_gb


TPUV5E8_TOPOLOGY = TPUTopology()


@dataclass(frozen=True)
class ModelArchitectureProfile:
    """Architecture metadata used for TPU v5e-8 memory planning and sharding."""

    repo_id: str
    family: str
    total_params_b: float
    active_params_b: float
    default_dtype: str
    num_layers: int
    hidden_size: int
    num_experts: int
    num_active_experts: int
    num_kv_heads: int
    head_dim: int
    ngram_offload_params_b: float = 0.0
    ngram_offload_dtype: str = "bfloat16"
    default_cpu_offload_modules: Tuple[str, ...] = ()
    context_length: int = 262144


SUPPORTED_MODEL_PROFILES: Dict[str, ModelArchitectureProfile] = {
    "google/gemma-4-26B-A4B-it": ModelArchitectureProfile(
        repo_id="google/gemma-4-26B-A4B-it",
        family="gemma4",
        total_params_b=25.2,
        active_params_b=3.8,
        default_dtype="bfloat16",
        num_layers=30,
        hidden_size=3840,
        num_experts=128,
        num_active_experts=8,
        num_kv_heads=8,
        head_dim=256,
        ngram_offload_params_b=0.0,
        ngram_offload_dtype="bfloat16",
        default_cpu_offload_modules=(),
        context_length=262144,
    ),
    "Qwen/Qwen4-35B-A3B-FP8": ModelArchitectureProfile(
        repo_id="Qwen/Qwen4-35B-A3B-FP8",
        family="qwen4",
        total_params_b=35.0,
        active_params_b=3.0,
        default_dtype="float8_e4m3fn",
        num_layers=40,
        hidden_size=2048,
        num_experts=256,
        num_active_experts=8,
        num_kv_heads=4,
        head_dim=128,
        ngram_offload_params_b=20.0,
        ngram_offload_dtype="bfloat16",
        default_cpu_offload_modules=(
            "model.ngram_embeddings",
            "model.layers.2.ngram_embeddings",
        ),
        context_length=1048576,
    ),
    "Qwen/Qwen4-35B-A3B": ModelArchitectureProfile(
        repo_id="Qwen/Qwen4-35B-A3B",
        family="qwen4",
        total_params_b=35.0,
        active_params_b=3.0,
        default_dtype="bfloat16",
        num_layers=40,
        hidden_size=2048,
        num_experts=256,
        num_active_experts=8,
        num_kv_heads=4,
        head_dim=128,
        ngram_offload_params_b=20.0,
        ngram_offload_dtype="bfloat16",
        default_cpu_offload_modules=(
            "model.ngram_embeddings",
            "model.layers.2.ngram_embeddings",
        ),
        context_length=1048576,
    ),
}


@dataclass(frozen=True)
class MeshConfig:
    """Logical TPU mesh axes for expert/tensor/FSDP sharding."""

    axes: Tuple[Tuple[str, int], ...]

    @property
    def axis_names(self) -> Tuple[str, ...]:
        return tuple(name for name, _ in self.axes)

    @property
    def axis_sizes(self) -> Tuple[int, ...]:
        return tuple(size for _, size in self.axes)

    @property
    def total_chips(self) -> int:
        prod = 1
        for _, size in self.axes:
            prod *= size
        return prod

    def as_dict(self) -> Dict[str, int]:
        return dict(self.axes)


@dataclass(frozen=True)
class TensorShardingRule:
    """Pattern-based sharding and device placement rule."""

    pattern: str
    partition_spec: Tuple[Optional[str], ...]
    placement: str = "tpu_hbm"  # "tpu_hbm" or "cpu_ram"


@dataclass(frozen=True)
class MemoryFootprint:
    """Exact per-chip HBM and host CPU RAM memory breakdown (in GiB)."""

    repo_id: str
    dtype: str
    num_chips: int
    hbm_per_chip_gb: float
    safety_ceiling_gb: float
    tpu_weights_total_gb: float
    tpu_weights_per_chip_gb: float
    kv_cache_per_chip_gb: float
    activations_per_chip_gb: float
    xla_overhead_per_chip_gb: float
    total_hbm_per_chip_gb: float
    headroom_per_chip_gb: float
    cpu_offload_total_gb: float
    within_safety_ceiling: bool


@dataclass(frozen=True)
class ShardingPlan:
    """Complete TPU v5e-8 sharding, placement, and memory budget plan."""

    repo_id: str
    profile: ModelArchitectureProfile
    topology: TPUTopology
    mesh: MeshConfig
    memory: MemoryFootprint
    cpu_offload_modules: Tuple[str, ...]
    sharding_rules: Tuple[TensorShardingRule, ...]

    def is_cpu_offloaded(self, tensor_name: str) -> bool:
        """Return True if a tensor should reside in host CPU RAM rather than TPU HBM."""
        if not self.cpu_offload_modules:
            return False
        low = tensor_name.lower()
        for mod in self.cpu_offload_modules:
            m = mod.lower()
            if low == m or low.startswith(m + ".") or m in low:
                return True
        return False

    def resolve_placement(self, tensor_name: str) -> str:
        """Return 'cpu_ram' or 'tpu_hbm' for a given parameter tensor name."""
        if self.is_cpu_offloaded(tensor_name):
            return "cpu_ram"
        return "tpu_hbm"

    def resolve_partition_spec(
        self,
        tensor_name: str,
        ndim: int = 2,
    ) -> Tuple[Optional[str], ...]:
        """Assign sharding axes for a tensor based on the ordered sharding rules."""
        if self.is_cpu_offloaded(tensor_name):
            return tuple(None for _ in range(ndim))

        for rule in self.sharding_rules:
            if re.search(rule.pattern, tensor_name):
                spec = rule.partition_spec
                if len(spec) == ndim:
                    return spec
                if len(spec) > ndim:
                    return spec[:ndim]
                return spec + tuple(None for _ in range(ndim - len(spec)))

        return tuple(None for _ in range(ndim))


class TPUMemoryPlanner:
    """Computes exact per-chip HBM footprints and 8-chip sharding plans for TPU v5e-8."""

    def __init__(self, topology: Optional[TPUTopology] = None):
        self.topology = topology or TPUV5E8_TOPOLOGY

    def resolve_profile(self, repo_id_or_key: str) -> ModelArchitectureProfile:
        """Resolve a model architecture profile from HF repo_id or V2_FRONTIER_MODELS key."""
        if repo_id_or_key in SUPPORTED_MODEL_PROFILES:
            return SUPPORTED_MODEL_PROFILES[repo_id_or_key]

        if repo_id_or_key in V2_FRONTIER_MODELS:
            cfg_spec = V2_FRONTIER_MODELS[repo_id_or_key]
            if cfg_spec.repo_id in SUPPORTED_MODEL_PROFILES:
                return SUPPORTED_MODEL_PROFILES[cfg_spec.repo_id]
            return ModelArchitectureProfile(
                repo_id=cfg_spec.repo_id,
                family="generic",
                total_params_b=cfg_spec.total_params_b,
                active_params_b=cfg_spec.active_params_b,
                default_dtype=cfg_spec.dtype,
                num_layers=32,
                hidden_size=4096,
                num_experts=8,
                num_active_experts=2,
                num_kv_heads=8,
                head_dim=128,
                default_cpu_offload_modules=cfg_spec.cpu_offload_modules,
                context_length=cfg_spec.context_length,
            )

        lowered = repo_id_or_key.lower()
        for known_repo, profile in SUPPORTED_MODEL_PROFILES.items():
            if known_repo.lower() == lowered:
                return profile

        if "gemma-4-26b" in lowered or "gemma4_26b" in lowered:
            return SUPPORTED_MODEL_PROFILES["google/gemma-4-26B-A4B-it"]
        if "qwen4-35b" in lowered and "fp8" in lowered:
            return SUPPORTED_MODEL_PROFILES["Qwen/Qwen4-35B-A3B-FP8"]
        if "qwen4-35b" in lowered or "qwen4_35b" in lowered:
            return SUPPORTED_MODEL_PROFILES["Qwen/Qwen4-35B-A3B"]

        raise ValueError(
            f"Unsupported model '{repo_id_or_key}'. Known models: "
            f"{sorted(SUPPORTED_MODEL_PROFILES.keys())}"
        )

    @staticmethod
    def bytes_per_param(dtype: str) -> float:
        key = dtype.lower().strip()
        if key not in DTYPE_BYTES:
            raise ValueError(f"Unsupported dtype '{dtype}'. Known: {sorted(DTYPE_BYTES.keys())}")
        return DTYPE_BYTES[key]

    def _default_mesh(self, profile: ModelArchitectureProfile) -> MeshConfig:
        chips = self.topology.num_chips
        if chips == 8:
            # 4-way Expert/FSDP parallel x 2-way Tensor parallel matches TPU v5e-8 ICI torus.
            if profile.num_experts >= 8:
                return MeshConfig(axes=(("ep", 4), ("tp", 2)))
            return MeshConfig(axes=(("fsdp", 4), ("tp", 2)))
        return MeshConfig(axes=(("fsdp", chips),))

    def _default_sharding_rules(
        self,
        profile: ModelArchitectureProfile,
        mesh: MeshConfig,
        cpu_offload_modules: Tuple[str, ...],
    ) -> Tuple[TensorShardingRule, ...]:
        axis_names = mesh.axis_names
        primary_axis = axis_names[0]
        tp_axis = axis_names[1] if len(axis_names) > 1 else axis_names[0]

        rules: List[TensorShardingRule] = []
        for mod in cpu_offload_modules:
            rules.append(
                TensorShardingRule(
                    pattern=re.escape(mod),
                    partition_spec=(None, None),
                    placement="cpu_ram",
                )
            )

        rules.extend(
            [
                # MoE experts: shard expert dimension across ep/fsdp and hidden across tp
                TensorShardingRule(
                    pattern=r"experts\..*(?:gate_proj|up_proj|w1|w3)",
                    partition_spec=(primary_axis, tp_axis),
                ),
                TensorShardingRule(
                    pattern=r"experts\..*(?:down_proj|w2)",
                    partition_spec=(tp_axis, primary_axis),
                ),
                TensorShardingRule(
                    pattern=r"(?:mlp|moe)\.experts",
                    partition_spec=(primary_axis, tp_axis),
                ),
                # Router / gate weights are tiny and replicated for fast dispatch
                TensorShardingRule(
                    pattern=r"(?:router|moe\.gate|block_sparse_moe\.gate)",
                    partition_spec=(None, None),
                ),
                # Attention & Gated DeltaNet projections
                TensorShardingRule(
                    pattern=r"(?:q_proj|k_proj|v_proj|in_proj|qkv_proj)",
                    partition_spec=(tp_axis, primary_axis),
                ),
                TensorShardingRule(
                    pattern=r"(?:o_proj|out_proj)",
                    partition_spec=(primary_axis, tp_axis),
                ),
                # Token embeddings & LM head sharded across vocab/primary axis
                TensorShardingRule(
                    pattern=r"(?:embed_tokens|lm_head)",
                    partition_spec=(primary_axis, tp_axis),
                ),
                # Norms and biases replicated
                TensorShardingRule(
                    pattern=r"(?:norm|bias)",
                    partition_spec=(None,),
                ),
            ]
        )
        return tuple(rules)

    def estimate_memory(
        self,
        profile: ModelArchitectureProfile,
        *,
        dtype: Optional[str] = None,
        enable_cpu_offload: bool = True,
        batch_size: int = 1,
        seq_len: int = 8192,
        kv_dtype: str = "bfloat16",
        xla_overhead_gb: float = 1.25,
    ) -> MemoryFootprint:
        """Compute exact per-chip TPU HBM and host CPU RAM usage in GiB."""
        eff_dtype = (dtype or profile.default_dtype).lower()
        bpp = self.bytes_per_param(eff_dtype)
        kv_bpp = self.bytes_per_param(kv_dtype)
        ngram_bpp = self.bytes_per_param(profile.ngram_offload_dtype)

        num_chips = self.topology.num_chips
        base_weight_bytes = profile.total_params_b * 1e9 * bpp
        ngram_bytes = profile.ngram_offload_params_b * 1e9 * ngram_bpp

        if enable_cpu_offload and profile.ngram_offload_params_b > 0.0:
            tpu_weight_bytes = base_weight_bytes
            cpu_offload_bytes = ngram_bytes
        else:
            tpu_weight_bytes = base_weight_bytes + ngram_bytes
            cpu_offload_bytes = 0.0

        tpu_weights_total_gb = tpu_weight_bytes / GIB
        tpu_weights_per_chip_gb = tpu_weights_total_gb / num_chips
        cpu_offload_total_gb = cpu_offload_bytes / GIB

        # KV cache: 2 (K, V) * num_layers * batch_size * seq_len * num_kv_heads * head_dim * kv_bpp
        kv_total_bytes = (
            2.0
            * profile.num_layers
            * max(1, batch_size)
            * max(1, seq_len)
            * profile.num_kv_heads
            * profile.head_dim
            * kv_bpp
        )
        kv_cache_per_chip_gb = (kv_total_bytes / GIB) / num_chips

        # Activation & MoE all-to-all dispatch workspace scales with active params & sequence length
        # ~4 bytes per active hidden token * active_experts * batch * seq / chips (bounded estimate)
        act_bytes = (
            max(1, batch_size)
            * max(1, seq_len)
            * profile.hidden_size
            * max(2, profile.num_active_experts)
            * 4.0
        )
        activations_per_chip_gb = max(0.50, (act_bytes / GIB) / num_chips)

        total_hbm_per_chip_gb = (
            tpu_weights_per_chip_gb
            + kv_cache_per_chip_gb
            + activations_per_chip_gb
            + xla_overhead_gb
        )
        headroom_per_chip_gb = self.topology.hbm_per_chip_gb - total_hbm_per_chip_gb
        within_safety = total_hbm_per_chip_gb < self.topology.safety_ceiling_gb

        return MemoryFootprint(
            repo_id=profile.repo_id,
            dtype=eff_dtype,
            num_chips=num_chips,
            hbm_per_chip_gb=self.topology.hbm_per_chip_gb,
            safety_ceiling_gb=self.topology.safety_ceiling_gb,
            tpu_weights_total_gb=round(tpu_weights_total_gb, 4),
            tpu_weights_per_chip_gb=round(tpu_weights_per_chip_gb, 4),
            kv_cache_per_chip_gb=round(kv_cache_per_chip_gb, 4),
            activations_per_chip_gb=round(activations_per_chip_gb, 4),
            xla_overhead_per_chip_gb=round(xla_overhead_gb, 4),
            total_hbm_per_chip_gb=round(total_hbm_per_chip_gb, 4),
            headroom_per_chip_gb=round(headroom_per_chip_gb, 4),
            cpu_offload_total_gb=round(cpu_offload_total_gb, 4),
            within_safety_ceiling=within_safety,
        )

    def build_plan(
        self,
        repo_id: str,
        *,
        dtype: Optional[str] = None,
        enable_cpu_offload: bool = True,
        batch_size: int = 1,
        seq_len: int = 8192,
        kv_dtype: str = "bfloat16",
        xla_overhead_gb: float = 1.25,
        strict: bool = True,
    ) -> ShardingPlan:
        """Build and optionally validate a complete TPU v5e-8 sharding & offload plan."""
        profile = self.resolve_profile(repo_id)
        mesh = self._default_mesh(profile)
        offload_modules = profile.default_cpu_offload_modules if enable_cpu_offload else ()
        memory = self.estimate_memory(
            profile,
            dtype=dtype,
            enable_cpu_offload=enable_cpu_offload,
            batch_size=batch_size,
            seq_len=seq_len,
            kv_dtype=kv_dtype,
            xla_overhead_gb=xla_overhead_gb,
        )
        rules = self._default_sharding_rules(profile, mesh, offload_modules)
        plan = ShardingPlan(
            repo_id=profile.repo_id,
            profile=profile,
            topology=self.topology,
            mesh=mesh,
            memory=memory,
            cpu_offload_modules=offload_modules,
            sharding_rules=rules,
        )
        if strict and not self.validate_plan(plan):
            raise MemoryBudgetExceededError(
                f"{profile.repo_id} ({memory.dtype}) requires {memory.total_hbm_per_chip_gb:.2f} "
                f"GiB/chip on {self.topology.name}, exceeding the "
                f"{self.topology.safety_ceiling_gb:.2f} GiB/chip safety ceiling "
                f"(enable_cpu_offload={enable_cpu_offload})."
            )
        return plan

    def validate_plan(self, plan: ShardingPlan) -> bool:
        """Verify mesh size matches topology and per-chip HBM is strictly below safety ceiling."""
        return (
            plan.mesh.total_chips == self.topology.num_chips
            and plan.memory.total_hbm_per_chip_gb < self.topology.safety_ceiling_gb
        )


def _extract_layer_index(tensor_name: str) -> Optional[int]:
    match = _LAYER_INDEX_RE.search(tensor_name)
    if not match:
        return None
    return int(match.group(1))


def _deterministic_seed(repo_id: str, tensor_name: str, base_seed: int) -> int:
    digest = hashlib.sha256(f"{repo_id}:{tensor_name}:{base_seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _build_synthetic_manifest(
    profile: ModelArchitectureProfile,
    num_layers: int,
    hidden_dim: int,
) -> Dict[str, Tuple[int, ...]]:
    """Build a compact, architecturally faithful tensor manifest for offline/synthetic runs."""
    manifest: Dict[str, Tuple[int, ...]] = {
        "model.embed_tokens.weight": (256, hidden_dim),
        "model.norm.weight": (hidden_dim,),
        "lm_head.weight": (256, hidden_dim),
    }

    if profile.family == "qwen4":
        manifest["model.ngram_embeddings.weight"] = (512, hidden_dim)

    num_layers = max(1, num_layers)
    moe_dim = max(16, hidden_dim // 2)
    for idx in range(num_layers):
        prefix = f"model.layers.{idx}"
        manifest[f"{prefix}.self_attn.q_proj.weight"] = (hidden_dim, hidden_dim)
        manifest[f"{prefix}.self_attn.k_proj.weight"] = (hidden_dim // 2, hidden_dim)
        manifest[f"{prefix}.self_attn.v_proj.weight"] = (hidden_dim // 2, hidden_dim)
        manifest[f"{prefix}.self_attn.o_proj.weight"] = (hidden_dim, hidden_dim)
        manifest[f"{prefix}.input_layernorm.weight"] = (hidden_dim,)
        manifest[f"{prefix}.post_attention_layernorm.weight"] = (hidden_dim,)
        manifest[f"{prefix}.mlp.router.weight"] = (8, hidden_dim)
        manifest[f"{prefix}.mlp.experts.gate_proj.weight"] = (8, moe_dim, hidden_dim)
        manifest[f"{prefix}.mlp.experts.up_proj.weight"] = (8, moe_dim, hidden_dim)
        manifest[f"{prefix}.mlp.experts.down_proj.weight"] = (8, hidden_dim, moe_dim)

        if profile.family == "qwen4" and idx == 2:
            manifest[f"{prefix}.ngram_embeddings.weight"] = (512, hidden_dim)

    return manifest


class LazyModelWeights:
    """Lazy, memory-efficient weight handle supporting safetensors mmap, CPU RAM, or synthetic tensors."""

    def __init__(
        self,
        repo_id: str,
        sharding_plan: ShardingPlan,
        *,
        backend: str,
        tensor_names: Sequence[str],
        safetensors_handles: Optional[Dict[str, Tuple[Any, str]]] = None,
        cpu_tensors: Optional[Dict[str, np.ndarray]] = None,
        npz_archives: Optional[Dict[str, Tuple[Path, str]]] = None,
        synthetic_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
        seed: int = 42,
    ):
        self.repo_id = repo_id
        self.sharding_plan = sharding_plan
        self.backend = backend
        self.is_synthetic = backend == "synthetic_lazy"
        self._tensor_names: List[str] = list(tensor_names)
        self._safetensors_handles = safetensors_handles or {}
        self._cpu_tensors = cpu_tensors or {}
        self._npz_archives = npz_archives or {}
        self._synthetic_shapes = synthetic_shapes or {}
        self._seed = seed
        self._open_files: List[Any] = []
        self._layer_map: Dict[int, List[str]] = {}
        self._non_layer_names: List[str] = []
        self._index_layers()

    def _index_layers(self) -> None:
        self._layer_map.clear()
        self._non_layer_names.clear()
        for name in self._tensor_names:
            idx = _extract_layer_index(name)
            if idx is None:
                self._non_layer_names.append(name)
            else:
                self._layer_map.setdefault(idx, []).append(name)

    def keys(self) -> List[str]:
        return list(self._tensor_names)

    def __len__(self) -> int:
        return len(self._tensor_names)

    def __contains__(self, name: str) -> bool:
        return name in self._tensor_names

    def layer_indices(self) -> List[int]:
        return sorted(self._layer_map.keys())

    def layer_tensor_names(self, layer_idx: int) -> List[str]:
        if layer_idx not in self._layer_map:
            raise KeyError(
                f"Layer {layer_idx} not found in '{self.repo_id}'. "
                f"Available layers: {self.layer_indices()}"
            )
        return list(self._layer_map[layer_idx])

    def get_tensor(self, name: str) -> np.ndarray:
        """Materialize and return a single tensor as a NumPy array on demand."""
        if name in self._cpu_tensors:
            return self._cpu_tensors[name]

        if name in self._safetensors_handles:
            handle, key = self._safetensors_handles[name]
            return np.asarray(handle.get_tensor(key))

        if name in self._npz_archives:
            path, key = self._npz_archives[name]
            with np.load(path, allow_pickle=False) as archive:
                return np.array(archive[key], copy=True)

        if name in self._synthetic_shapes:
            shape = self._synthetic_shapes[name]
            rng = np.random.default_rng(_deterministic_seed(self.repo_id, name, self._seed))
            scale = 1.0 / np.sqrt(max(1, shape[-1]))
            arr = rng.normal(loc=0.0, scale=scale, size=shape).astype(np.float32)
            return arr

        raise KeyError(f"Tensor '{name}' not found in '{self.repo_id}'.")

    def get_layer(
        self,
        layer_idx: int,
        *,
        include_cpu_offloaded: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Materialize only the tensors belonging to `layer_idx`."""
        names = self.layer_tensor_names(layer_idx)
        result: Dict[str, np.ndarray] = {}
        for name in names:
            if not include_cpu_offloaded and self.sharding_plan.is_cpu_offloaded(name):
                continue
            result[name] = self.get_tensor(name)
        return result

    def iter_layers(
        self,
        *,
        include_cpu_offloaded: bool = True,
    ) -> Iterator[Tuple[int, Dict[str, np.ndarray]]]:
        """Stream layers one by one without materializing the full model."""
        for idx in self.layer_indices():
            yield idx, self.get_layer(idx, include_cpu_offloaded=include_cpu_offloaded)

    def cpu_ram_bytes(self) -> int:
        """Bytes currently resident in host CPU RAM for this handle."""
        return sum(int(arr.nbytes) for arr in self._cpu_tensors.values())

    def shard_tensor(
        self,
        name: str,
        tensor: Optional[np.ndarray] = None,
        *,
        use_jax: bool = False,
    ) -> Any:
        """Shard a tensor across TPU chips (via lazy JAX when available, else NumPy view/splits)."""
        arr = self.get_tensor(name) if tensor is None else np.asarray(tensor)
        placement = self.sharding_plan.resolve_placement(name)
        if placement == "cpu_ram":
            return arr

        spec = self.sharding_plan.resolve_partition_spec(name, ndim=arr.ndim)
        if use_jax:
            try:
                import jax  # type: ignore
                from jax.sharding import Mesh, NamedSharding, PartitionSpec  # type: ignore

                devices = jax.devices()
                if len(devices) == self.sharding_plan.mesh.total_chips:
                    mesh_arr = np.array(devices).reshape(self.sharding_plan.mesh.axis_sizes)
                    mesh = Mesh(mesh_arr, self.sharding_plan.mesh.axis_names)
                    sharding = NamedSharding(mesh, PartitionSpec(*spec))
                    return jax.device_put(arr, sharding)
            except Exception:
                # Gracefully fall back to pure NumPy when JAX/TPU runtime is absent.
                pass

        return arr

    def close(self) -> None:
        for handle in self._open_files:
            closer = getattr(handle, "__exit__", None)
            if callable(closer):
                try:
                    closer(None, None, None)
                except Exception:
                    pass
        self._open_files.clear()

    def __enter__(self) -> "LazyModelWeights":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _try_open_safetensors_dir(
    local_dir: Path,
    repo_id: str,
    plan: ShardingPlan,
) -> Optional[LazyModelWeights]:
    st_files = sorted(local_dir.glob("*.safetensors"))
    if not st_files:
        return None
    try:
        from safetensors import safe_open  # type: ignore
    except ImportError:
        return None

    handles: Dict[str, Tuple[Any, str]] = {}
    open_files: List[Any] = []
    tensor_names: List[str] = []
    for path in st_files:
        ctx = safe_open(str(path), framework="numpy")
        reader = ctx.__enter__()
        open_files.append(ctx)
        for key in reader.keys():
            handles[key] = (reader, key)
            tensor_names.append(key)

    weights = LazyModelWeights(
        repo_id=repo_id,
        sharding_plan=plan,
        backend="safetensors_mmap",
        tensor_names=tensor_names,
        safetensors_handles=handles,
    )
    weights._open_files = open_files
    return weights


def _try_open_npz_dir(
    local_dir: Path,
    repo_id: str,
    plan: ShardingPlan,
) -> Optional[LazyModelWeights]:
    npz_files = sorted(local_dir.glob("*.npz"))
    if not npz_files:
        return None

    npz_map: Dict[str, Tuple[Path, str]] = {}
    tensor_names: List[str] = []
    for path in npz_files:
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                npz_map[key] = (path, key)
                tensor_names.append(key)

    return LazyModelWeights(
        repo_id=repo_id,
        sharding_plan=plan,
        backend="npz_lazy",
        tensor_names=tensor_names,
        npz_archives=npz_map,
    )


def load_hf_weights_lazy(
    repo_id: str,
    *,
    local_dir: Optional[Union[str, Path]] = None,
    dtype: Optional[str] = None,
    enable_cpu_offload: bool = True,
    allow_network: bool = False,
    synthetic_fallback: bool = True,
    synthetic_layers: int = 4,
    synthetic_hidden_dim: int = 64,
    seed: int = 42,
    planner: Optional[TPUMemoryPlanner] = None,
    strict_memory_budget: bool = True,
) -> LazyModelWeights:
    """Load HF checkpoint weights lazily via safetensors mmap with graceful offline/synthetic fallback.

    Resolution order:
    1. Local directory `.safetensors` (mmap via lazy `safetensors.safe_open(..., framework="numpy")`).
    2. Local directory `.npz` (lazy pure-NumPy archive fallback).
    3. Hugging Face Hub `snapshot_download` (only when `allow_network=True` and `huggingface_hub` is installed).
    4. Deterministic synthetic lazy tensors when offline or `safetensors` is unavailable (if `synthetic_fallback=True`).
    """
    mem_planner = planner or TPUMemoryPlanner()
    plan = mem_planner.build_plan(
        repo_id,
        dtype=dtype,
        enable_cpu_offload=enable_cpu_offload,
        strict=strict_memory_budget,
    )

    resolved_dir: Optional[Path] = Path(local_dir) if local_dir is not None else None

    if resolved_dir is not None and resolved_dir.exists():
        st_weights = _try_open_safetensors_dir(resolved_dir, plan.repo_id, plan)
        if st_weights is not None:
            return st_weights
        npz_weights = _try_open_npz_dir(resolved_dir, plan.repo_id, plan)
        if npz_weights is not None:
            return npz_weights

    if allow_network:
        try:
            from huggingface_hub import snapshot_download  # type: ignore

            snap_path = Path(
                snapshot_download(
                    repo_id=plan.repo_id,
                    allow_patterns=["*.safetensors", "config.json", "model.safetensors.index.json"],
                    local_dir=str(resolved_dir) if resolved_dir is not None else None,
                )
            )
            st_weights = _try_open_safetensors_dir(snap_path, plan.repo_id, plan)
            if st_weights is not None:
                return st_weights
        except Exception:
            if not synthetic_fallback:
                raise

    if not synthetic_fallback:
        raise FileNotFoundError(
            f"Unable to load '{plan.repo_id}' from local_dir={local_dir!r} "
            f"(allow_network={allow_network}, synthetic_fallback=False)."
        )

    manifest = _build_synthetic_manifest(
        plan.profile,
        num_layers=synthetic_layers,
        hidden_dim=synthetic_hidden_dim,
    )
    return LazyModelWeights(
        repo_id=plan.repo_id,
        sharding_plan=plan,
        backend="synthetic_lazy",
        tensor_names=list(manifest.keys()),
        synthetic_shapes=manifest,
        seed=seed,
    )


@dataclass
class WarehouseEntry:
    """Metadata and lazy handle for a donor or promoted champion in the Parts Bin."""

    model_id: str
    repo_id: str
    storage_mode: str
    weights: LazyModelWeights
    is_promoted_winner: bool = False
    parent_ids: Tuple[str, ...] = ()
    score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ActiveLayerBuffer:
    """Bounded LRU working buffer representing tensors currently staged on active TPU/NumPy memory."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max(1, int(max_bytes))
        self._slots: "OrderedDict[Tuple[str, int], Tuple[Dict[str, Any], int]]" = OrderedDict()
        self.current_bytes: int = 0
        self.stream_count: int = 0
        self.eviction_count: int = 0

    @staticmethod
    def _estimate_payload_bytes(tensors: Mapping[str, Any]) -> int:
        total = 0
        for val in tensors.values():
            nbytes = getattr(val, "nbytes", None)
            if isinstance(nbytes, (int, np.integer)):
                total += int(nbytes)
            else:
                total += int(np.asarray(val).nbytes)
        return total

    def get(self, key: Tuple[str, int]) -> Optional[Dict[str, Any]]:
        if key not in self._slots:
            return None
        self._slots.move_to_end(key)
        return self._slots[key][0]

    def put(self, key: Tuple[str, int], tensors: Dict[str, Any]) -> None:
        payload_bytes = self._estimate_payload_bytes(tensors)
        if key in self._slots:
            _, old_bytes = self._slots.pop(key)
            self.current_bytes -= old_bytes

        while self._slots and (self.current_bytes + payload_bytes > self.max_bytes):
            _, (_, evicted_bytes) = self._slots.popitem(last=False)
            self.current_bytes -= evicted_bytes
            self.eviction_count += 1

        self._slots[key] = (tensors, payload_bytes)
        self.current_bytes += payload_bytes
        self.stream_count += 1

    def release(self, model_id: Optional[str] = None, layer_idx: Optional[int] = None) -> int:
        removed = 0
        for key in list(self._slots.keys()):
            m_id, l_idx = key
            if model_id is not None and m_id != model_id:
                continue
            if layer_idx is not None and l_idx != layer_idx:
                continue
            _, nbytes = self._slots.pop(key)
            self.current_bytes -= nbytes
            removed += 1
        return removed

    @property
    def current_gb(self) -> float:
        return self.current_bytes / GIB

    def active_keys(self) -> List[Tuple[str, int]]:
        return list(self._slots.keys())


class PartsBinWarehouse:
    """Host CPU-RAM & lazy safetensors mmap warehouse for donor models and promoted winners.

    Donor models remain cold in host CPU RAM or lazy disk mmap. Only explicitly requested
    layer tensors are streamed into the bounded active TPU/NumPy working buffer on demand.
    """

    def __init__(
        self,
        *,
        planner: Optional[TPUMemoryPlanner] = None,
        max_active_buffer_gb: float = 4.0,
        max_cpu_ram_gb: float = 280.0,
        storage_dir: Optional[Union[str, Path]] = None,
    ):
        self.planner = planner or TPUMemoryPlanner()
        self.max_cpu_ram_gb = max_cpu_ram_gb
        self.storage_dir = Path(storage_dir) if storage_dir is not None else None
        self.active_buffer = ActiveLayerBuffer(max_bytes=int(max_active_buffer_gb * GIB))
        self._entries: Dict[str, WarehouseEntry] = {}

    def register_donor(
        self,
        model_id: str,
        weights: LazyModelWeights,
        *,
        is_promoted_winner: bool = False,
        parent_ids: Sequence[str] = (),
        score: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> WarehouseEntry:
        entry = WarehouseEntry(
            model_id=model_id,
            repo_id=weights.repo_id,
            storage_mode=weights.backend,
            weights=weights,
            is_promoted_winner=is_promoted_winner,
            parent_ids=tuple(parent_ids),
            score=score,
            metadata=dict(metadata or {}),
        )
        self._entries[model_id] = entry
        return entry

    def load_donor(
        self,
        model_id: str,
        repo_id: str,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        **loader_kwargs: Any,
    ) -> WarehouseEntry:
        """Load a donor model lazily into the Parts Bin without populating the active TPU buffer."""
        weights = load_hf_weights_lazy(repo_id, planner=self.planner, **loader_kwargs)
        return self.register_donor(model_id, weights, metadata=metadata)

    def get_entry(self, model_id: str) -> WarehouseEntry:
        if model_id not in self._entries:
            raise KeyError(
                f"Model '{model_id}' not found in PartsBinWarehouse. "
                f"Available: {sorted(self._entries.keys())}"
            )
        return self._entries[model_id]

    def list_models(self, *, winners_only: bool = False) -> List[str]:
        if not winners_only:
            return list(self._entries.keys())
        return [mid for mid, entry in self._entries.items() if entry.is_promoted_winner]

    def list_layers(self, model_id: str) -> List[int]:
        return self.get_entry(model_id).weights.layer_indices()

    def stream_layer(
        self,
        model_id: str,
        layer_idx: int,
        *,
        include_cpu_offloaded: bool = False,
        use_jax: bool = False,
    ) -> Dict[str, Any]:
        """Stream only the requested layer's tensors into the active TPU/NumPy buffer on demand."""
        entry = self.get_entry(model_id)
        cache_key = (model_id, layer_idx)
        cached = self.active_buffer.get(cache_key)
        if cached is not None and not include_cpu_offloaded:
            return cached

        raw_layer = entry.weights.get_layer(
            layer_idx,
            include_cpu_offloaded=include_cpu_offloaded,
        )
        staged: Dict[str, Any] = {
            name: entry.weights.shard_tensor(name, tensor=arr, use_jax=use_jax)
            for name, arr in raw_layer.items()
        }
        self.active_buffer.put(cache_key, staged)
        return staged

    def stream_tensor(
        self,
        model_id: str,
        tensor_name: str,
        *,
        use_jax: bool = False,
    ) -> Any:
        """Stream a single tensor on demand (respecting CPU-offload placement)."""
        entry = self.get_entry(model_id)
        return entry.weights.shard_tensor(tensor_name, use_jax=use_jax)

    def release_active_buffer(
        self,
        model_id: Optional[str] = None,
        layer_idx: Optional[int] = None,
    ) -> int:
        return self.active_buffer.release(model_id=model_id, layer_idx=layer_idx)

    def promote_winner(
        self,
        winner_id: str,
        tensors: Mapping[str, np.ndarray],
        *,
        parent_ids: Sequence[str] = (),
        score: Optional[float] = None,
        base_repo_id: str = "google/gemma-4-26B-A4B-it",
        persist_to_disk: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> WarehouseEntry:
        """Promote a tournament winner into the Parts Bin so future rounds can stream from it."""
        if not tensors:
            raise ValueError("Cannot promote a winner with an empty tensor dictionary.")

        plan = self.planner.build_plan(base_repo_id, strict=True)
        copied = {name: np.array(arr, copy=True) for name, arr in tensors.items()}

        if persist_to_disk and self.storage_dir is not None:
            winner_dir = self.storage_dir / winner_id
            winner_dir.mkdir(parents=True, exist_ok=True)
            persisted = self._persist_tensors(winner_dir, copied)
            if persisted == "safetensors_mmap":
                weights = _try_open_safetensors_dir(winner_dir, plan.repo_id, plan)
                assert weights is not None
            else:
                weights = _try_open_npz_dir(winner_dir, plan.repo_id, plan)
                assert weights is not None
        else:
            weights = LazyModelWeights(
                repo_id=plan.repo_id,
                sharding_plan=plan,
                backend="cpu_ram",
                tensor_names=list(copied.keys()),
                cpu_tensors=copied,
            )

        return self.register_donor(
            model_id=winner_id,
            weights=weights,
            is_promoted_winner=True,
            parent_ids=parent_ids,
            score=score,
            metadata=metadata,
        )

    @staticmethod
    def _persist_tensors(target_dir: Path, tensors: Dict[str, np.ndarray]) -> str:
        try:
            from safetensors.numpy import save_file  # type: ignore

            save_file(tensors, str(target_dir / "model.safetensors"))
            return "safetensors_mmap"
        except ImportError:
            np.savez(target_dir / "model.npz", **tensors)
            return "npz_lazy"

    def cpu_ram_usage_gb(self) -> float:
        total_bytes = sum(entry.weights.cpu_ram_bytes() for entry in self._entries.values())
        return total_bytes / GIB

    def active_buffer_usage_gb(self) -> float:
        return self.active_buffer.current_gb

    def stats(self) -> Dict[str, Any]:
        return {
            "total_models": len(self._entries),
            "promoted_winners": len(self.list_models(winners_only=True)),
            "cpu_ram_gb": round(self.cpu_ram_usage_gb(), 6),
            "active_buffer_gb": round(self.active_buffer_usage_gb(), 6),
            "active_layers_cached": len(self.active_buffer.active_keys()),
            "stream_count": self.active_buffer.stream_count,
            "eviction_count": self.active_buffer.eviction_count,
        }

    def close(self) -> None:
        self.release_active_buffer()
        for entry in self._entries.values():
            entry.weights.close()
