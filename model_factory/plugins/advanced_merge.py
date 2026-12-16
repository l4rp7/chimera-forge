"""Production weight-space and MoE merging operators (pure NumPy, optional lazy JAX).

Implements:
- ``slerp_merge``: Spherical linear interpolation with collinear linear fallback.
- ``della_merge``: Magnitude-aware adaptive pruning (MAGRUDE), unbiased rescaling, and sign election.
- ``moe_router_blend``: Domain-prior MoE router blending with row-wise norm stability and entropy collapse guard.
- ``layer_splice``: Multi-donor layer-by-layer hybrid assembly with shape validation and telemetry.
- ``compute_merge_telemetry``: Relative L2 shift, cosine similarity, and spectral effective rank summary.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

TensorLike = Union[np.ndarray, Any]
WeightDict = Dict[str, np.ndarray]

_JAX_MODULE: Optional[Any] = None
_JAX_CHECKED: bool = False


def _get_lazy_jax() -> Optional[Any]:
    """Lazily import ``jax.numpy`` only when explicitly requested."""
    global _JAX_MODULE, _JAX_CHECKED
    if not _JAX_CHECKED:
        _JAX_CHECKED = True
        try:
            import jax.numpy as jnp  # type: ignore[import-not-found]

            _JAX_MODULE = jnp
        except Exception:
            _JAX_MODULE = None
    return _JAX_MODULE


def _as_numpy(arr: TensorLike) -> np.ndarray:
    """Convert a NumPy or lazy JAX array-like object to a NumPy ndarray."""
    return np.asarray(arr)


def _slerp_tensor(
    w_a: np.ndarray,
    w_b: np.ndarray,
    t: float,
    dot_threshold: float = 0.9995,
) -> np.ndarray:
    """Spherical linear interpolation between two tensors with safe linear fallback."""
    a_arr = _as_numpy(w_a)
    b_arr = _as_numpy(w_b)
    if a_arr.shape != b_arr.shape:
        raise ValueError(
            f"SLERP shape mismatch: {a_arr.shape} vs {b_arr.shape}"
        )

    t_val = float(t)
    out_dtype = a_arr.dtype if np.issubdtype(a_arr.dtype, np.floating) else np.float32

    if t_val == 0.0:
        return a_arr.astype(out_dtype, copy=True)
    if t_val == 1.0:
        return b_arr.astype(out_dtype, copy=True)

    a = a_arr.astype(np.float64, copy=False)
    b = b_arr.astype(np.float64, copy=False)

    a_flat = a.ravel()
    b_flat = b.ravel()
    norm_a = float(np.linalg.norm(a_flat))
    norm_b = float(np.linalg.norm(b_flat))

    if norm_a < 1e-12 or norm_b < 1e-12:
        lerp = (1.0 - t_val) * a + t_val * b
        return lerp.astype(out_dtype)

    dot = float(np.clip(np.dot(a_flat / norm_a, b_flat / norm_b), -1.0, 1.0))

    # Fall back to linear interpolation when vectors are nearly collinear or anti-collinear.
    if abs(dot) >= float(dot_threshold):
        lerp = (1.0 - t_val) * a + t_val * b
        return lerp.astype(out_dtype)

    omega = float(np.arccos(dot))
    sin_omega = float(np.sin(omega))
    if abs(sin_omega) < 1e-12:
        lerp = (1.0 - t_val) * a + t_val * b
        return lerp.astype(out_dtype)

    coeff_a = float(np.sin((1.0 - t_val) * omega) / sin_omega)
    coeff_b = float(np.sin(t_val * omega) / sin_omega)
    out = coeff_a * a + coeff_b * b
    return out.astype(out_dtype)


def slerp_merge(
    w_a: Union[np.ndarray, Mapping[str, np.ndarray]],
    w_b: Union[np.ndarray, Mapping[str, np.ndarray]],
    t: float,
    dot_threshold: float = 0.9995,
) -> Union[np.ndarray, WeightDict]:
    """Spherical linear interpolation (SLERP) for tensors or weight dictionaries.

    Safely falls back to linear interpolation when vectors are nearly collinear
    (``|cos(theta)| >= dot_threshold``) or near-zero in norm.

    Args:
        w_a: First weight tensor or weight dictionary (returned at ``t=0.0``).
        w_b: Second weight tensor or weight dictionary (returned at ``t=1.0``).
        t: Interpolation factor (typically in ``[0.0, 1.0]``).
        dot_threshold: Cosine similarity threshold above which linear fallback activates.

    Returns:
        Interpolated tensor or weight dictionary matching the input type.
    """
    if isinstance(w_a, Mapping) and isinstance(w_b, Mapping):
        merged: WeightDict = {}
        for key, val_a in w_a.items():
            if key in w_b:
                merged[key] = _slerp_tensor(val_a, w_b[key], t, dot_threshold=dot_threshold)
            else:
                merged[key] = _as_numpy(val_a).copy()
        return merged

    if isinstance(w_a, Mapping) or isinstance(w_b, Mapping):
        raise TypeError("w_a and w_b must both be arrays or both be weight mappings.")

    return _slerp_tensor(w_a, w_b, t, dot_threshold=dot_threshold)


def della_merge(
    base: Mapping[str, np.ndarray],
    task_vectors: Sequence[Mapping[str, np.ndarray]],
    scales: Sequence[float],
    drop_rate: float = 0.3,
    epsilon: float = 0.1,
    seed: int = 42,
) -> WeightDict:
    """DELLA-Merging: magnitude-aware adaptive pruning (MAGRUDE), rescaling, and sign election.

    Assigns lower drop probabilities ``(drop_rate - epsilon)`` to largest-magnitude
    delta entries and higher drop probabilities ``(drop_rate + epsilon)`` to smallest-magnitude
    entries, rescales surviving deltas by ``1 / (1 - p_i)`` to preserve expectation,
    and resolves sign conflicts via majority sign election and disjoint averaging.

    Args:
        base: Base model weight dictionary.
        task_vectors: Sequence of task vector dicts (``specialist - base``).
        scales: Per-task-vector scaling coefficients.
        drop_rate: Mean drop probability in ``[0.0, 1.0]``.
        epsilon: Half-width of magnitude-rank probability spread (``>= 0.0``).
        seed: Deterministic RNG seed for Bernoulli sampling.

    Returns:
        Merged weight dictionary with base tensor dtypes preserved.
    """
    if len(task_vectors) != len(scales):
        raise ValueError(
            f"task_vectors length ({len(task_vectors)}) must match scales length ({len(scales)})."
        )
    if not (0.0 <= float(drop_rate) <= 1.0):
        raise ValueError(f"drop_rate must be in [0.0, 1.0], got {drop_rate}.")
    if float(epsilon) < 0.0:
        raise ValueError(f"epsilon must be >= 0.0, got {epsilon}.")

    if not task_vectors or float(drop_rate) == 1.0:
        return {k: _as_numpy(v).copy() for k, v in base.items()}

    rng = np.random.default_rng(seed)
    p = float(drop_rate)
    eps = float(epsilon)

    merged: WeightDict = {}
    for key, base_raw in base.items():
        base_w = _as_numpy(base_raw)
        out_dtype = base_w.dtype if np.issubdtype(base_w.dtype, np.floating) else np.float32
        deltas: List[np.ndarray] = []

        for tv, scale in zip(task_vectors, scales):
            if key not in tv:
                continue
            tv_arr = _as_numpy(tv[key])
            if tv_arr.shape != base_w.shape:
                raise ValueError(
                    f"Task vector shape mismatch for '{key}': {tv_arr.shape} vs base {base_w.shape}."
                )

            d = tv_arr.astype(np.float64) * float(scale)
            n_elems = d.size
            if n_elems == 0 or p == 0.0:
                deltas.append(d)
                continue

            # MAGRUDE: rank elements by descending |d| so largest magnitudes get lowest drop prob.
            flat_abs = np.abs(d).ravel()
            order = np.argsort(-flat_abs, kind="mergesort")
            ranks = np.empty(n_elems, dtype=np.float64)
            if n_elems > 1:
                ranks[order] = np.linspace(0.0, 1.0, n_elems, dtype=np.float64)
            else:
                ranks[0] = 0.5

            # Linearly interpolate drop probability across [p - eps, p + eps], clamped to valid range.
            eff_eps = min(eps, p, 1.0 - p)
            p_drop = np.clip(p - eff_eps + 2.0 * eff_eps * ranks, 0.0, 1.0 - 1e-6)
            p_keep = (1.0 - p_drop).reshape(d.shape)

            keep_mask = rng.random(d.shape) < p_keep
            rescaled = np.where(keep_mask, d / p_keep, 0.0)
            deltas.append(rescaled)

        if not deltas:
            merged[key] = base_w.copy()
            continue

        # Sign election + disjoint mean across aligned survivors.
        stacked = np.stack(deltas, axis=0)
        elected_sign = np.sign(np.sum(stacked, axis=0))
        aligned_mask = (np.sign(stacked) == elected_sign) & (stacked != 0.0)
        counts = np.maximum(np.sum(aligned_mask, axis=0), 1)
        resolved = np.sum(np.where(aligned_mask, stacked, 0.0), axis=0) / counts
        merged[key] = (base_w.astype(np.float64) + resolved).astype(out_dtype)

    return merged


def _router_routing_entropy(
    router_w: np.ndarray,
    n_probes: int = 256,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Estimate combined load-balance and directional routing entropy on RMSNorm-scaled probes.

    Combines:
    1. Expert load-balance entropy ``H(mean_softmax(X @ W^T))`` on ``X ~ N(0, I)``
       (catches single-expert logit dominance / dead experts).
    2. Spectral directional entropy ``H(sigma(W_unit))`` of unit-normalized router rows
       (catches rank collapse where multiple experts point in the same direction).

    Args:
        router_w: Router weight matrix of shape ``(n_experts, d_model)``.
        n_probes: Number of isotropic probe activations.
        seed: Fixed seed for deterministic entropy evaluation.

    Returns:
        ``(entropy, max_entropy, normalized_entropy)`` where ``normalized_entropy in [0, 1]``.
    """
    n_experts, d_model = router_w.shape
    if n_experts <= 1:
        return 0.0, 0.0, 1.0

    max_entropy = float(np.log(n_experts))
    rng = np.random.default_rng(seed)
    probes = rng.standard_normal((n_probes, d_model))

    logits = probes @ router_w.T  # (n_probes, n_experts)
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / (np.sum(exp_logits, axis=1, keepdims=True) + 1e-12)

    mean_usage = np.mean(probs, axis=0)
    mean_usage = np.clip(mean_usage, 1e-12, 1.0)
    mean_usage /= np.sum(mean_usage)
    usage_entropy = float(-np.sum(mean_usage * np.log(mean_usage)))

    # Spectral directional entropy of row-normalized expert prototypes.
    row_norms = np.linalg.norm(router_w, axis=1, keepdims=True)
    unit_rows = np.where(row_norms > 1e-12, router_w / np.maximum(row_norms, 1e-12), 0.0)
    s = np.linalg.svd(unit_rows, compute_uv=False)
    s_sum = float(np.sum(s))
    if s_sum > 1e-12:
        sp = s / s_sum
        sp = sp[sp > 1e-12]
        spectral_entropy = float(-np.sum(sp * np.log(sp)))
    else:
        spectral_entropy = 0.0

    # Conservative bottleneck entropy: router is healthy only when both load and directions are diverse.
    entropy = min(usage_entropy, spectral_entropy)
    norm_entropy = float(np.clip(entropy / max_entropy, 0.0, 1.0))
    return entropy, max_entropy, norm_entropy


def _rescale_rows(mat: np.ndarray, target_norms: np.ndarray) -> np.ndarray:
    """Rescale each row of ``mat`` to match ``target_norms`` safely."""
    curr_norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.where(curr_norms > 1e-12, mat * (target_norms / np.maximum(curr_norms, 1e-12)), mat)


def moe_router_blend(
    router_weights_list: Sequence[np.ndarray],
    domain_priors: Sequence[float],
    min_entropy_ratio: float = 0.85,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Blend MoE router/gate matrices while preserving row-wise norm stability and entropy.

    Combines donor router matrices ``(n_experts, d_model)`` according to normalized
    ``domain_priors``, restores prior-weighted row-wise L2 norms, and checks expert
    routing entropy on isotropic probes. If normalized entropy falls below
    ``min_entropy_ratio`` (indicating router collapse), applies progressive row-centering
    and polar orthogonalization while preserving target row norms.

    Args:
        router_weights_list: Sequence of 2D router matrices of identical shape ``(n_experts, d_model)``.
        domain_priors: Non-negative domain weights matching ``router_weights_list``.
        min_entropy_ratio: Minimum acceptable normalized routing entropy in ``(0, 1]``.

    Returns:
        ``(blended_router, telemetry)`` tuple containing the stabilized router matrix
        and a telemetry dictionary with norm-drift and entropy metrics.
    """
    if not router_weights_list:
        raise ValueError("router_weights_list must be non-empty.")
    if len(router_weights_list) != len(domain_priors):
        raise ValueError(
            f"router_weights_list length ({len(router_weights_list)}) must match "
            f"domain_priors length ({len(domain_priors)})."
        )

    priors_arr = np.asarray(domain_priors, dtype=np.float64)
    if np.any(priors_arr < 0.0) or not np.all(np.isfinite(priors_arr)):
        raise ValueError("domain_priors must be finite and non-negative.")
    prior_sum = float(np.sum(priors_arr))
    if prior_sum <= 0.0:
        raise ValueError("domain_priors must have a strictly positive sum.")
    priors = priors_arr / prior_sum

    mats = [_as_numpy(w) for w in router_weights_list]
    ref_shape = mats[0].shape
    out_dtype = mats[0].dtype if np.issubdtype(mats[0].dtype, np.floating) else np.float32
    if len(ref_shape) != 2:
        raise ValueError(f"Router weight matrices must be 2D, got shape {ref_shape}.")
    for idx, m in enumerate(mats):
        if m.shape != ref_shape:
            raise ValueError(
                f"Router weight shape mismatch at index {idx}: {m.shape} vs {ref_shape}."
            )

    mats_f64 = [m.astype(np.float64) for m in mats]

    # Target row-wise L2 norms: prior-weighted average of donor row norms.
    target_row_norms = np.zeros((ref_shape[0], 1), dtype=np.float64)
    blended = np.zeros(ref_shape, dtype=np.float64)
    for p, m in zip(priors, mats_f64):
        target_row_norms += p * np.linalg.norm(m, axis=1, keepdims=True)
        blended += p * m

    blended = _rescale_rows(blended, target_row_norms)
    entropy_before, max_entropy, norm_entropy_before = _router_routing_entropy(blended)

    collapse_mitigated = False
    entropy_after = entropy_before
    norm_entropy_after = norm_entropy_before

    if ref_shape[0] > 1 and norm_entropy_before < float(min_entropy_ratio):
        collapse_mitigated = True
        # Step 1: Mean-center rows to strip common collapse direction.
        candidate = blended - np.mean(blended, axis=0, keepdims=True)

        # If rows were nearly identical (rank-1 collapse), break symmetry deterministically.
        row_norms_after_center = np.linalg.norm(candidate, axis=1, keepdims=True)
        if np.any(row_norms_after_center < 1e-8):
            rng = np.random.default_rng(1337)
            jitter = rng.standard_normal(ref_shape) * 1e-3
            candidate = candidate + jitter

        # Step 2: Polar factor U @ Vt gives maximally balanced expert directions.
        u, _, vt = np.linalg.svd(candidate, full_matrices=False)
        polar = u @ vt

        # Progressively blend toward the polar-balanced directions until entropy threshold is met.
        best_mat = _rescale_rows(candidate, target_row_norms)
        best_ent, _, best_norm_ent = _router_routing_entropy(best_mat)

        if best_norm_ent < float(min_entropy_ratio):
            for alpha in (0.25, 0.5, 0.75, 1.0):
                trial = (1.0 - alpha) * candidate + alpha * polar
                trial = _rescale_rows(trial, target_row_norms)
                ent, _, n_ent = _router_routing_entropy(trial)
                if n_ent > best_norm_ent:
                    best_mat = trial
                    best_ent = ent
                    best_norm_ent = n_ent
                if best_norm_ent >= float(min_entropy_ratio):
                    break

        blended = best_mat
        entropy_after = best_ent
        norm_entropy_after = best_norm_ent

    final_row_norms = np.linalg.norm(blended, axis=1, keepdims=True)
    max_row_norm_rel_err = float(
        np.max(
            np.abs(final_row_norms - target_row_norms)
            / np.maximum(target_row_norms, 1e-12)
        )
    )

    telemetry: Dict[str, Any] = {
        "priors": [float(p) for p in priors],
        "entropy_before": entropy_before,
        "entropy_after": entropy_after,
        "max_entropy": max_entropy,
        "normalized_entropy_before": norm_entropy_before,
        "normalized_entropy_after": norm_entropy_after,
        "collapse_mitigated": collapse_mitigated,
        "max_row_norm_rel_error": max_row_norm_rel_err,
        "target_row_norms": [float(x) for x in target_row_norms.ravel()],
        "final_row_norms": [float(x) for x in final_row_norms.ravel()],
    }
    return blended.astype(out_dtype), telemetry


def layer_splice(
    donors: Mapping[str, Mapping[str, np.ndarray]],
    layer_map: Mapping[str, str],
) -> Tuple[WeightDict, Dict[str, Any]]:
    """Assemble a custom layer-by-layer hybrid from multiple donor models.

    Supports both exact tensor keys (e.g. ``"layers.0.attn.q"``) and layer prefix
    keys (e.g. ``"layers.0"``, matching all tensors starting with ``"layers.0."``).
    Validates donor existence, tensor shape consistency across donors, and finite values.

    Args:
        donors: Mapping of ``donor_name -> weight_dict``.
        layer_map: Mapping of ``layer_or_tensor_key -> donor_name``.

    Returns:
        ``(spliced_weights, telemetry)`` tuple containing the assembled hybrid weights
        and splicing telemetry.
    """
    if not donors:
        raise ValueError("donors mapping must be non-empty.")
    if not layer_map:
        raise ValueError("layer_map must be non-empty.")

    # Build canonical reference shapes across donors to catch incompatible donor tensors.
    canonical_shapes: Dict[str, Tuple[int, ...]] = {}
    for donor_name, weights in donors.items():
        for k, v in weights.items():
            shape = _as_numpy(v).shape
            if k not in canonical_shapes:
                canonical_shapes[k] = shape

    spliced: WeightDict = {}
    layer_sources: Dict[str, str] = {}
    donor_counts: Dict[str, int] = {}
    donor_params: Dict[str, int] = {}

    for target_spec, donor_name in layer_map.items():
        if donor_name not in donors:
            raise KeyError(f"Unknown donor '{donor_name}' requested for '{target_spec}'.")
        donor_weights = donors[donor_name]

        if target_spec in donor_weights:
            matched_keys = [target_spec]
        else:
            prefix = f"{target_spec}."
            matched_keys = sorted(k for k in donor_weights if k.startswith(prefix))

        if not matched_keys:
            raise KeyError(
                f"Layer/key '{target_spec}' not found in donor '{donor_name}'."
            )

        for key in matched_keys:
            tensor = _as_numpy(donor_weights[key])
            if not np.all(np.isfinite(tensor)):
                raise ValueError(
                    f"Non-finite values detected in donor '{donor_name}' tensor '{key}'."
                )

            expected_shape = canonical_shapes.get(key)
            if expected_shape is not None and tensor.shape != expected_shape:
                raise ValueError(
                    f"Shape mismatch for '{key}' from donor '{donor_name}': "
                    f"got {tensor.shape}, expected {expected_shape}."
                )

            # Also ensure shape consistency if the same key exists in other donors.
            for other_name, other_weights in donors.items():
                if other_name == donor_name or key not in other_weights:
                    continue
                other_shape = _as_numpy(other_weights[key]).shape
                if other_shape != tensor.shape:
                    raise ValueError(
                        f"Incompatible donor shapes for '{key}': "
                        f"'{donor_name}' has {tensor.shape} vs '{other_name}' {other_shape}."
                    )

            spliced[key] = tensor.copy()
            layer_sources[key] = donor_name
            donor_counts[donor_name] = donor_counts.get(donor_name, 0) + 1
            donor_params[donor_name] = donor_params.get(donor_name, 0) + int(tensor.size)

    total_params = sum(donor_params.values())
    donor_param_fractions = {
        d: (cnt / total_params if total_params > 0 else 0.0)
        for d, cnt in donor_params.items()
    }

    ordered_keys = sorted(layer_sources.keys())
    boundary_transitions = sum(
        1
        for i in range(1, len(ordered_keys))
        if layer_sources[ordered_keys[i]] != layer_sources[ordered_keys[i - 1]]
    )

    telemetry: Dict[str, Any] = {
        "num_tensors": len(spliced),
        "total_params": total_params,
        "donor_counts": donor_counts,
        "donor_param_fractions": donor_param_fractions,
        "layer_sources": layer_sources,
        "boundary_transitions": boundary_transitions,
    }
    return spliced, telemetry


def _effective_rank(mat: np.ndarray) -> float:
    """Compute Roy & Vetterli (2007) spectral effective rank of a 2D matrix."""
    arr = _as_numpy(mat).astype(np.float64, copy=False)
    if arr.ndim != 2 or arr.size == 0:
        return 0.0
    s = np.linalg.svd(arr, compute_uv=False)
    s_sum = float(np.sum(s))
    if s_sum <= 1e-12:
        return 0.0
    p = s / s_sum
    p = p[p > 1e-12]
    entropy = float(-np.sum(p * np.log(p)))
    return float(np.exp(entropy))


def compute_merge_telemetry(
    base: Union[np.ndarray, Mapping[str, np.ndarray]],
    merged: Union[np.ndarray, Mapping[str, np.ndarray]],
) -> Dict[str, Any]:
    """Compute weight-space merge diagnostics: relative L2 shift, cosine similarity, effective rank.

    Args:
        base: Base weight tensor or weight dictionary.
        merged: Merged weight tensor or weight dictionary.

    Returns:
        Dictionary containing global ``relative_l2_shift``, ``cosine_similarity``,
        ``effective_rank`` summary (``base_mean``, ``merged_mean``, ``delta_mean``, ``per_layer``),
        and ``per_tensor`` diagnostics.
    """
    if isinstance(base, Mapping) and isinstance(merged, Mapping):
        base_dict: Mapping[str, np.ndarray] = base
        merged_dict: Mapping[str, np.ndarray] = merged
    elif not isinstance(base, Mapping) and not isinstance(merged, Mapping):
        base_dict = {"tensor": _as_numpy(base)}
        merged_dict = {"tensor": _as_numpy(merged)}
    else:
        raise TypeError("base and merged must both be arrays or both be weight mappings.")

    per_tensor: Dict[str, Dict[str, float]] = {}
    rank_per_layer: Dict[str, Dict[str, float]] = {}

    diff_sq_sum = 0.0
    base_sq_sum = 0.0
    merged_sq_sum = 0.0
    dot_sum = 0.0
    total_params = 0

    for key in sorted(base_dict.keys()):
        if key not in merged_dict:
            continue
        b = _as_numpy(base_dict[key]).astype(np.float64)
        m = _as_numpy(merged_dict[key]).astype(np.float64)
        if b.shape != m.shape:
            raise ValueError(
                f"Telemetry shape mismatch for '{key}': base {b.shape} vs merged {m.shape}."
            )

        diff = m - b
        b_norm = float(np.linalg.norm(b))
        m_norm = float(np.linalg.norm(m))
        d_norm = float(np.linalg.norm(diff))
        dot = float(np.dot(b.ravel(), m.ravel()))

        rel_l2 = d_norm / (b_norm + 1e-12)
        if b_norm < 1e-12 and m_norm < 1e-12:
            cos_sim = 1.0
        elif b_norm < 1e-12 or m_norm < 1e-12:
            cos_sim = 0.0
        else:
            cos_sim = float(np.clip(dot / (b_norm * m_norm), -1.0, 1.0))

        per_tensor[key] = {
            "relative_l2_shift": rel_l2,
            "cosine_similarity": cos_sim,
        }

        diff_sq_sum += d_norm * d_norm
        base_sq_sum += b_norm * b_norm
        merged_sq_sum += m_norm * m_norm
        dot_sum += dot
        total_params += int(b.size)

        if b.ndim == 2:
            er_b = _effective_rank(b)
            er_m = _effective_rank(m)
            rank_per_layer[key] = {
                "base_effective_rank": er_b,
                "merged_effective_rank": er_m,
                "delta": er_m - er_b,
            }

    global_base_norm = float(np.sqrt(base_sq_sum))
    global_merged_norm = float(np.sqrt(merged_sq_sum))
    global_diff_norm = float(np.sqrt(diff_sq_sum))

    global_rel_l2 = global_diff_norm / (global_base_norm + 1e-12)
    if global_base_norm < 1e-12 and global_merged_norm < 1e-12:
        global_cos = 1.0
    elif global_base_norm < 1e-12 or global_merged_norm < 1e-12:
        global_cos = 0.0
    else:
        global_cos = float(np.clip(dot_sum / (global_base_norm * global_merged_norm), -1.0, 1.0))

    if rank_per_layer:
        base_er_mean = float(
            np.mean([v["base_effective_rank"] for v in rank_per_layer.values()])
        )
        merged_er_mean = float(
            np.mean([v["merged_effective_rank"] for v in rank_per_layer.values()])
        )
    else:
        base_er_mean = 0.0
        merged_er_mean = 0.0

    return {
        "relative_l2_shift": global_rel_l2,
        "cosine_similarity": global_cos,
        "effective_rank": {
            "base_mean": base_er_mean,
            "merged_mean": merged_er_mean,
            "delta_mean": merged_er_mean - base_er_mean,
            "per_layer": rank_per_layer,
        },
        "per_tensor": per_tensor,
        "shared_tensors": len(per_tensor),
        "total_params": total_params,
    }
