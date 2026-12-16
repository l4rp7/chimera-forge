"""Production 5-10 Minute JEPA-Assisted LoRA Champion Polisher.

Runs ONLY on the #1 Tournament Winner with strict wall-clock time-budget
enforcement and a sealed-exam promotion gate that rolls back cleanly if
the polished model does not strictly improve sealed exam performance.

Objective:
    L_total = L_distill(y_pred, y_teacher) + jepa_weight * L_JEPA(z_pred, stopgrad(z_ema))

where:
    y_pred  = x_ctx @ (W_base + (alpha / rank) * A @ B)
    z_pred  = y_pred @ P
    z_ema   = stopgrad(x_target @ W_ema)
    L_JEPA  = cosine_weight * (1 - cosine_sim(z_pred, z_ema))
              + (1 - cosine_weight) * MSE(z_pred, z_ema)

Backend:
    Pure NumPy by default (zero extra dependencies) with an optional lazy
    JAX/Optax JIT-compiled path (`config.use_jax=True`) for TPU v5e-8.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from model_factory.config import KaggleAPIRouter
from model_factory.judge.exams import CandidateScore, ExamItem, TournamentJudge
from model_factory.plugins.merge_ops import ModelState


# ---------------------------------------------------------------------------
# Configuration & Optimizer / EMA State
# ---------------------------------------------------------------------------


@dataclass
class JEPALoRAConfig:
    """Hyperparameters and runtime guardrails for JEPA-Assisted LoRA Polish."""

    rank: int = 8
    alpha: float = 16.0
    lr: float = 3e-3
    warmup_steps: int = 10
    max_steps: int = 200
    ema_decay: float = 0.99
    jepa_weight: float = 0.25
    cosine_weight: float = 0.5
    time_budget_s: float = 480.0
    weight_decay: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    grad_clip_norm: float = 1.0
    batch_size: int = 16
    weak_spot_ratio: float = 0.5
    min_lr_ratio: float = 0.1
    min_score_improvement: float = 0.0
    use_jax: bool = False

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if self.alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {self.ema_decay}")
        if self.jepa_weight < 0.0:
            raise ValueError(f"jepa_weight must be >= 0, got {self.jepa_weight}")
        if not (0.0 <= self.cosine_weight <= 1.0):
            raise ValueError(f"cosine_weight must be in [0, 1], got {self.cosine_weight}")
        if self.time_budget_s <= 0.0:
            raise ValueError(f"time_budget_s must be > 0, got {self.time_budget_s}")
        if not (0.0 <= self.weak_spot_ratio <= 1.0):
            raise ValueError(f"weak_spot_ratio must be in [0, 1], got {self.weak_spot_ratio}")

    def lr_at_step(self, step: int) -> float:
        """Linear warmup followed by cosine decay to `min_lr_ratio * lr`."""
        step_num = step + 1
        if self.warmup_steps > 0 and step_num <= self.warmup_steps:
            return self.lr * (step_num / float(self.warmup_steps))
        if self.max_steps <= self.warmup_steps:
            return self.lr
        progress = min(
            1.0,
            max(0.0, (step_num - self.warmup_steps) / float(self.max_steps - self.warmup_steps)),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.lr * (self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine)


@dataclass
class EMAEncoderState:
    """Exponential Moving Average (EMA) target encoder for stop-gradient JEPA latents."""

    w_ema: np.ndarray
    decay: float = 0.99
    step: int = 0

    @classmethod
    def from_weights(cls, w_init: np.ndarray, decay: float = 0.99) -> "EMAEncoderState":
        return cls(w_ema=np.array(w_init, dtype=np.float64, copy=True), decay=decay, step=0)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Compute stop-gradient target latent representation `z_ema = x @ w_ema`."""
        return np.asarray(x, dtype=np.float64) @ self.w_ema

    def update(self, w_online: np.ndarray, decay: Optional[float] = None) -> "EMAEncoderState":
        """Return a new EMA state updated toward `w_online`."""
        d = self.decay if decay is None else decay
        w_new = d * self.w_ema + (1.0 - d) * np.asarray(w_online, dtype=np.float64)
        return EMAEncoderState(w_ema=w_new, decay=d, step=self.step + 1)


@dataclass
class AdamWState:
    """First and second moments for AdamW updates on (lora_a, lora_b, predictor_p)."""

    m_a: np.ndarray
    v_a: np.ndarray
    m_b: np.ndarray
    v_b: np.ndarray
    m_p: np.ndarray
    v_p: np.ndarray
    step: int = 0

    @classmethod
    def zeros_like(
        cls,
        lora_a: np.ndarray,
        lora_b: np.ndarray,
        predictor_p: np.ndarray,
    ) -> "AdamWState":
        return cls(
            m_a=np.zeros_like(lora_a, dtype=np.float64),
            v_a=np.zeros_like(lora_a, dtype=np.float64),
            m_b=np.zeros_like(lora_b, dtype=np.float64),
            v_b=np.zeros_like(lora_b, dtype=np.float64),
            m_p=np.zeros_like(predictor_p, dtype=np.float64),
            v_p=np.zeros_like(predictor_p, dtype=np.float64),
            step=0,
        )


@dataclass
class StepMetrics:
    """Per-step telemetry returned by `jepa_distill_step`."""

    total_loss: float
    distill_loss: float
    jepa_loss: float
    jepa_cosine_loss: float
    jepa_mse_loss: float
    lr: float
    grad_norm: float
    backend: str = "numpy"
    timed_out: bool = False


@dataclass
class StepOutput:
    """Updated parameters, EMA encoder, optimizer state, and loss metrics for one step."""

    lora_a: np.ndarray
    lora_b: np.ndarray
    predictor_p: np.ndarray
    ema_state: EMAEncoderState
    opt_state: AdamWState
    metrics: StepMetrics


# ---------------------------------------------------------------------------
# Lazy Optional JAX / Optax Backend (TPU v5e-8)
# ---------------------------------------------------------------------------

_JAX_CACHE: Optional[Tuple[Any, Any, Any]] = None
_JAX_CHECKED: bool = False
_JAX_STEP_FN: Optional[Callable[..., Any]] = None


def _try_import_jax() -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """Lazily import jax, jax.numpy, and optional optax only when requested."""
    global _JAX_CACHE, _JAX_CHECKED
    if not _JAX_CHECKED:
        _JAX_CHECKED = True
        try:
            import jax  # type: ignore
            import jax.numpy as jnp  # type: ignore

            try:
                import optax  # type: ignore
            except Exception:
                optax = None
            _JAX_CACHE = (jax, jnp, optax)
        except Exception:
            _JAX_CACHE = (None, None, None)
    return _JAX_CACHE if _JAX_CACHE is not None else (None, None, None)


def _get_jax_step_fn(jax: Any, jnp: Any) -> Callable[..., Any]:
    """Build and cache the @jax.jit-compiled JEPA-LoRA AdamW step function."""
    global _JAX_STEP_FN
    if _JAX_STEP_FN is not None:
        return _JAX_STEP_FN

    @jax.jit
    def _step_jit(
        w_base: Any,
        lora_a: Any,
        lora_b: Any,
        predictor_p: Any,
        x_ctx: Any,
        y_teacher: Any,
        z_ema: Any,
        w_ema: Any,
        m_a: Any,
        v_a: Any,
        m_b: Any,
        v_b: Any,
        m_p: Any,
        v_p: Any,
        step_t: Any,
        scale: float,
        lr_t: float,
        jepa_weight: float,
        cosine_weight: float,
        ema_decay: float,
        weight_decay: float,
        beta1: float,
        beta2: float,
        eps: float,
        grad_clip_norm: float,
    ) -> Tuple[Any, ...]:
        z_target = jax.lax.stop_gradient(z_ema)

        def loss_fn(params: Tuple[Any, Any, Any]) -> Tuple[Any, Tuple[Any, Any, Any, Any]]:
            a, b, p = params
            w_eff = w_base + scale * (a @ b)
            y_pred = x_ctx @ w_eff
            l_distill = jnp.mean((y_pred - y_teacher) ** 2)

            z_pred = y_pred @ p
            u_norm = jnp.sqrt(jnp.sum(z_pred ** 2, axis=-1, keepdims=True) + eps)
            v_norm = jnp.sqrt(jnp.sum(z_target ** 2, axis=-1, keepdims=True) + eps)
            cos_sim = jnp.sum((z_pred / u_norm) * (z_target / v_norm), axis=-1)
            l_cos = jnp.mean(1.0 - cos_sim)
            l_mse = jnp.mean((z_pred - z_target) ** 2)
            l_jepa = cosine_weight * l_cos + (1.0 - cosine_weight) * l_mse

            l_total = l_distill + jepa_weight * l_jepa
            return l_total, (l_distill, l_jepa, l_cos, l_mse)

        (l_total, aux), (g_a, g_b, g_p) = jax.value_and_grad(loss_fn, has_aux=True)(
            (lora_a, lora_b, predictor_p)
        )
        l_distill, l_jepa, l_cos, l_mse = aux

        gnorm = jnp.sqrt(jnp.sum(g_a ** 2) + jnp.sum(g_b ** 2) + jnp.sum(g_p ** 2) + 1e-24)
        clip = jnp.minimum(1.0, grad_clip_norm / jnp.maximum(gnorm, 1e-12))
        g_a, g_b, g_p = g_a * clip, g_b * clip, g_p * clip

        def adamw(param: Any, g: Any, m: Any, v: Any) -> Tuple[Any, Any, Any]:
            m_new = beta1 * m + (1.0 - beta1) * g
            v_new = beta2 * v + (1.0 - beta2) * (g ** 2)
            m_hat = m_new / (1.0 - beta1 ** step_t)
            v_hat = v_new / (1.0 - beta2 ** step_t)
            p_new = param * (1.0 - lr_t * weight_decay) - lr_t * m_hat / (jnp.sqrt(v_hat) + eps)
            return p_new, m_new, v_new

        a_new, m_a_new, v_a_new = adamw(lora_a, g_a, m_a, v_a)
        b_new, m_b_new, v_b_new = adamw(lora_b, g_b, m_b, v_b)
        p_new, m_p_new, v_p_new = adamw(predictor_p, g_p, m_p, v_p)

        w_eff_new = w_base + scale * (a_new @ b_new)
        w_ema_new = ema_decay * w_ema + (1.0 - ema_decay) * w_eff_new

        return (
            a_new,
            b_new,
            p_new,
            w_ema_new,
            m_a_new,
            v_a_new,
            m_b_new,
            v_b_new,
            m_p_new,
            v_p_new,
            l_total,
            l_distill,
            l_jepa,
            l_cos,
            l_mse,
            gnorm,
        )

    _JAX_STEP_FN = _step_jit
    return _JAX_STEP_FN


# ---------------------------------------------------------------------------
# Pure NumPy Analytical Gradients & AdamW + EMA Step
# ---------------------------------------------------------------------------


def compute_jepa_losses_and_grads(
    w_base: np.ndarray,
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    predictor_p: np.ndarray,
    x_ctx: np.ndarray,
    y_teacher: np.ndarray,
    z_ema: np.ndarray,
    config: JEPALoRAConfig,
) -> Tuple[float, float, float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact analytical losses and gradients for LoRA (A, B) and JEPA predictor P."""
    x = np.asarray(x_ctx, dtype=np.float64)
    y_t = np.asarray(y_teacher, dtype=np.float64)
    z_t = np.asarray(z_ema, dtype=np.float64)  # stopgrad target
    w0 = np.asarray(w_base, dtype=np.float64)
    a = np.asarray(lora_a, dtype=np.float64)
    b = np.asarray(lora_b, dtype=np.float64)
    p = np.asarray(predictor_p, dtype=np.float64)

    n = float(x.shape[0])
    d_out = float(y_t.shape[1])
    rank_eff = float(a.shape[1])
    scale = config.alpha / rank_eff

    # Forward pass
    w_eff = w0 + scale * (a @ b)
    y_pred = x @ w_eff

    # 1) Answer / activation distillation loss: MSE(y_pred, y_teacher)
    err_distill = y_pred - y_t
    l_distill = float(np.mean(err_distill ** 2))
    grad_y_distill = (2.0 / (n * d_out)) * err_distill

    # 2) JEPA latent prediction loss: cosine_weight * (1 - cos_sim) + (1 - cosine_weight) * MSE
    z_pred = y_pred @ p
    u_norm = np.sqrt(np.sum(z_pred ** 2, axis=-1, keepdims=True) + config.eps)
    v_norm = np.sqrt(np.sum(z_t ** 2, axis=-1, keepdims=True) + config.eps)
    u_hat = z_pred / u_norm
    v_hat = z_t / v_norm
    cos_sim = np.sum(u_hat * v_hat, axis=-1)  # shape (N,)

    l_cos = float(np.mean(1.0 - cos_sim))
    err_jepa = z_pred - z_t
    l_mse = float(np.mean(err_jepa ** 2))
    l_jepa = config.cosine_weight * l_cos + (1.0 - config.cosine_weight) * l_mse
    l_total = l_distill + config.jepa_weight * l_jepa

    # Analytical gradients w.r.t. z_pred
    grad_z_cos = -(1.0 / n) * (v_hat - cos_sim[:, None] * u_hat) / u_norm
    grad_z_mse = (2.0 / (n * z_pred.shape[1])) * err_jepa
    grad_z = config.jepa_weight * (
        config.cosine_weight * grad_z_cos + (1.0 - config.cosine_weight) * grad_z_mse
    )

    # Backprop to y_pred, w_eff, A, B, P
    grad_y_total = grad_y_distill + grad_z @ p.T
    grad_w = x.T @ grad_y_total
    grad_a = scale * (grad_w @ b.T)
    grad_b = scale * (a.T @ grad_w)
    grad_p = y_pred.T @ grad_z

    return l_total, l_distill, l_jepa, l_cos, l_mse, grad_a, grad_b, grad_p


def _adamw_update_np(
    param: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    step_t: int,
    lr_t: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    m_new = beta1 * m + (1.0 - beta1) * grad
    v_new = beta2 * v + (1.0 - beta2) * (grad ** 2)
    m_hat = m_new / (1.0 - beta1 ** step_t)
    v_hat = v_new / (1.0 - beta2 ** step_t)
    param_new = param * (1.0 - lr_t * weight_decay) - lr_t * m_hat / (np.sqrt(v_hat) + eps)
    return param_new, m_new, v_new


def jepa_distill_step(
    w_base: np.ndarray,
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    predictor_p: np.ndarray,
    x_ctx: np.ndarray,
    y_teacher: np.ndarray,
    ema_state: EMAEncoderState,
    opt_state: AdamWState,
    config: JEPALoRAConfig,
    x_target: Optional[np.ndarray] = None,
    z_ema_target: Optional[np.ndarray] = None,
    start_time: Optional[float] = None,
    clock: Callable[[], float] = time.monotonic,
) -> StepOutput:
    """Execute one JEPA-assisted LoRA distillation step with AdamW + EMA + budget check."""
    if start_time is not None and (clock() - start_time) >= config.time_budget_s:
        return StepOutput(
            lora_a=lora_a,
            lora_b=lora_b,
            predictor_p=predictor_p,
            ema_state=ema_state,
            opt_state=opt_state,
            metrics=StepMetrics(
                total_loss=0.0,
                distill_loss=0.0,
                jepa_loss=0.0,
                jepa_cosine_loss=0.0,
                jepa_mse_loss=0.0,
                lr=0.0,
                grad_norm=0.0,
                backend="numpy",
                timed_out=True,
            ),
        )

    step_idx = opt_state.step
    step_t = step_idx + 1
    lr_t = config.lr_at_step(step_idx)
    rank_eff = float(lora_a.shape[1])
    scale = config.alpha / rank_eff

    x_tgt = x_ctx if x_target is None else x_target
    z_ema = ema_state.encode(x_tgt) if z_ema_target is None else np.asarray(z_ema_target, dtype=np.float64)

    # Optional lazy JAX/Optax JIT path for TPU v5e-8
    if config.use_jax:
        jax, jnp, _optax = _try_import_jax()
        if jax is not None and jnp is not None:
            step_fn = _get_jax_step_fn(jax, jnp)
            (
                a_new,
                b_new,
                p_new,
                w_ema_new,
                m_a_new,
                v_a_new,
                m_b_new,
                v_b_new,
                m_p_new,
                v_p_new,
                l_total,
                l_distill,
                l_jepa,
                l_cos,
                l_mse,
                gnorm,
            ) = step_fn(
                jnp.asarray(w_base, dtype=jnp.float32),
                jnp.asarray(lora_a, dtype=jnp.float32),
                jnp.asarray(lora_b, dtype=jnp.float32),
                jnp.asarray(predictor_p, dtype=jnp.float32),
                jnp.asarray(x_ctx, dtype=jnp.float32),
                jnp.asarray(y_teacher, dtype=jnp.float32),
                jnp.asarray(z_ema, dtype=jnp.float32),
                jnp.asarray(ema_state.w_ema, dtype=jnp.float32),
                jnp.asarray(opt_state.m_a, dtype=jnp.float32),
                jnp.asarray(opt_state.v_a, dtype=jnp.float32),
                jnp.asarray(opt_state.m_b, dtype=jnp.float32),
                jnp.asarray(opt_state.v_b, dtype=jnp.float32),
                jnp.asarray(opt_state.m_p, dtype=jnp.float32),
                jnp.asarray(opt_state.v_p, dtype=jnp.float32),
                step_t,
                scale,
                lr_t,
                config.jepa_weight,
                config.cosine_weight,
                config.ema_decay,
                config.weight_decay,
                config.beta1,
                config.beta2,
                config.eps,
                config.grad_clip_norm,
            )
            return StepOutput(
                lora_a=np.asarray(a_new, dtype=np.float64),
                lora_b=np.asarray(b_new, dtype=np.float64),
                predictor_p=np.asarray(p_new, dtype=np.float64),
                ema_state=EMAEncoderState(
                    w_ema=np.asarray(w_ema_new, dtype=np.float64),
                    decay=config.ema_decay,
                    step=ema_state.step + 1,
                ),
                opt_state=AdamWState(
                    m_a=np.asarray(m_a_new, dtype=np.float64),
                    v_a=np.asarray(v_a_new, dtype=np.float64),
                    m_b=np.asarray(m_b_new, dtype=np.float64),
                    v_b=np.asarray(v_b_new, dtype=np.float64),
                    m_p=np.asarray(m_p_new, dtype=np.float64),
                    v_p=np.asarray(v_p_new, dtype=np.float64),
                    step=step_t,
                ),
                metrics=StepMetrics(
                    total_loss=float(l_total),
                    distill_loss=float(l_distill),
                    jepa_loss=float(l_jepa),
                    jepa_cosine_loss=float(l_cos),
                    jepa_mse_loss=float(l_mse),
                    lr=lr_t,
                    grad_norm=float(gnorm),
                    backend="jax",
                    timed_out=False,
                ),
            )

    # Pure NumPy path
    l_total, l_distill, l_jepa, l_cos, l_mse, g_a, g_b, g_p = compute_jepa_losses_and_grads(
        w_base=w_base,
        lora_a=lora_a,
        lora_b=lora_b,
        predictor_p=predictor_p,
        x_ctx=x_ctx,
        y_teacher=y_teacher,
        z_ema=z_ema,
        config=config,
    )

    # Global L2 gradient clipping
    gnorm = float(math.sqrt(float(np.sum(g_a ** 2) + np.sum(g_b ** 2) + np.sum(g_p ** 2))))
    if gnorm > config.grad_clip_norm and gnorm > 0.0:
        clip_scale = config.grad_clip_norm / gnorm
        g_a = g_a * clip_scale
        g_b = g_b * clip_scale
        g_p = g_p * clip_scale

    # AdamW updates
    a_new, m_a_new, v_a_new = _adamw_update_np(
        lora_a, g_a, opt_state.m_a, opt_state.v_a,
        step_t, lr_t, config.weight_decay, config.beta1, config.beta2, config.eps,
    )
    b_new, m_b_new, v_b_new = _adamw_update_np(
        lora_b, g_b, opt_state.m_b, opt_state.v_b,
        step_t, lr_t, config.weight_decay, config.beta1, config.beta2, config.eps,
    )
    p_new, m_p_new, v_p_new = _adamw_update_np(
        predictor_p, g_p, opt_state.m_p, opt_state.v_p,
        step_t, lr_t, config.weight_decay, config.beta1, config.beta2, config.eps,
    )

    # EMA update of target encoder toward new online effective weight
    w_eff_new = np.asarray(w_base, dtype=np.float64) + scale * (a_new @ b_new)
    ema_new = ema_state.update(w_eff_new, decay=config.ema_decay)

    return StepOutput(
        lora_a=a_new,
        lora_b=b_new,
        predictor_p=p_new,
        ema_state=ema_new,
        opt_state=AdamWState(
            m_a=m_a_new,
            v_a=v_a_new,
            m_b=m_b_new,
            v_b=v_b_new,
            m_p=m_p_new,
            v_p=v_p_new,
            step=step_t,
        ),
        metrics=StepMetrics(
            total_loss=l_total,
            distill_loss=l_distill,
            jepa_loss=l_jepa,
            jepa_cosine_loss=l_cos,
            jepa_mse_loss=l_mse,
            lr=lr_t,
            grad_norm=gnorm,
            backend="numpy",
            timed_out=False,
        ),
    )


# ---------------------------------------------------------------------------
# Weak-Spot + Anchor Balanced Distillation Dataset
# ---------------------------------------------------------------------------


@dataclass
class VerifiedTeacherFix:
    """A teacher-generated fix verified by the exam item's ground-truth verifier."""

    item_id: str
    domain: str
    prompt: str
    solution: str


@dataclass
class DistillBatch:
    """Balanced mini-batch mixing weak-spot targets and general anchor samples."""

    x_ctx: np.ndarray
    y_teacher: np.ndarray
    x_target: np.ndarray
    is_weak_spot: np.ndarray  # bool mask, shape (batch_size,)


class WeakSpotDistillDataset:
    """Ingests verified API Brain fixes and mixes them with anchor samples.

    Maintaining a balanced weak-spot / anchor ratio per mini-batch prevents
    catastrophic forgetting on general capabilities while repairing missed items.
    """

    def __init__(self) -> None:
        self._weak_x: List[np.ndarray] = []
        self._weak_y: List[np.ndarray] = []
        self._weak_xt: List[np.ndarray] = []
        self._anchor_x: List[np.ndarray] = []
        self._anchor_y: List[np.ndarray] = []
        self._anchor_xt: List[np.ndarray] = []
        self.verified_fixes: List[VerifiedTeacherFix] = []

    @property
    def num_weak_spots(self) -> int:
        return sum(arr.shape[0] for arr in self._weak_x)

    @property
    def num_anchors(self) -> int:
        return sum(arr.shape[0] for arr in self._anchor_x)

    def add_weak_spot_samples(
        self,
        x_ctx: np.ndarray,
        y_teacher: np.ndarray,
        x_target: Optional[np.ndarray] = None,
    ) -> None:
        x = np.atleast_2d(np.asarray(x_ctx, dtype=np.float64))
        y = np.atleast_2d(np.asarray(y_teacher, dtype=np.float64))
        xt = x if x_target is None else np.atleast_2d(np.asarray(x_target, dtype=np.float64))
        if x.shape[0] != y.shape[0] or x.shape[0] != xt.shape[0]:
            raise ValueError("x_ctx, y_teacher, and x_target must have matching batch sizes.")
        self._weak_x.append(x)
        self._weak_y.append(y)
        self._weak_xt.append(xt)

    def add_anchor_samples(
        self,
        x_ctx: np.ndarray,
        y_teacher: np.ndarray,
        x_target: Optional[np.ndarray] = None,
    ) -> None:
        x = np.atleast_2d(np.asarray(x_ctx, dtype=np.float64))
        y = np.atleast_2d(np.asarray(y_teacher, dtype=np.float64))
        xt = x if x_target is None else np.atleast_2d(np.asarray(x_target, dtype=np.float64))
        if x.shape[0] != y.shape[0] or x.shape[0] != xt.shape[0]:
            raise ValueError("x_ctx, y_teacher, and x_target must have matching batch sizes.")
        self._anchor_x.append(x)
        self._anchor_y.append(y)
        self._anchor_xt.append(xt)

    def ingest_from_api_brain(
        self,
        missed_ids: Sequence[str],
        exam_suite: Sequence[ExamItem],
        api_router: Optional[KaggleAPIRouter],
        feature_encoder: Optional[
            Callable[[ExamItem, str], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]
        ] = None,
        max_fixes: int = 8,
        estimated_cost_usd: float = 0.35,
    ) -> List[VerifiedTeacherFix]:
        """Query API Brain for missed exam items, verify solutions, and ingest tensors."""
        if api_router is None or not missed_ids:
            return []

        id_map = {item.item_id: item for item in exam_suite}
        newly_verified: List[VerifiedTeacherFix] = []

        for item_id in list(missed_ids)[:max_fixes]:
            item = id_map.get(item_id)
            if item is None:
                continue
            teacher_ans = api_router.prompt(
                f"Solve step-by-step and give the exact final answer:\n{item.prompt}",
                tier="heavy",
                estimated_cost_usd=estimated_cost_usd,
            )
            if not teacher_ans or not item.verifier_fn(teacher_ans):
                continue

            fix = VerifiedTeacherFix(
                item_id=item.item_id,
                domain=item.domain,
                prompt=item.prompt,
                solution=teacher_ans,
            )
            self.verified_fixes.append(fix)
            newly_verified.append(fix)

            if feature_encoder is not None:
                x_c, y_t, x_tgt = feature_encoder(item, teacher_ans)
                self.add_weak_spot_samples(x_c, y_t, x_tgt)

        return newly_verified

    def _concat_pool(
        self,
        xs: List[np.ndarray],
        ys: List[np.ndarray],
        xts: List[np.ndarray],
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not xs:
            return None
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(xts, axis=0)

    def sample_batch(
        self,
        batch_size: int,
        weak_spot_ratio: float = 0.5,
        rng: Optional[np.random.Generator] = None,
    ) -> DistillBatch:
        """Build a balanced mini-batch mixing weak-spot fixes and anchor samples."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not (0.0 <= weak_spot_ratio <= 1.0):
            raise ValueError(f"weak_spot_ratio must be in [0, 1], got {weak_spot_ratio}")

        gen = rng if rng is not None else np.random.default_rng()
        weak_pool = self._concat_pool(self._weak_x, self._weak_y, self._weak_xt)
        anchor_pool = self._concat_pool(self._anchor_x, self._anchor_y, self._anchor_xt)

        if weak_pool is None and anchor_pool is None:
            raise ValueError("WeakSpotDistillDataset has neither weak-spot nor anchor samples.")

        if weak_pool is not None and anchor_pool is not None:
            n_weak = int(round(batch_size * weak_spot_ratio))
            if weak_spot_ratio > 0.0 and batch_size >= 2:
                n_weak = max(1, min(batch_size - 1, n_weak))
            n_anchor = batch_size - n_weak
        elif weak_pool is not None:
            n_weak = batch_size
            n_anchor = 0
        else:
            n_weak = 0
            n_anchor = batch_size

        parts_x: List[np.ndarray] = []
        parts_y: List[np.ndarray] = []
        parts_xt: List[np.ndarray] = []
        parts_mask: List[np.ndarray] = []

        if n_weak > 0 and weak_pool is not None:
            wx, wy, wxt = weak_pool
            replace = n_weak > wx.shape[0]
            idx = gen.choice(wx.shape[0], size=n_weak, replace=replace)
            parts_x.append(wx[idx])
            parts_y.append(wy[idx])
            parts_xt.append(wxt[idx])
            parts_mask.append(np.ones(n_weak, dtype=bool))

        if n_anchor > 0 and anchor_pool is not None:
            ax, ay, axt = anchor_pool
            replace = n_anchor > ax.shape[0]
            idx = gen.choice(ax.shape[0], size=n_anchor, replace=replace)
            parts_x.append(ax[idx])
            parts_y.append(ay[idx])
            parts_xt.append(axt[idx])
            parts_mask.append(np.zeros(n_anchor, dtype=bool))

        x_b = np.concatenate(parts_x, axis=0)
        y_b = np.concatenate(parts_y, axis=0)
        xt_b = np.concatenate(parts_xt, axis=0)
        mask_b = np.concatenate(parts_mask, axis=0)

        perm = gen.permutation(x_b.shape[0])
        return DistillBatch(
            x_ctx=x_b[perm],
            y_teacher=y_b[perm],
            x_target=xt_b[perm],
            is_weak_spot=mask_b[perm],
        )

    def iter_batches(
        self,
        num_batches: int,
        batch_size: int,
        weak_spot_ratio: float = 0.5,
        seed: int = 42,
    ) -> Iterator[DistillBatch]:
        rng = np.random.default_rng(seed)
        for _ in range(num_batches):
            yield self.sample_batch(batch_size=batch_size, weak_spot_ratio=weak_spot_ratio, rng=rng)


# ---------------------------------------------------------------------------
# Strict Sealed-Exam Promotion Polisher
# ---------------------------------------------------------------------------


@dataclass
class JEPAPolishResult:
    """Outcome of a JEPA-Assisted LoRA Champion Polish run."""

    accepted: bool
    rolled_back: bool
    score_before: float
    score_after: float
    steps_run: int
    elapsed_s: float
    stopped_by_time_budget: bool
    backend: str
    mean_distill_loss: float
    mean_jepa_loss: float
    distill_loss_history: List[float] = field(default_factory=list)
    jepa_loss_history: List[float] = field(default_factory=list)
    verified_teacher_fixes: int = 0
    polished_state: Optional[ModelState] = None


class JEPALoRAChampionPolisher:
    """Production 5-10 minute JEPA-Assisted LoRA Champion Polisher with strict rollback."""

    def __init__(
        self,
        judge: TournamentJudge,
        config: Optional[JEPALoRAConfig] = None,
        api_router: Optional[KaggleAPIRouter] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.judge = judge
        self.config = config if config is not None else JEPALoRAConfig()
        self.api_router = api_router
        self.clock = clock

    def _build_layer_dataset(
        self,
        running_x: np.ndarray,
        target_y: np.ndarray,
        weak_spot_acts: Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> WeakSpotDistillDataset:
        ds = WeakSpotDistillDataset()
        gen = rng if rng is not None else np.random.default_rng(0)
        # Create a slightly perturbed target view for JEPA latent prediction
        x_target_anchor = running_x + gen.normal(0.0, 0.02, running_x.shape)
        ds.add_anchor_samples(running_x, target_y, x_target=x_target_anchor)

        if weak_spot_acts is not None:
            wx, wy, wxt = weak_spot_acts
            if wx.shape[1] == running_x.shape[1] and wy.shape[1] == target_y.shape[1]:
                ds.add_weak_spot_samples(wx, wy, x_target=wxt)
        return ds

    def polish(
        self,
        champion: ModelState,
        champion_score: CandidateScore,
        calibration_acts: Dict[str, np.ndarray],
        weak_spot_dataset: Optional[WeakSpotDistillDataset] = None,
        inference_fn: Optional[Callable[[ModelState, str], str]] = None,
        sealed_eval_fn: Optional[Callable[[ModelState], CandidateScore]] = None,
        seed: int = 42,
    ) -> JEPAPolishResult:
        """Polish the #1 champion within `time_budget_s` and gate on sealed exam score."""
        start_time = self.clock()
        rng = np.random.default_rng(seed)

        # Ingest verified teacher fixes from API Brain if available
        verified_fixes_count = 0
        if weak_spot_dataset is not None:
            if self.api_router is not None and champion_score.missed_ids:
                weak_spot_dataset.ingest_from_api_brain(
                    missed_ids=champion_score.missed_ids,
                    exam_suite=self.judge.exam_suite,
                    api_router=self.api_router,
                )
            verified_fixes_count = len(weak_spot_dataset.verified_fixes)
        elif self.api_router is not None and champion_score.missed_ids:
            tmp_ds = WeakSpotDistillDataset()
            tmp_ds.ingest_from_api_brain(
                missed_ids=champion_score.missed_ids,
                exam_suite=self.judge.exam_suite,
                api_router=self.api_router,
            )
            verified_fixes_count = len(tmp_ds.verified_fixes)

        # Keep an untouched snapshot of the unpolished champion for clean rollback
        unpolished_snapshot = ModelState(
            name=champion.name,
            weights={k: v.copy() for k, v in champion.weights.items()},
            metadata=dict(champion.metadata),
        )
        new_weights = {k: v.copy() for k, v in champion.weights.items()}

        x_in = calibration_acts.get("input")
        distill_history: List[float] = []
        jepa_history: List[float] = []
        steps_run = 0
        stopped_by_time_budget = False
        backend_used = "numpy"

        if x_in is not None:
            running_x = np.asarray(x_in, dtype=np.float64)
            eligible_keys = [
                k for k in sorted(new_weights)
                if new_weights[k].ndim == 2 and calibration_acts.get(f"target:{k}") is not None
            ]
            steps_per_layer = max(1, self.config.max_steps // max(1, len(eligible_keys)))

            for key in eligible_keys:
                if (self.clock() - start_time) >= self.config.time_budget_s:
                    stopped_by_time_budget = True
                    break

                target_y = np.asarray(calibration_acts[f"target:{key}"], dtype=np.float64)
                w_base = np.asarray(new_weights[key], dtype=np.float64)
                if running_x.shape[1] != w_base.shape[0] or target_y.shape[1] != w_base.shape[1]:
                    continue

                d_in, d_out = w_base.shape
                r = min(self.config.rank, d_in, d_out)
                lora_a = rng.normal(0.0, 0.02, (d_in, r))
                lora_b = np.zeros((r, d_out), dtype=np.float64)
                predictor_p = np.eye(d_out, dtype=np.float64) + rng.normal(0.0, 0.02, (d_out, d_out))
                ema_state = EMAEncoderState.from_weights(w_base, decay=self.config.ema_decay)
                opt_state = AdamWState.zeros_like(lora_a, lora_b, predictor_p)

                # Use caller-provided dataset if shapes match this layer, else build layer dataset
                use_external_ds = False
                if weak_spot_dataset is not None and (
                    weak_spot_dataset.num_weak_spots > 0 or weak_spot_dataset.num_anchors > 0
                ):
                    probe = weak_spot_dataset.sample_batch(
                        batch_size=1,
                        weak_spot_ratio=self.config.weak_spot_ratio,
                        rng=rng,
                    )
                    if probe.x_ctx.shape[1] == d_in and probe.y_teacher.shape[1] == d_out:
                        use_external_ds = True

                layer_ds = (
                    weak_spot_dataset
                    if use_external_ds and weak_spot_dataset is not None
                    else self._build_layer_dataset(running_x, target_y, rng=rng)
                )

                effective_batch = min(
                    self.config.batch_size,
                    max(1, layer_ds.num_weak_spots + layer_ds.num_anchors),
                )

                for _ in range(steps_per_layer):
                    if (self.clock() - start_time) >= self.config.time_budget_s:
                        stopped_by_time_budget = True
                        break

                    batch = layer_ds.sample_batch(
                        batch_size=effective_batch,
                        weak_spot_ratio=self.config.weak_spot_ratio,
                        rng=rng,
                    )
                    out = jepa_distill_step(
                        w_base=w_base,
                        lora_a=lora_a,
                        lora_b=lora_b,
                        predictor_p=predictor_p,
                        x_ctx=batch.x_ctx,
                        y_teacher=batch.y_teacher,
                        ema_state=ema_state,
                        opt_state=opt_state,
                        config=self.config,
                        x_target=batch.x_target,
                        start_time=start_time,
                        clock=self.clock,
                    )
                    if out.metrics.timed_out:
                        stopped_by_time_budget = True
                        break

                    lora_a = out.lora_a
                    lora_b = out.lora_b
                    predictor_p = out.predictor_p
                    ema_state = out.ema_state
                    opt_state = out.opt_state
                    backend_used = out.metrics.backend
                    distill_history.append(out.metrics.distill_loss)
                    jepa_history.append(out.metrics.jepa_loss)
                    steps_run += 1

                scale = self.config.alpha / float(r)
                w_polished = (w_base + scale * (lora_a @ lora_b)).astype(new_weights[key].dtype)
                new_weights[key] = w_polished
                running_x = (
                    running_x @ w_polished.astype(np.float64)
                    if d_in != d_out
                    else running_x + 0.1 * (running_x @ w_polished.astype(np.float64))
                )

        elapsed_s = max(0.0, self.clock() - start_time)
        candidate = ModelState(
            name=f"{champion.name}_jepa_lora_polished",
            weights=new_weights,
            metadata={
                **champion.metadata,
                "jepa_lora_polish": {
                    "steps_run": steps_run,
                    "elapsed_s": round(elapsed_s, 4),
                    "stopped_by_time_budget": stopped_by_time_budget,
                    "backend": backend_used,
                    "rank": self.config.rank,
                    "alpha": self.config.alpha,
                    "ema_decay": self.config.ema_decay,
                    "jepa_weight": self.config.jepa_weight,
                    "cosine_weight": self.config.cosine_weight,
                    "verified_teacher_fixes": verified_fixes_count,
                },
            },
        )

        # Strict sealed-exam promotion gate
        if sealed_eval_fn is not None:
            new_score = sealed_eval_fn(candidate)
        else:
            new_score = self.judge.evaluate_candidate(candidate, inference_fn=inference_fn)

        improved = (
            new_score.sanity_ok
            and (new_score.final_score > champion_score.final_score + self.config.min_score_improvement)
        )
        rolled_back = not improved

        return JEPAPolishResult(
            accepted=improved,
            rolled_back=rolled_back,
            score_before=champion_score.final_score,
            score_after=new_score.final_score,
            steps_run=steps_run,
            elapsed_s=round(elapsed_s, 6),
            stopped_by_time_budget=stopped_by_time_budget,
            backend=backend_used,
            mean_distill_loss=round(float(np.mean(distill_history)) if distill_history else 0.0, 6),
            mean_jepa_loss=round(float(np.mean(jepa_history)) if jepa_history else 0.0, 6),
            distill_loss_history=distill_history,
            jepa_loss_history=jepa_history,
            verified_teacher_fixes=verified_fixes_count,
            polished_state=candidate if improved else unpolished_snapshot,
        )
