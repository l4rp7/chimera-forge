"""Comprehensive verification suite for the JEPA-Assisted LoRA Champion Polisher."""

from __future__ import annotations

import numpy as np
import pytest

from model_factory.config import FactoryConfig, KaggleAPIRouter
from model_factory.factory.jepa_polisher import (
    AdamWState,
    EMAEncoderState,
    JEPALoRAChampionPolisher,
    JEPALoRAConfig,
    WeakSpotDistillDataset,
    compute_jepa_losses_and_grads,
    jepa_distill_step,
)
from model_factory.judge.exams import CandidateScore, ExamMaker, TournamentJudge
from model_factory.plugins.merge_ops import ModelState


def test_config_defaults_and_lr_schedule():
    cfg = JEPALoRAConfig()
    assert cfg.ema_decay == pytest.approx(0.99)
    assert cfg.jepa_weight == pytest.approx(0.25)
    assert cfg.cosine_weight == pytest.approx(0.5)
    assert cfg.time_budget_s == pytest.approx(480.0)

    # Linear warmup then cosine decay
    lr0 = cfg.lr_at_step(0)
    lr_warm = cfg.lr_at_step(cfg.warmup_steps - 1)
    lr_end = cfg.lr_at_step(cfg.max_steps - 1)
    assert 0.0 < lr0 < lr_warm
    assert lr_warm == pytest.approx(cfg.lr)
    assert lr_end == pytest.approx(cfg.lr * cfg.min_lr_ratio, rel=1e-4)

    with pytest.raises(ValueError):
        JEPALoRAConfig(ema_decay=1.0)
    with pytest.raises(ValueError):
        JEPALoRAConfig(cosine_weight=1.5)


def test_analytical_gradients_match_finite_differences():
    rng = np.random.default_rng(123)
    batch, d_in, d_out, rank = 6, 8, 6, 3
    w_base = rng.normal(0.0, 0.3, (d_in, d_out))
    lora_a = rng.normal(0.0, 0.2, (d_in, rank))
    lora_b = rng.normal(0.0, 0.2, (rank, d_out))
    predictor_p = np.eye(d_out) + rng.normal(0.0, 0.1, (d_out, d_out))
    x_ctx = rng.normal(0.0, 1.0, (batch, d_in))
    y_teacher = rng.normal(0.0, 1.0, (batch, d_out))
    z_ema = rng.normal(0.0, 1.0, (batch, d_out))
    cfg = JEPALoRAConfig(rank=rank, alpha=6.0, jepa_weight=0.4, cosine_weight=0.5)

    _, _, _, _, _, g_a, g_b, g_p = compute_jepa_losses_and_grads(
        w_base, lora_a, lora_b, predictor_p, x_ctx, y_teacher, z_ema, cfg
    )

    eps = 1e-6

    def loss_only(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
        return compute_jepa_losses_and_grads(
            w_base, a, b, p, x_ctx, y_teacher, z_ema, cfg
        )[0]

    for name, param, grad in [("A", lora_a, g_a), ("B", lora_b, g_b), ("P", predictor_p, g_p)]:
        num_grad = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            p_plus = param.copy()
            p_minus = param.copy()
            p_plus[idx] += eps
            p_minus[idx] -= eps
            if name == "A":
                l_plus = loss_only(p_plus, lora_b, predictor_p)
                l_minus = loss_only(p_minus, lora_b, predictor_p)
            elif name == "B":
                l_plus = loss_only(lora_a, p_plus, predictor_p)
                l_minus = loss_only(lora_a, p_minus, predictor_p)
            else:
                l_plus = loss_only(lora_a, lora_b, p_plus)
                l_minus = loss_only(lora_a, lora_b, p_minus)
            num_grad[idx] = (l_plus - l_minus) / (2.0 * eps)
        np.testing.assert_allclose(grad, num_grad, rtol=1e-4, atol=1e-6)


def test_monotonic_loss_decrease_on_distill_and_jepa():
    rng = np.random.default_rng(7)
    batch, d_in, d_out, rank = 32, 12, 12, 6
    w_teacher = rng.normal(0.0, 0.35, (d_in, d_out))
    # Drifted student weight with low-rank error
    low_rank_err = rng.normal(0.0, 0.12, (d_in, rank)) @ rng.normal(0.0, 0.12, (rank, d_out))
    w_base = w_teacher - low_rank_err

    x_ctx = rng.normal(0.0, 1.0, (batch, d_in))
    x_target = x_ctx + rng.normal(0.0, 0.1, (batch, d_in))
    y_teacher = x_ctx @ w_teacher

    lora_a = rng.normal(0.0, 0.05, (d_in, rank))
    lora_b = np.zeros((rank, d_out), dtype=np.float64)
    predictor_p = np.eye(d_out) + rng.normal(0.0, 0.15, (d_out, d_out))
    ema_state = EMAEncoderState.from_weights(w_base, decay=0.99)
    opt_state = AdamWState.zeros_like(lora_a, lora_b, predictor_p)

    cfg = JEPALoRAConfig(
        rank=rank,
        alpha=float(rank),
        lr=0.015,
        warmup_steps=0,
        max_steps=40,
        ema_decay=0.99,
        jepa_weight=0.35,
        cosine_weight=0.5,
        weight_decay=0.0,
    )

    distill_losses = []
    jepa_losses = []
    for _ in range(30):
        out = jepa_distill_step(
            w_base=w_base,
            lora_a=lora_a,
            lora_b=lora_b,
            predictor_p=predictor_p,
            x_ctx=x_ctx,
            y_teacher=y_teacher,
            ema_state=ema_state,
            opt_state=opt_state,
            config=cfg,
            x_target=x_target,
        )
        lora_a, lora_b, predictor_p = out.lora_a, out.lora_b, out.predictor_p
        ema_state, opt_state = out.ema_state, out.opt_state
        distill_losses.append(out.metrics.distill_loss)
        jepa_losses.append(out.metrics.jepa_loss)

    # Verify strict monotonic decrease on both L_distill and L_JEPA across the run
    assert all(distill_losses[i + 1] < distill_losses[i] for i in range(len(distill_losses) - 1)), (
        f"L_distill did not decrease monotonically: {distill_losses}"
    )
    assert all(jepa_losses[i + 1] < jepa_losses[i] for i in range(len(jepa_losses) - 1)), (
        f"L_JEPA did not decrease monotonically: {jepa_losses}"
    )
    assert distill_losses[-1] < distill_losses[0] * 0.25
    assert jepa_losses[-1] < jepa_losses[0] * 0.35


def test_ema_target_encoder_tracking():
    rng = np.random.default_rng(19)
    d_in, d_out, rank = 8, 8, 4
    w_base = rng.normal(0.0, 0.3, (d_in, d_out))
    w_teacher = w_base + rng.normal(0.0, 0.1, (d_in, d_out))
    x_ctx = rng.normal(0.0, 1.0, (16, d_in))
    y_teacher = x_ctx @ w_teacher

    lora_a = rng.normal(0.0, 0.1, (d_in, rank))
    lora_b = rng.normal(0.0, 0.1, (rank, d_out))
    predictor_p = np.eye(d_out)
    ema_state = EMAEncoderState.from_weights(w_base, decay=0.95)
    opt_state = AdamWState.zeros_like(lora_a, lora_b, predictor_p)
    cfg = JEPALoRAConfig(rank=rank, alpha=8.0, lr=0.02, warmup_steps=1, max_steps=10, ema_decay=0.95)

    w_ema_prev = ema_state.w_ema.copy()
    out = jepa_distill_step(
        w_base=w_base,
        lora_a=lora_a,
        lora_b=lora_b,
        predictor_p=predictor_p,
        x_ctx=x_ctx,
        y_teacher=y_teacher,
        ema_state=ema_state,
        opt_state=opt_state,
        config=cfg,
    )

    scale = cfg.alpha / float(rank)
    w_eff_new = w_base + scale * (out.lora_a @ out.lora_b)
    expected_ema = 0.95 * w_ema_prev + 0.05 * w_eff_new

    np.testing.assert_allclose(out.ema_state.w_ema, expected_ema, rtol=1e-12, atol=1e-12)
    assert out.ema_state.step == 1
    # EMA moved toward w_eff_new while staying smoothly behind it
    dist_before = np.linalg.norm(w_ema_prev - w_eff_new)
    dist_after = np.linalg.norm(out.ema_state.w_ema - w_eff_new)
    assert dist_after == pytest.approx(0.95 * dist_before, rel=1e-9)


def test_weak_spot_dataset_api_ingestion_and_balanced_batches():
    suite = ExamMaker(seed=5).build_fresh_suite(n_math=3, n_logic=2)
    # Mock API Brain answers: correct on math_0 & logic_0, wrong on math_1
    answers = {
        suite[0].prompt: f"The final answer is {suite[0].expected_answer}",
        suite[1].prompt: "The final answer is -9999999",
        suite[3].prompt: f"Next is {suite[3].expected_answer}",
    }

    def mock_teacher(prompt: str) -> str:
        for q, ans in answers.items():
            if q in prompt:
                return ans
        return ""

    router = KaggleAPIRouter(
        FactoryConfig(daily_api_budget_usd=5.0),
        mock_catalog={"deepseek-ai/deepseek-v4-pro": mock_teacher},
    )

    rng = np.random.default_rng(99)
    ds = WeakSpotDistillDataset()
    ds.add_anchor_samples(rng.normal(0, 1, (20, 6)), rng.normal(0, 1, (20, 6)))

    def encoder(item, sol):
        return rng.normal(0, 1, (2, 6)), rng.normal(0, 1, (2, 6)), None

    verified = ds.ingest_from_api_brain(
        missed_ids=[suite[0].item_id, suite[1].item_id, suite[3].item_id],
        exam_suite=suite,
        api_router=router,
        feature_encoder=encoder,
    )
    assert [v.item_id for v in verified] == [suite[0].item_id, suite[3].item_id]
    assert ds.num_weak_spots == 4
    assert ds.num_anchors == 20

    batch = ds.sample_batch(batch_size=10, weak_spot_ratio=0.5, rng=rng)
    assert batch.x_ctx.shape == (10, 6)
    assert batch.y_teacher.shape == (10, 6)
    assert batch.x_target.shape == (10, 6)
    assert int(np.sum(batch.is_weak_spot)) == 5
    assert int(np.sum(~batch.is_weak_spot)) == 5


def test_time_budget_enforcement_halts_early():
    rng = np.random.default_rng(31)
    d = 8
    w_true = rng.normal(0.0, 0.3, (d, d))
    w_champ = w_true + rng.normal(0.0, 0.05, (d, d))
    x = rng.normal(0.0, 1.0, (24, d))
    calib = {"input": x, "target:layer0": x @ w_true}
    suite = ExamMaker(seed=31).build_fresh_suite(n_math=4, n_logic=4)
    judge = TournamentJudge({"layer0": w_true}, calib, suite)
    champ = ModelState("champ", {"layer0": w_champ}, {})
    base_score = judge.evaluate_candidate(champ)

    # Deterministic fake clock that advances 100s on every call
    now = [0.0]

    def fake_clock() -> float:
        t = now[0]
        now[0] += 100.0
        return t

    cfg = JEPALoRAConfig(rank=4, max_steps=100, time_budget_s=480.0, batch_size=8)
    polisher = JEPALoRAChampionPolisher(judge=judge, config=cfg, clock=fake_clock)
    result = polisher.polish(champ, base_score, calib, seed=31)

    assert result.stopped_by_time_budget is True
    assert result.steps_run < cfg.max_steps
    assert result.steps_run >= 1

    # Also verify direct step-level budget guard leaves weights untouched
    ema = EMAEncoderState.from_weights(w_champ)
    la = np.ones((d, 4))
    lb = np.ones((4, d))
    p = np.eye(d)
    opt = AdamWState.zeros_like(la, lb, p)
    step_out = jepa_distill_step(
        w_base=w_champ,
        lora_a=la,
        lora_b=lb,
        predictor_p=p,
        x_ctx=x,
        y_teacher=x @ w_true,
        ema_state=ema,
        opt_state=opt,
        config=cfg,
        start_time=0.0,
        clock=lambda: 500.0,
    )
    assert step_out.metrics.timed_out is True
    assert step_out.opt_state.step == 0
    np.testing.assert_array_equal(step_out.lora_a, la)


def test_strict_rollback_when_polish_hurts_or_ties_sealed_score():
    rng = np.random.default_rng(77)
    d = 8
    w_true = rng.normal(0.0, 0.3, (d, d))
    w_champ = w_true + rng.normal(0.0, 0.08, (d, d))
    w_champ_orig = w_champ.copy()
    x = rng.normal(0.0, 1.0, (24, d))
    calib = {"input": x, "target:layer0": x @ w_true}
    suite = ExamMaker(seed=77).build_fresh_suite(n_math=4, n_logic=4)
    judge = TournamentJudge({"layer0": w_true}, calib, suite)
    champ = ModelState("champ_v2", {"layer0": w_champ}, {"origin": "tournament"})
    base_score = CandidateScore(
        name="champ_v2",
        stage_reached=3,
        sanity_ok=True,
        stage2_score=0.90,
        stage3_score=0.85,
        drift_penalty=0.0,
        final_score=0.8675,
        missed_ids=["math_0"],
    )

    cfg = JEPALoRAConfig(rank=4, alpha=8.0, lr=0.01, max_steps=15, time_budget_s=60.0)
    polisher = JEPALoRAChampionPolisher(judge=judge, config=cfg)

    # Case 1: Polish hurts sealed exam score -> MUST roll back cleanly
    def hurting_sealed_eval(cand: ModelState) -> CandidateScore:
        return CandidateScore(
            name=cand.name,
            stage_reached=3,
            sanity_ok=True,
            stage2_score=0.80,
            stage3_score=0.70,
            drift_penalty=0.02,
            final_score=0.715,
            missed_ids=["math_0", "math_1"],
        )

    res_hurt = polisher.polish(champ, base_score, calib, sealed_eval_fn=hurting_sealed_eval, seed=77)
    assert res_hurt.accepted is False
    assert res_hurt.rolled_back is True
    assert res_hurt.score_after < res_hurt.score_before
    assert res_hurt.polished_state is not None
    assert res_hurt.polished_state.name == "champ_v2"
    np.testing.assert_array_equal(res_hurt.polished_state.weights["layer0"], w_champ_orig)

    # Case 2: Tie (no strict improvement) -> MUST also roll back cleanly
    def tie_sealed_eval(cand: ModelState) -> CandidateScore:
        return CandidateScore(
            name=cand.name,
            stage_reached=3,
            sanity_ok=True,
            stage2_score=0.90,
            stage3_score=0.85,
            drift_penalty=0.0,
            final_score=base_score.final_score,
            missed_ids=["math_0"],
        )

    res_tie = polisher.polish(champ, base_score, calib, sealed_eval_fn=tie_sealed_eval, seed=77)
    assert res_tie.accepted is False
    assert res_tie.rolled_back is True
    np.testing.assert_array_equal(res_tie.polished_state.weights["layer0"], w_champ_orig)


def test_promotion_succeeds_when_polish_improves_sealed_score_and_jax_flag_safe():
    rng = np.random.default_rng(101)
    d = 10
    w_true = rng.normal(0.0, 0.35, (d, d))
    # Substantial drift so polish clearly improves TournamentJudge score
    w_champ = w_true + rng.normal(0.0, 0.18, (d, d))
    x = rng.normal(0.0, 1.0, (32, d))
    calib = {"input": x, "target:layer0": x @ w_true}
    suite = ExamMaker(seed=101).build_fresh_suite(n_math=6, n_logic=4)
    judge = TournamentJudge({"layer0": w_true}, calib, suite)
    champ = ModelState("drifted_champ", {"layer0": w_champ}, {})
    base_score = judge.evaluate_candidate(champ)

    # Also test use_jax=True (uses JAX if installed, else gracefully falls back to NumPy)
    cfg = JEPALoRAConfig(
        rank=6,
        alpha=12.0,
        lr=0.02,
        warmup_steps=3,
        max_steps=40,
        batch_size=16,
        time_budget_s=120.0,
        use_jax=True,
    )
    polisher = JEPALoRAChampionPolisher(judge=judge, config=cfg)
    result = polisher.polish(champ, base_score, calib, seed=101)

    assert result.backend in {"numpy", "jax"}
    assert result.accepted is True
    assert result.rolled_back is False
    assert result.score_after > result.score_before
    assert result.polished_state is not None
    assert "jepa_lora_polish" in result.polished_state.metadata
    assert not np.array_equal(result.polished_state.weights["layer0"], w_champ)
