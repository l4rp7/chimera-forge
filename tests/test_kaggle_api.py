"""Comprehensive pytest suite for model_factory.runtime.kaggle_api."""

from __future__ import annotations

import datetime as dt
import json
import sys
import types
from typing import Any, Callable, List

import pytest

from model_factory.runtime.kaggle_api import (
    BudgetExceededError,
    BudgetLedger,
    CRITIC_DIAGNOSIS_SCHEMA_KEYS,
    KaggleAPIProxyRouter,
    PAPER_SCOUT_SCHEMA_KEYS,
    WEAK_SPOT_TEACHER_SCHEMA_KEYS,
    build_critic_diagnosis_prompt,
    build_paper_scout_prompt,
    build_weak_spot_teacher_prompt,
    estimate_cost_usd,
    estimate_tokens,
    extract_json_object,
    strip_markdown_fences,
)


class _PromptObjLLM:
    """Mock Kaggle LLM exposing a `.prompt(text)` method."""

    def __init__(self, handler: Callable[[str], str]):
        self._handler = handler
        self.calls: List[str] = []

    def prompt(self, text: str) -> str:
        self.calls.append(text)
        return self._handler(text)


# ---------------------------------------------------------------------------
# 1. Pure Python + NumPy constraint & Live Catalog Discovery
# ---------------------------------------------------------------------------


def test_no_top_level_torch_import():
    assert "torch" not in sys.modules or "model_factory.runtime.kaggle_api" in sys.modules
    import inspect
    import model_factory.runtime.kaggle_api as mod

    source = inspect.getsource(mod)
    assert "import torch" not in source
    assert "from torch" not in source


def test_live_kbench_catalog_autodiscovery(monkeypatch):
    fake_kbench = types.ModuleType("kaggle_benchmarks")
    fake_kbench.llms = {
        "openai/gpt-5-mini": lambda p: "mini",
        "anthropic/claude-opus-4": _PromptObjLLM(lambda p: "opus"),
        "google/gemini-3-flash": _PromptObjLLM(lambda p: "flash"),
        "deepseek/deepseek-v4-pro": _PromptObjLLM(lambda p: "ds-pro"),
    }
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks", fake_kbench)

    router = KaggleAPIProxyRouter()
    assert router.heavy_model_id == "deepseek/deepseek-v4-pro"
    assert router.fast_model_id == "google/gemini-3-flash"
    summary = router.summary()
    assert summary["available_count"] == 4
    assert summary["heavy_model"] == "deepseek/deepseek-v4-pro"
    assert summary["fast_model"] == "google/gemini-3-flash"


def test_missing_kbench_graceful_empty_catalog(monkeypatch):
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks", None)
    router = KaggleAPIProxyRouter()
    assert router.catalog == {}
    assert router.heavy_model_id is None
    assert router.fast_model_id is None
    assert router.call_text("hello", tier="fast", role="paper_scout") is None


# ---------------------------------------------------------------------------
# 2. Heavy / Fast Tier Selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "catalog_keys,expected_heavy,expected_fast",
    [
        (
            ["openai/gpt-5-mini", "deepseek/deepseek-v4-flash", "anthropic/claude-opus", "google/gemini-3-pro"],
            "anthropic/claude-opus",
            "deepseek/deepseek-v4-flash",
        ),
        (
            ["openai/gpt-5-mini", "openai/gpt-5", "anthropic/claude-haiku"],
            "openai/gpt-5",
            "anthropic/claude-haiku",
        ),
        (
            ["google/gemini-3-flash", "google/gemini-3-pro", "anthropic/claude-sonnet"],
            "anthropic/claude-sonnet",
            "google/gemini-3-flash",
        ),
        (
            ["openai/gpt-5-mini", "google/gemini-3-pro"],
            "google/gemini-3-pro",
            "openai/gpt-5-mini",
        ),
    ],
)
def test_heavy_and_fast_tier_selection(catalog_keys, expected_heavy, expected_fast):
    catalog = {k: (lambda p, name=k: f"from:{name}") for k in catalog_keys}
    router = KaggleAPIProxyRouter(catalog=catalog)
    assert router.heavy_model_id == expected_heavy
    assert router.fast_model_id == expected_fast
    assert router.call_text("hi", tier="heavy", role="upgrader") == f"from:{expected_heavy}"
    assert router.call_text("hi", tier="fast", role="paper_scout") == f"from:{expected_fast}"


# ---------------------------------------------------------------------------
# 3. Strict $10/day Budget Enforcement & Role Sub-Budgets
# ---------------------------------------------------------------------------


def test_budget_ledger_defaults_and_call_tracking():
    now = dt.datetime(2026, 12, 16, 10, 0, 0, tzinfo=dt.timezone.utc)
    ledger = BudgetLedger(daily_cap_usd=10.0, clock=lambda: now)

    assert set(ledger.role_budgets.keys()) == {
        "paper_scout",
        "exam_maker",
        "upgrader",
        "weak_spot_teacher",
    }
    assert pytest.approx(sum(ledger.role_budgets.values()), abs=1e-6) == 10.0

    rec = ledger.record_call(
        role="paper_scout",
        model_id="deepseek-v4-flash",
        estimated_input_tokens=400,
        estimated_output_tokens=200,
        usd_cost=0.50,
        tier="fast",
    )
    assert rec.timestamp == now.isoformat()
    assert rec.role == "paper_scout"
    assert rec.model_id == "deepseek-v4-flash"
    assert rec.estimated_input_tokens == 400
    assert rec.estimated_output_tokens == 200
    assert rec.usd_cost == 0.50
    assert pytest.approx(ledger.spent_today_usd(), abs=1e-6) == 0.50
    assert pytest.approx(ledger.remaining_daily_usd(), abs=1e-6) == 9.50
    assert pytest.approx(ledger.remaining_role_usd("paper_scout"), abs=1e-6) == 2.00


def test_role_sub_budget_enforcement_and_isolation():
    now = dt.datetime(2026, 12, 16, 12, 0, 0, tzinfo=dt.timezone.utc)
    ledger = BudgetLedger(
        daily_cap_usd=10.0,
        role_budgets={
            "paper_scout": 2.0,
            "exam_maker": 2.5,
            "upgrader": 3.5,
            "weak_spot_teacher": 2.0,
        },
        clock=lambda: now,
    )

    ledger.record_call("paper_scout", "gemini-3-flash", 100, 100, 1.50)
    assert ledger.can_spend("paper_scout", 0.50) is True
    assert ledger.can_spend("paper_scout", 0.51) is False

    with pytest.raises(BudgetExceededError, match="paper_scout"):
        ledger.record_call("paper_scout", "gemini-3-flash", 100, 100, 0.60)

    # Other roles still have their own sub-budgets intact.
    assert ledger.can_spend("upgrader", 3.00) is True
    ledger.record_call("upgrader", "deepseek-v4-pro", 500, 500, 3.00, tier="heavy")
    assert pytest.approx(ledger.spent_today_usd(), abs=1e-6) == 4.50


def test_strict_daily_cap_across_roles_and_day_rollover():
    current_day = [dt.datetime(2026, 12, 16, 15, 0, 0, tzinfo=dt.timezone.utc)]
    ledger = BudgetLedger(
        daily_cap_usd=10.0,
        role_budgets={
            "paper_scout": 6.0,
            "exam_maker": 6.0,
            "upgrader": 6.0,
            "weak_spot_teacher": 6.0,
        },
        clock=lambda: current_day[0],
    )

    ledger.record_call("paper_scout", "gemini-3-flash", 100, 100, 5.50)
    ledger.record_call("exam_maker", "gemini-3-flash", 100, 100, 4.50)
    assert pytest.approx(ledger.spent_today_usd(), abs=1e-6) == 10.0
    assert ledger.remaining_daily_usd() == 0.0

    # Even though upgrader has $6 sub-budget, daily cap of $10 blocks even $0.01.
    assert ledger.can_spend("upgrader", 0.01) is False
    with pytest.raises(BudgetExceededError, match="Daily cap exceeded"):
        ledger.record_call("upgrader", "deepseek-v4-pro", 10, 10, 0.01)

    # Next UTC day resets daily spend.
    current_day[0] = dt.datetime(2026, 12, 17, 0, 1, 0, tzinfo=dt.timezone.utc)
    assert ledger.spent_today_usd() == 0.0
    assert ledger.can_spend("upgrader", 5.0) is True


def test_router_blocks_calls_when_budget_exhausted():
    llm = _PromptObjLLM(lambda p: '{"light": "GREEN"}')
    router = KaggleAPIProxyRouter(
        catalog={"deepseek-v4-flash": llm},
        daily_cap_usd=1.0,
        role_budgets={"paper_scout": 1.0},
    )

    res1 = router.structured_json_call(
        "classify",
        schema_keys=["light"],
        tier="fast",
        role="paper_scout",
        estimated_cost_usd=0.60,
    )
    assert res1 == {"light": "GREEN"}

    # Second call would push spend to $1.20 > $1.00 -> blocked before invoking LLM!
    res2 = router.structured_json_call(
        "classify again",
        schema_keys=["light"],
        tier="fast",
        role="paper_scout",
        estimated_cost_usd=0.60,
        fallback={"light": "YELLOW"},
    )
    assert res2["light"] == "YELLOW"
    assert res2["_fallback"] is True
    assert "budget_exceeded" in res2["_error"]
    assert len(llm.calls) == 1  # Underlying proxy was never called for the blocked request.


# ---------------------------------------------------------------------------
# 4. JSON Extraction with Fenced Code Blocks & Prose
# ---------------------------------------------------------------------------


def test_strip_markdown_fences_and_extract_json():
    fenced_json = '```json\n{"light": "GREEN", "plug_and_play": true}\n```'
    assert strip_markdown_fences(fenced_json) == '{"light": "GREEN", "plug_and_play": true}'
    assert extract_json_object(fenced_json) == {"light": "GREEN", "plug_and_play": True}

    bare_fenced = '```\n{"priority": "high", "score": 0.92}\n```'
    assert extract_json_object(bare_fenced) == {"priority": "high", "score": 0.92}

    prose_wrapped = (
        "Here is my analysis of the paper:\n"
        '{"light": "YELLOW", "mechanism": "rank-4 adapter"}\n'
        "Hope that helps!"
    )
    assert extract_json_object(prose_wrapped) == {"light": "YELLOW", "mechanism": "rank-4 adapter"}


# ---------------------------------------------------------------------------
# 5. Retry Handling & Safe Fallback
# ---------------------------------------------------------------------------


def test_structured_json_call_retries_on_bad_json_and_missing_keys():
    responses = iter(
        [
            "Not JSON at all, sorry!",
            '```json\n{"light": "GREEN"}\n```',  # missing "plug_and_play"
            '```json\n{"light": "GREEN", "plug_and_play": true}\n```',
        ]
    )
    llm = _PromptObjLLM(lambda p: next(responses))
    router = KaggleAPIProxyRouter(catalog={"gemini-3-flash": llm})

    result = router.structured_json_call(
        "Classify paper",
        schema_keys=["light", "plug_and_play"],
        tier="fast",
        role="paper_scout",
        max_retries=2,
    )
    assert result == {"light": "GREEN", "plug_and_play": True}
    assert len(llm.calls) == 3
    assert "missing required keys" in llm.calls[2]
    assert len(router.ledger.records) == 3


def test_structured_json_call_retries_on_exception_then_succeeds():
    attempts = {"n": 0}

    def flaky_llm(_prompt: str) -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient 503")
        return '{"root_cause": "overflow", "priority": "high"}'

    router = KaggleAPIProxyRouter(catalog={"deepseek-v4-pro": flaky_llm})
    result = router.structured_json_call(
        "Diagnose failure",
        schema_keys=["root_cause", "priority"],
        tier="heavy",
        role="upgrader",
        max_retries=2,
    )
    assert result == {"root_cause": "overflow", "priority": "high"}
    assert attempts["n"] == 2
    assert router.ledger.records[0].success is False
    assert router.ledger.records[1].success is True


def test_structured_json_call_returns_safe_fallback_after_exhausting_retries():
    llm = _PromptObjLLM(lambda p: "still broken json {{{")
    router = KaggleAPIProxyRouter(catalog={"claude-haiku": llm})

    result = router.structured_json_call(
        "Solve problem",
        schema_keys=["steps", "final_answer"],
        tier="fast",
        role="weak_spot_teacher",
        max_retries=1,
    )
    assert result["steps"] is None
    assert result["final_answer"] is None
    assert result["_fallback"] is True
    assert "json_parse_error" in result["_error"]
    assert len(llm.calls) == 2


# ---------------------------------------------------------------------------
# 6. Prompt Builders & Token/Cost Helpers
# ---------------------------------------------------------------------------


def test_prompt_builders_and_end_to_end_structured_calls():
    scout_prompt = build_paper_scout_prompt(
        title="Training-Free Task Vector Routing for Sparse MoE",
        abstract="We route experts via zero-gradient weight-space arithmetic.",
        arxiv_id="2612.01234",
    )
    for key in PAPER_SCOUT_SCHEMA_KEYS:
        assert f'"{key}"' in scout_prompt
    assert "2612.01234" in scout_prompt

    critic_prompt = build_critic_diagnosis_prompt(
        candidate_id="cand_r2_04",
        benchmark_results={"math": 0.42, "code": 0.81},
        failure_examples=[{"prompt": "17*23", "got": "381", "expected": "391"}],
        parent_config={"merge_op": "ties", "density": 0.4},
    )
    for key in CRITIC_DIAGNOSIS_SCHEMA_KEYS:
        assert f'"{key}"' in critic_prompt
    assert "cand_r2_04" in critic_prompt

    teacher_prompt = build_weak_spot_teacher_prompt(
        problem="Compute 17 * 23.",
        student_attempt="17 * 20 = 340, 17 * 3 = 41, sum = 381.",
        expected_answer="391",
        domain="arithmetic",
    )
    for key in WEAK_SPOT_TEACHER_SCHEMA_KEYS:
        assert f'"{key}"' in teacher_prompt
    assert "391" in teacher_prompt

    # End-to-end check with router + token/cost estimators
    assert estimate_tokens("abcd" * 10) == 10
    assert estimate_cost_usd("deepseek-v4-pro", 1000, 1000, tier="heavy") > estimate_cost_usd(
        "deepseek-v4-flash", 1000, 1000, tier="fast"
    )

    mock_payload = json.dumps(
        {
            "error_diagnosis": "Student computed 17 * 3 as 41 instead of 51.",
            "steps": ["17 * 20 = 340", "17 * 3 = 51", "340 + 51 = 391"],
            "final_answer": "391",
            "reusable_rule": "Carry tens carefully when multiplying two-digit numbers by single digits.",
        }
    )
    router = KaggleAPIProxyRouter(catalog={"deepseek-v4-pro": lambda p: f"```json\n{mock_payload}\n```"})
    parsed = router.structured_json_call(
        teacher_prompt,
        schema_keys=WEAK_SPOT_TEACHER_SCHEMA_KEYS,
        tier="heavy",
        role="weak_spot_teacher",
    )
    assert parsed["final_answer"] == "391"
    assert len(parsed["steps"]) == 3
