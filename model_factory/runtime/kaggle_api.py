"""Production Kaggle `kaggle_benchmarks` (`kbench.llms`) dynamic API proxy router and budget manager.

Pure Python + NumPy only (no top-level torch).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Ordered preference patterns for Heavy (frontier coding/reasoning) and Fast (high-throughput) tiers.
DEFAULT_HEAVY_PREFERENCES: Tuple[str, ...] = (
    "deepseek-v4-pro",
    "deepseek/deepseek-v4-pro",
    "deepseek-r1",
    "claude-opus",
    "claude-4-opus",
    "claude-3-7-sonnet",
    "claude-sonnet",
    "gemini-3-pro",
    "gemini-3.0-pro",
    "gemini-2.5-pro",
    "gpt-5",
    "gpt-5-pro",
    "o3",
    "gpt-4o",
)

DEFAULT_FAST_PREFERENCES: Tuple[str, ...] = (
    "deepseek-v4-flash",
    "deepseek/deepseek-v4-flash",
    "deepseek-v4-lite",
    "gemini-3-flash",
    "gemini-3.0-flash",
    "gemini-2.5-flash",
    "gemini-flash",
    "claude-haiku",
    "claude-4-haiku",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-4o-mini",
)

# Substrings that disqualify a candidate from Heavy when matching generic prefixes (e.g. "gpt-5" vs "gpt-5-mini").
_FAST_ONLY_MARKERS: Tuple[str, ...] = ("flash", "haiku", "mini", "nano", "lite", "small")

# Default role budget shares (sum to 1.0 of daily cap, e.g. $10.00/day -> $2.50 / $2.50 / $3.00 / $2.00).
DEFAULT_ROLE_BUDGET_SHARES: Dict[str, float] = {
    "paper_scout": 0.25,
    "exam_maker": 0.25,
    "upgrader": 0.30,
    "weak_spot_teacher": 0.20,
}

# Approximate per-1M-token USD pricing: (input_per_1m, output_per_1m).
MODEL_PRICING_PER_1M: Tuple[Tuple[str, Tuple[float, float]], ...] = (
    ("deepseek-v4-flash", (0.15, 0.60)),
    ("deepseek-v4-pro", (1.25, 5.00)),
    ("claude-opus", (15.00, 75.00)),
    ("claude-sonnet", (3.00, 15.00)),
    ("claude-haiku", (0.80, 4.00)),
    ("gemini-3-flash", (0.20, 0.80)),
    ("gemini-2.5-flash", (0.15, 0.60)),
    ("gemini-flash", (0.20, 0.80)),
    ("gemini-3-pro", (2.50, 10.00)),
    ("gemini-2.5-pro", (1.25, 10.00)),
    ("gpt-5-mini", (0.30, 1.20)),
    ("gpt-5", (5.00, 15.00)),
    ("gpt-4o-mini", (0.15, 0.60)),
    ("gpt-4o", (2.50, 10.00)),
)

DEFAULT_HEAVY_PRICING_PER_1M: Tuple[float, float] = (3.00, 12.00)
DEFAULT_FAST_PRICING_PER_1M: Tuple[float, float] = (0.25, 1.00)

PAPER_SCOUT_SCHEMA_KEYS: Tuple[str, ...] = (
    "light",
    "plug_and_play",
    "mechanism",
    "target_hook",
    "rationale",
)

CRITIC_DIAGNOSIS_SCHEMA_KEYS: Tuple[str, ...] = (
    "root_cause",
    "failing_capabilities",
    "repair_actions",
    "priority",
)

WEAK_SPOT_TEACHER_SCHEMA_KEYS: Tuple[str, ...] = (
    "error_diagnosis",
    "steps",
    "final_answer",
    "reusable_rule",
)


class BudgetExceededError(RuntimeError):
    """Raised when an API call would breach the daily cap or a role sub-budget."""


@dataclass(frozen=True)
class APICallRecord:
    """Immutable audit record for a single proxied LLM API call."""

    timestamp: str
    role: str
    model_id: str
    estimated_input_tokens: int
    estimated_output_tokens: int
    usd_cost: float
    tier: str = "fast"
    success: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token estimate (~4 characters per token, minimum 1 for non-empty)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 4.0)))


def estimate_cost_usd(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    tier: str = "fast",
) -> float:
    """Estimate USD cost for a call based on model_id and token counts."""
    low = (model_id or "").lower()
    in_rate, out_rate = (
        DEFAULT_HEAVY_PRICING_PER_1M if tier == "heavy" else DEFAULT_FAST_PRICING_PER_1M
    )
    for pattern, rates in MODEL_PRICING_PER_1M:
        if pattern in low:
            in_rate, out_rate = rates
            break
    cost = (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0
    return float(np.round(cost, 8))


class BudgetLedger:
    """Tracks every API call and strictly enforces daily + role-level USD budgets."""

    def __init__(
        self,
        daily_cap_usd: float = 10.0,
        role_budgets: Optional[Mapping[str, float]] = None,
        clock: Optional[Callable[[], dt.datetime]] = None,
    ) -> None:
        if daily_cap_usd < 0:
            raise ValueError("daily_cap_usd must be non-negative")
        self.daily_cap_usd: float = float(daily_cap_usd)
        self._clock: Callable[[], dt.datetime] = clock or (lambda: dt.datetime.now(dt.timezone.utc))

        if role_budgets is None:
            self.role_budgets: Dict[str, float] = {
                role: round(self.daily_cap_usd * share, 6)
                for role, share in DEFAULT_ROLE_BUDGET_SHARES.items()
            }
        else:
            for role, limit in role_budgets.items():
                if limit < 0:
                    raise ValueError(f"Role budget for {role!r} must be non-negative")
            self.role_budgets = {role: float(limit) for role, limit in role_budgets.items()}

        self._records: List[APICallRecord] = []

    @property
    def records(self) -> Tuple[APICallRecord, ...]:
        return tuple(self._records)

    def _today_key(self) -> str:
        return self._clock().date().isoformat()

    def _today_records(self) -> List[APICallRecord]:
        today = self._today_key()
        return [r for r in self._records if r.timestamp.startswith(today)]

    def spent_today_usd(self) -> float:
        records = self._today_records()
        if not records:
            return 0.0
        return float(np.sum(np.fromiter((r.usd_cost for r in records), dtype=np.float64)))

    def spent_for_role_today_usd(self, role: str) -> float:
        records = [r for r in self._today_records() if r.role == role]
        if not records:
            return 0.0
        return float(np.sum(np.fromiter((r.usd_cost for r in records), dtype=np.float64)))

    def remaining_daily_usd(self) -> float:
        return max(0.0, round(self.daily_cap_usd - self.spent_today_usd(), 8))

    def remaining_role_usd(self, role: str) -> float:
        daily_rem = self.remaining_daily_usd()
        if role not in self.role_budgets:
            return daily_rem
        role_rem = max(0.0, round(self.role_budgets[role] - self.spent_for_role_today_usd(role), 8))
        return min(daily_rem, role_rem)

    def check_budget(self, role: str, estimated_cost_usd: float) -> Tuple[bool, str]:
        """Return (allowed, reason) without mutating ledger state."""
        if estimated_cost_usd < 0:
            return False, "estimated_cost_usd must be non-negative"
        eps = 1e-9
        projected_daily = self.spent_today_usd() + estimated_cost_usd
        if projected_daily > self.daily_cap_usd + eps:
            return (
                False,
                f"Daily cap exceeded: spent=${self.spent_today_usd():.4f} + "
                f"est=${estimated_cost_usd:.4f} > cap=${self.daily_cap_usd:.4f}",
            )
        if role in self.role_budgets:
            role_spent = self.spent_for_role_today_usd(role)
            role_cap = self.role_budgets[role]
            if role_spent + estimated_cost_usd > role_cap + eps:
                return (
                    False,
                    f"Role '{role}' sub-budget exceeded: spent=${role_spent:.4f} + "
                    f"est=${estimated_cost_usd:.4f} > cap=${role_cap:.4f}",
                )
        return True, "ok"

    def can_spend(self, role: str, estimated_cost_usd: float) -> bool:
        allowed, _ = self.check_budget(role, estimated_cost_usd)
        return allowed

    def record_call(
        self,
        role: str,
        model_id: str,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
        usd_cost: float,
        tier: str = "fast",
        success: bool = True,
        enforce: bool = True,
    ) -> APICallRecord:
        """Record an API call, strictly enforcing daily and role caps when `enforce=True`."""
        if usd_cost < 0:
            raise ValueError("usd_cost must be non-negative")
        if enforce:
            allowed, reason = self.check_budget(role, usd_cost)
            if not allowed:
                raise BudgetExceededError(reason)

        rec = APICallRecord(
            timestamp=self._clock().isoformat(),
            role=role,
            model_id=model_id,
            estimated_input_tokens=int(max(0, estimated_input_tokens)),
            estimated_output_tokens=int(max(0, estimated_output_tokens)),
            usd_cost=float(round(usd_cost, 8)),
            tier=tier,
            success=bool(success),
        )
        self._records.append(rec)
        return rec

    def summary(self) -> Dict[str, Any]:
        today_recs = self._today_records()
        role_spent: Dict[str, float] = {role: 0.0 for role in self.role_budgets}
        for rec in today_recs:
            role_spent[rec.role] = round(role_spent.get(rec.role, 0.0) + rec.usd_cost, 6)
        return {
            "date": self._today_key(),
            "daily_cap_usd": round(self.daily_cap_usd, 6),
            "spent_today_usd": round(self.spent_today_usd(), 6),
            "remaining_daily_usd": round(self.remaining_daily_usd(), 6),
            "call_count_today": len(today_recs),
            "role_budgets": dict(self.role_budgets),
            "role_spent": role_spent,
        }


_FENCE_BLOCK_RE = re.compile(
    r"```(?:json|JSON)?\s*\n?(.*?)```",
    flags=re.DOTALL,
)


def strip_markdown_fences(raw_text: str) -> str:
    """Strip markdown code fences (```json ... ``` or ``` ... ```) from LLM output."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    match = _FENCE_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from raw model text (handling fences & prose)."""
    cleaned = strip_markdown_fences(raw_text)
    if not cleaned:
        raise ValueError("Empty model response")

    # Fast path: entire cleaned string is a JSON object.
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback path: scan for balanced top-level `{ ... }` JSON objects.
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[idx:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    raise ValueError("No valid JSON object found in model output")


class KaggleAPIProxyRouter:
    """Dynamic router over Kaggle `kaggle_benchmarks` (`kbench.llms`) with strict budget control."""

    def __init__(
        self,
        catalog: Optional[Mapping[str, Any]] = None,
        daily_cap_usd: float = 10.0,
        role_budgets: Optional[Mapping[str, float]] = None,
        heavy_preferences: Sequence[str] = DEFAULT_HEAVY_PREFERENCES,
        fast_preferences: Sequence[str] = DEFAULT_FAST_PREFERENCES,
        ledger: Optional[BudgetLedger] = None,
        default_max_output_tokens: int = 1024,
    ) -> None:
        self.heavy_preferences: Tuple[str, ...] = tuple(heavy_preferences)
        self.fast_preferences: Tuple[str, ...] = tuple(fast_preferences)
        self.default_max_output_tokens: int = int(max(1, default_max_output_tokens))
        self.ledger: BudgetLedger = (
            ledger
            if ledger is not None
            else BudgetLedger(daily_cap_usd=daily_cap_usd, role_budgets=role_budgets)
        )
        self.catalog: Dict[str, Any] = {}
        self.heavy_model_id: Optional[str] = None
        self.fast_model_id: Optional[str] = None
        self.refresh_catalog(catalog)

    def refresh_catalog(self, catalog: Optional[Mapping[str, Any]] = None) -> Dict[str, Optional[str]]:
        """Auto-discover live models from `kaggle_benchmarks.llms` (or a provided dict)."""
        if catalog is not None:
            self.catalog = dict(catalog)
        else:
            try:
                import kaggle_benchmarks as kbench  # type: ignore

                raw_llms = getattr(kbench, "llms", {})
                self.catalog = dict(raw_llms) if raw_llms is not None else {}
            except Exception:
                self.catalog = {}

        keys = list(self.catalog.keys())
        self.heavy_model_id = self._select_model(keys, self.heavy_preferences, tier="heavy")
        self.fast_model_id = self._select_model(keys, self.fast_preferences, tier="fast")
        return {"heavy": self.heavy_model_id, "fast": self.fast_model_id}

    @staticmethod
    def _select_model(
        keys: Sequence[str],
        preferences: Sequence[str],
        tier: str,
    ) -> Optional[str]:
        if not keys:
            return None

        lowered = [(k, k.lower()) for k in keys]
        for pref in preferences:
            p = pref.lower()
            for orig, low in lowered:
                if p not in low:
                    continue
                # Prevent generic heavy patterns like "gpt-5" from selecting "gpt-5-mini" when matching heavy.
                if tier == "heavy" and not any(m in p for m in _FAST_ONLY_MARKERS):
                    if any(m in low for m in _FAST_ONLY_MARKERS):
                        continue
                return orig

        # Secondary heuristic fallback if none of the explicit preferences matched.
        if tier == "heavy":
            for orig, low in lowered:
                if not any(m in low for m in _FAST_ONLY_MARKERS):
                    return orig
        else:
            for orig, low in lowered:
                if any(m in low for m in _FAST_ONLY_MARKERS):
                    return orig

        return keys[0]

    def resolve_model_id(self, tier: str = "fast") -> Optional[str]:
        normalized = (tier or "fast").strip().lower()
        if normalized == "heavy":
            return self.heavy_model_id or self.fast_model_id
        return self.fast_model_id or self.heavy_model_id

    @staticmethod
    def _invoke_llm(llm: Any, prompt: str) -> str:
        if hasattr(llm, "prompt") and callable(llm.prompt):
            resp = llm.prompt(prompt)
        elif callable(llm):
            resp = llm(prompt)
        elif hasattr(llm, "generate") and callable(llm.generate):
            resp = llm.generate(prompt)
        else:
            raise TypeError(f"Unsupported Kaggle LLM proxy object: {type(llm).__name__}")
        return resp if isinstance(resp, str) else str(resp)

    def call_text(
        self,
        prompt: str,
        tier: str = "fast",
        role: str = "paper_scout",
        estimated_cost_usd: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Execute a single text prompt with pre-flight budget enforcement and ledger recording."""
        model_id = self.resolve_model_id(tier)
        if not model_id or model_id not in self.catalog:
            return None

        in_tokens = estimate_tokens(prompt)
        est_out_tokens = (
            int(max_output_tokens)
            if max_output_tokens is not None
            else self.default_max_output_tokens
        )
        preflight_cost = (
            float(estimated_cost_usd)
            if estimated_cost_usd is not None
            else estimate_cost_usd(model_id, in_tokens, est_out_tokens, tier=tier)
        )

        if not self.ledger.can_spend(role, preflight_cost):
            return None

        llm = self.catalog[model_id]
        try:
            response_text = self._invoke_llm(llm, prompt)
        except Exception:
            # Record minimal input-only cost on failed attempt if caller provided explicit cost or token estimate.
            fail_cost = (
                float(estimated_cost_usd)
                if estimated_cost_usd is not None
                else estimate_cost_usd(model_id, in_tokens, 0, tier=tier)
            )
            if self.ledger.can_spend(role, fail_cost):
                self.ledger.record_call(
                    role=role,
                    model_id=model_id,
                    estimated_input_tokens=in_tokens,
                    estimated_output_tokens=0,
                    usd_cost=fail_cost,
                    tier=tier,
                    success=False,
                    enforce=False,
                )
            raise

        actual_out_tokens = estimate_tokens(response_text)
        actual_cost = (
            float(estimated_cost_usd)
            if estimated_cost_usd is not None
            else estimate_cost_usd(model_id, in_tokens, actual_out_tokens, tier=tier)
        )
        self.ledger.record_call(
            role=role,
            model_id=model_id,
            estimated_input_tokens=in_tokens,
            estimated_output_tokens=actual_out_tokens,
            usd_cost=actual_cost,
            tier=tier,
            success=True,
            enforce=True,
        )
        return response_text

    def structured_json_call(
        self,
        prompt: str,
        schema_keys: Sequence[str],
        tier: str = "fast",
        role: str = "paper_scout",
        max_retries: int = 2,
        estimated_cost_usd: Optional[float] = None,
        fallback: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Call a Kaggle LLM and return a validated JSON dict with retries, fence stripping, and safe fallback."""
        required_keys = list(schema_keys)
        model_id = self.resolve_model_id(tier)

        def _make_fallback(reason: str) -> Dict[str, Any]:
            if fallback is not None:
                base = dict(fallback)
                for key in required_keys:
                    base.setdefault(key, None)
                base.setdefault("_fallback", True)
                base.setdefault("_error", reason)
                return base
            result: Dict[str, Any] = {key: None for key in required_keys}
            result["_fallback"] = True
            result["_error"] = reason
            return result

        if not model_id or model_id not in self.catalog:
            return _make_fallback("no_model_available")

        last_error = "unknown_error"
        active_prompt = prompt
        total_attempts = max(1, int(max_retries) + 1)

        for attempt in range(total_attempts):
            in_tokens = estimate_tokens(active_prompt)
            preflight_cost = (
                float(estimated_cost_usd)
                if estimated_cost_usd is not None
                else estimate_cost_usd(
                    model_id,
                    in_tokens,
                    self.default_max_output_tokens,
                    tier=tier,
                )
            )
            allowed, reason = self.ledger.check_budget(role, preflight_cost)
            if not allowed:
                return _make_fallback(f"budget_exceeded: {reason}")

            try:
                raw_output = self.call_text(
                    active_prompt,
                    tier=tier,
                    role=role,
                    estimated_cost_usd=estimated_cost_usd,
                )
            except BudgetExceededError as exc:
                return _make_fallback(f"budget_exceeded: {exc}")
            except Exception as exc:
                last_error = f"call_error: {exc}"
                if attempt + 1 < total_attempts:
                    continue
                return _make_fallback(last_error)

            if raw_output is None:
                return _make_fallback("budget_exceeded_or_unavailable")

            try:
                parsed = extract_json_object(raw_output)
            except ValueError as exc:
                last_error = f"json_parse_error: {exc}"
                if attempt + 1 < total_attempts:
                    active_prompt = (
                        f"{prompt}\n\n"
                        f"Your previous response was not valid JSON ({exc}). "
                        f"Return ONLY a single valid JSON object containing keys: {required_keys}."
                    )
                    continue
                return _make_fallback(last_error)

            missing = [k for k in required_keys if k not in parsed]
            if not missing:
                return parsed

            last_error = f"missing_schema_keys: {missing}"
            if attempt + 1 < total_attempts:
                active_prompt = (
                    f"{prompt}\n\n"
                    f"Your previous JSON was missing required keys: {missing}. "
                    f"Return ONLY a single valid JSON object containing ALL keys: {required_keys}."
                )
                continue
            return _make_fallback(last_error)

        return _make_fallback(last_error)

    def summary(self) -> Dict[str, Any]:
        return {
            "available_count": len(self.catalog),
            "available_models": list(self.catalog.keys()),
            "heavy_model": self.heavy_model_id,
            "fast_model": self.fast_model_id,
            "budget": self.ledger.summary(),
        }


# ---------------------------------------------------------------------------
# Prompt Builders
# ---------------------------------------------------------------------------


def build_paper_scout_prompt(
    title: str,
    abstract: str,
    arxiv_id: str = "",
) -> str:
    """Build a structured JSON prompt for Paper Scout plug-and-play classification."""
    header = f"arXiv ID: {arxiv_id}\n" if arxiv_id else ""
    return (
        "You are the Paper Scout for Model Factory V2 (a 60-minute TPU v5e-8 tournament engine).\n"
        "Classify whether this paper's method can be implemented as a plug-and-play NumPy/weight-space "
        "or lightweight inference plugin without full pretraining.\n\n"
        f"{header}"
        f"Title: {title.strip()}\n"
        f"Abstract: {abstract.strip()}\n\n"
        "Respond with ONLY a single JSON object containing these exact keys:\n"
        '- "light": "GREEN" (training-free / weight-space / routing / merging / KV), '
        '"YELLOW" (lightweight LoRA/polish <10 min), or "RED" (requires heavy pretraining)\n'
        '- "plug_and_play": boolean\n'
        '- "mechanism": concise 1-sentence technical summary of the core operator\n'
        '- "target_hook": one of "merge_ops", "layer_align", "wsp_booster", "champion_polish", "none"\n'
        '- "rationale": concise justification referencing compute/gradient requirements'
    )


def build_critic_diagnosis_prompt(
    candidate_id: str,
    benchmark_results: Mapping[str, float],
    failure_examples: Iterable[Mapping[str, Any]],
    parent_config: Optional[Mapping[str, Any]] = None,
) -> str:
    """Build a structured JSON prompt for Critic failure diagnosis."""
    scores_json = json.dumps(dict(benchmark_results), sort_keys=True)
    examples_list = list(failure_examples)[:6]
    examples_json = json.dumps(examples_list, indent=2, default=str)
    parent_block = (
        f"\nParent Config: {json.dumps(dict(parent_config), sort_keys=True)}\n"
        if parent_config
        else "\n"
    )
    return (
        "You are the Tournament Critic for Model Factory V2.\n"
        "Diagnose why this candidate model failed on the benchmark suite and propose concrete "
        "weight-space, merge, or polish repairs for the next round.\n\n"
        f"Candidate ID: {candidate_id}\n"
        f"Benchmark Scores: {scores_json}"
        f"{parent_block}"
        f"Failure Examples:\n{examples_json}\n\n"
        "Respond with ONLY a single JSON object containing these exact keys:\n"
        '- "root_cause": concise technical diagnosis of the primary failure mode\n'
        '- "failing_capabilities": list of short capability tags (e.g. ["math_carry", "json_format"])\n'
        '- "repair_actions": list of 1-3 concrete mutation or WSP edit actions\n'
        '- "priority": "high", "medium", or "low"'
    )


def build_weak_spot_teacher_prompt(
    problem: str,
    student_attempt: str,
    expected_answer: Optional[str] = None,
    domain: str = "reasoning",
) -> str:
    """Build a structured JSON prompt for Weak-Spot Teacher step-by-step solving."""
    expected_line = (
        f"Reference Answer: {expected_answer.strip()}\n"
        if expected_answer is not None and str(expected_answer).strip()
        else ""
    )
    return (
        f"You are the Weak-Spot Teacher for Model Factory V2 specializing in {domain}.\n"
        "Inspect the student model's failed attempt, pinpoint the exact reasoning error, and produce "
        "a clean step-by-step solution suitable for targeted champion polish.\n\n"
        f"Problem:\n{problem.strip()}\n\n"
        f"Student Attempt:\n{student_attempt.strip()}\n\n"
        f"{expected_line}"
        "Respond with ONLY a single JSON object containing these exact keys:\n"
        '- "error_diagnosis": exact step where the student went wrong and why\n'
        '- "steps": ordered list of concise, self-contained solution steps\n'
        '- "final_answer": verified final answer string\n'
        '- "reusable_rule": 1-sentence general principle to prevent this mistake on similar problems'
    )
