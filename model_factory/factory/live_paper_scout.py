"""Production Paper Scout & AST-hardened Plugin Compiler for Model Factory V2."""

from __future__ import annotations

import ast
import json
import pathlib
import re
import subprocess
import sys
import textwrap
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from model_factory.config import KaggleAPIRouter

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

ARXIV_API_URL = "https://export.arxiv.org/api/query"
HF_DAILY_PAPERS_URL = "https://huggingface.co/api/daily_papers"

ALLOWED_IMPORT_ROOTS = frozenset({"numpy", "math", "jax", "__future__", "typing"})

FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "builtins",
        "pickle",
        "marshal",
        "tempfile",
        "glob",
        "io",
        "multiprocessing",
        "threading",
        "pty",
        "fcntl",
        "signal",
        "inspect",
        "gc",
        "code",
        "runpy",
        "webbrowser",
        "ftplib",
        "smtplib",
        "ssl",
        "requests",
        "httpx",
    }
)

FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "open",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "input",
    }
)

FORBIDDEN_DUNDERS = frozenset(
    {
        "__builtins__",
        "__subclasses__",
        "__globals__",
        "__code__",
        "__import__",
        "__loader__",
        "__spec__",
        "__class__",
        "__bases__",
        "__mro__",
        "__dict__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
    }
)

# Weighted plug-and-play scoring rules: (phrase, weight)
POSITIVE_CATEGORIES: Dict[str, Tuple[Tuple[str, float], ...]] = {
    "training_free_merging": (
        ("training-free", 3.5),
        ("training free", 3.5),
        ("zero-gradient", 3.5),
        ("gradient-free", 3.0),
        ("model merging", 3.5),
        ("weight merging", 3.0),
        ("task vector", 3.0),
        ("task arithmetic", 3.0),
        ("ties-merging", 3.0),
        ("dare", 1.5),
        ("slerp", 2.5),
        ("lora merge", 3.0),
        ("parameter merging", 3.0),
    ),
    "moe_routing": (
        ("moe routing", 3.5),
        ("expert routing", 3.5),
        ("router calibration", 3.5),
        ("sparse moe", 2.5),
        ("mixture of experts", 2.0),
        ("expert merging", 3.5),
        ("expert pruning", 3.0),
        ("load balancing", 1.5),
    ),
    "kv_compression": (
        ("kv compression", 3.5),
        ("kv cache", 3.0),
        ("kv-cache", 3.0),
        ("sparse kv", 3.5),
        ("cache compression", 3.5),
        ("token eviction", 3.0),
        ("kv quantization", 3.0),
    ),
    "weight_space_repair": (
        ("weight-space repair", 4.0),
        ("weight-space", 3.5),
        ("weight space", 3.5),
        ("layer alignment", 3.0),
        ("activation alignment", 3.0),
        ("spectral shrinkage", 3.5),
        ("null-space", 3.0),
        ("low-rank repair", 3.5),
        ("test-time", 2.5),
        ("layer pruning", 2.5),
        ("post-training", 2.0),
    ),
    "jepa_distillation": (
        ("jepa distillation", 4.5),
        ("jepa", 3.5),
        ("joint-embedding predictive", 3.5),
        ("latent distillation", 3.0),
        ("representation alignment", 2.5),
        ("self-distillation", 2.5),
    ),
}

NEGATIVE_RULES: Tuple[Tuple[str, float], ...] = (
    ("pretraining from scratch", -8.0),
    ("pre-training from scratch", -8.0),
    ("foundation model from scratch", -8.0),
    ("trained from scratch", -7.0),
    ("train from scratch", -7.0),
    ("from scratch", -5.0),
    ("trillion tokens", -7.0),
    ("pre-training corpus", -6.0),
    ("pretraining corpus", -6.0),
    ("pretraining dataset", -5.0),
    ("full pretraining", -6.0),
    ("large-scale pretraining", -6.0),
    ("million gpu hours", -6.0),
    ("scaling law", -3.0),
)

_LIGHT_ORDER = {"GREEN": 0, "YELLOW": 1, "RED": 2}
_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_OLD_ARXIV_ID_RE = re.compile(r"([a-z-]+(?:\.[a-z-]+)?/\d{7})(?:v\d+)?", re.IGNORECASE)


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)


_COMPILED_POSITIVE: Dict[str, Tuple[Tuple[str, float, re.Pattern[str]], ...]] = {
    cat: tuple((phrase, weight, _phrase_pattern(phrase)) for phrase, weight in rules)
    for cat, rules in POSITIVE_CATEGORIES.items()
}
_COMPILED_NEGATIVE: Tuple[Tuple[str, float, re.Pattern[str]], ...] = tuple(
    (phrase, weight, _phrase_pattern(phrase)) for phrase, weight in NEGATIVE_RULES
)


@dataclass(frozen=True)
class PaperScore:
    score: float
    light: str  # "GREEN", "YELLOW", "RED"
    matched_positive: Tuple[str, ...]
    matched_negative: Tuple[str, ...]
    category_scores: Dict[str, float]


@dataclass(frozen=True)
class LivePaperCandidate:
    arxiv_id: str
    title: str
    summary: str
    light: str  # "GREEN", "YELLOW", "RED"
    score: float
    sources: Tuple[str, ...] = ()
    published: str = ""
    upvotes: int = 0
    matched_positive: Tuple[str, ...] = ()
    matched_negative: Tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchmarkResult:
    passed: bool
    reason: str
    plugin_time_s: float
    baseline_time_s: float
    latency_ratio: float
    max_abs_diff: float


def normalize_arxiv_id(raw_id: str) -> str:
    """Normalize arXiv URLs, versioned IDs, or arXiv: prefixes to canonical base ID."""
    text = (raw_id or "").strip()
    if not text:
        return ""
    m = _ARXIV_ID_RE.search(text)
    if m:
        return m.group(1)
    m_old = _OLD_ARXIV_ID_RE.search(text)
    if m_old:
        return m_old.group(1).lower()
    cleaned = text.rsplit("/", 1)[-1]
    cleaned = re.sub(r"^arxiv:", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\.pdf$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"v\d+$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def score_paper(title: str, summary: str) -> PaperScore:
    """Score a paper for plug-and-play compatibility and classify as GREEN/YELLOW/RED."""
    title_text = title or ""
    body_text = f"{title_text} {summary or ''}"

    matched_pos: List[str] = []
    matched_neg: List[str] = []
    category_scores: Dict[str, float] = {}
    total_pos = 0.0
    total_neg = 0.0

    for category, rules in _COMPILED_POSITIVE.items():
        cat_score = 0.0
        for phrase, weight, pattern in rules:
            if pattern.search(body_text):
                matched_pos.append(phrase)
                bonus = 1.0 if pattern.search(title_text) else 0.0
                cat_score += weight + bonus
        if cat_score > 0.0:
            category_scores[category] = round(cat_score, 3)
            total_pos += cat_score

    for phrase, penalty, pattern in _COMPILED_NEGATIVE:
        if pattern.search(body_text):
            matched_neg.append(phrase)
            extra = -1.0 if pattern.search(title_text) else 0.0
            total_neg += penalty + extra

    total_score = round(total_pos + total_neg, 3)

    if total_score <= -2.0 or (total_neg <= -5.0 and total_score < 2.0):
        light = "RED"
    elif total_score >= 3.0 and total_neg > -5.0:
        light = "GREEN"
    else:
        light = "YELLOW"

    return PaperScore(
        score=total_score,
        light=light,
        matched_positive=tuple(dict.fromkeys(matched_pos)),
        matched_negative=tuple(dict.fromkeys(matched_neg)),
        category_scores=category_scores,
    )


def _http_get_bytes(url: str, timeout_s: int = 10) -> bytes:
    """Perform an HTTP GET with the mandatory Google-Agent User-Agent header."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def parse_arxiv_atom_xml(xml_bytes: bytes) -> List[LivePaperCandidate]:
    """Parse arXiv Atom XML into scored LivePaperCandidate items."""
    root = ET.fromstring(xml_bytes)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    papers: List[LivePaperCandidate] = []
    for entry in root.findall("a:entry", ns):
        raw_id = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
        arxiv_id = normalize_arxiv_id(raw_id)
        if not arxiv_id:
            continue
        title = " ".join((entry.findtext("a:title", default="", namespaces=ns) or "").split())
        summary = " ".join((entry.findtext("a:summary", default="", namespaces=ns) or "").split())
        published = (entry.findtext("a:published", default="", namespaces=ns) or "").strip()
        scored = score_paper(title, summary)
        papers.append(
            LivePaperCandidate(
                arxiv_id=arxiv_id,
                title=title,
                summary=summary,
                light=scored.light,
                score=scored.score,
                sources=("arxiv",),
                published=published,
                upvotes=0,
                matched_positive=scored.matched_positive,
                matched_negative=scored.matched_negative,
            )
        )
    return papers


def fetch_arxiv_papers(
    query: str = "cat:cs.LG+AND+(merging+OR+training-free+OR+weight-space+OR+routing+OR+kv+OR+jepa)",
    max_results: int = 12,
    timeout_s: int = 10,
) -> List[LivePaperCandidate]:
    """Fetch recent arXiv abstracts safely; returns empty list if offline."""
    url = (
        f"{ARXIV_API_URL}?"
        f"search_query={query}&sortBy=submittedDate&sortOrder=descending&max_results={max_results}"
    )
    try:
        xml_bytes = _http_get_bytes(url, timeout_s=timeout_s)
        return parse_arxiv_atom_xml(xml_bytes)
    except Exception:
        return []


def parse_hf_daily_papers_json(payload: Any, limit: Optional[int] = None) -> List[LivePaperCandidate]:
    """Parse Hugging Face Daily Papers JSON API payload into scored candidates."""
    if not isinstance(payload, list):
        return []

    papers: List[LivePaperCandidate] = []
    items = payload[:limit] if limit is not None else payload
    for item in items:
        if not isinstance(item, dict):
            continue
        inner = item.get("paper") if isinstance(item.get("paper"), dict) else item
        raw_id = str(inner.get("id") or item.get("id") or "")
        arxiv_id = normalize_arxiv_id(raw_id)
        if not arxiv_id:
            continue
        title = " ".join(str(inner.get("title") or item.get("title") or "").split())
        summary = " ".join(str(inner.get("summary") or item.get("summary") or "").split())
        published = str(inner.get("publishedAt") or item.get("publishedAt") or "").strip()
        try:
            upvotes = int(inner.get("upvotes", item.get("upvotes", 0)) or 0)
        except (TypeError, ValueError):
            upvotes = 0

        scored = score_paper(title, summary)
        papers.append(
            LivePaperCandidate(
                arxiv_id=arxiv_id,
                title=title,
                summary=summary,
                light=scored.light,
                score=scored.score,
                sources=("huggingface",),
                published=published,
                upvotes=upvotes,
                matched_positive=scored.matched_positive,
                matched_negative=scored.matched_negative,
            )
        )
    return papers


def fetch_hf_daily_papers(
    limit: int = 20,
    timeout_s: int = 10,
) -> List[LivePaperCandidate]:
    """Fetch Hugging Face Daily Papers JSON safely; returns empty list if offline."""
    try:
        raw = _http_get_bytes(HF_DAILY_PAPERS_URL, timeout_s=timeout_s)
        payload = json.loads(raw.decode("utf-8"))
        return parse_hf_daily_papers_json(payload, limit=limit)
    except Exception:
        return []


def deduplicate_papers(papers: Iterable[LivePaperCandidate]) -> List[LivePaperCandidate]:
    """Deduplicate papers by normalized arXiv ID, merging source metadata and ranking."""
    merged: Dict[str, LivePaperCandidate] = {}
    for paper in papers:
        key = normalize_arxiv_id(paper.arxiv_id)
        if not key:
            continue
        existing = merged.get(key)
        if existing is None:
            merged[key] = LivePaperCandidate(
                arxiv_id=key,
                title=paper.title,
                summary=paper.summary,
                light=paper.light,
                score=paper.score,
                sources=tuple(dict.fromkeys(paper.sources)),
                published=paper.published,
                upvotes=paper.upvotes,
                matched_positive=paper.matched_positive,
                matched_negative=paper.matched_negative,
            )
            continue

        title = existing.title if len(existing.title) >= len(paper.title) else paper.title
        summary = existing.summary if len(existing.summary) >= len(paper.summary) else paper.summary
        published = existing.published or paper.published
        upvotes = max(existing.upvotes, paper.upvotes)
        sources = tuple(dict.fromkeys((*existing.sources, *paper.sources)))
        scored = score_paper(title, summary)
        merged[key] = LivePaperCandidate(
            arxiv_id=key,
            title=title,
            summary=summary,
            light=scored.light,
            score=scored.score,
            sources=sources,
            published=published,
            upvotes=upvotes,
            matched_positive=scored.matched_positive,
            matched_negative=scored.matched_negative,
        )

    return sorted(
        merged.values(),
        key=lambda p: (_LIGHT_ORDER.get(p.light, 9), -p.score, -p.upvotes, p.arxiv_id),
    )


def fetch_live_papers(
    arxiv_query: str = "cat:cs.LG+AND+(merging+OR+training-free+OR+weight-space+OR+routing+OR+kv+OR+jepa)",
    max_arxiv: int = 12,
    max_hf: int = 20,
    timeout_s: int = 10,
) -> List[LivePaperCandidate]:
    """Fetch recent papers from both arXiv and HF Daily Papers, deduplicated by arXiv ID."""
    arxiv_items = fetch_arxiv_papers(query=arxiv_query, max_results=max_arxiv, timeout_s=timeout_s)
    hf_items = fetch_hf_daily_papers(limit=max_hf, timeout_s=timeout_s)
    return deduplicate_papers([*arxiv_items, *hf_items])


def validate_plugin_ast(code: str) -> Tuple[bool, List[str]]:
    """Strictly validate plugin source AST for pure tensor math safety.

    Blocks forbidden imports, non-allowlisted imports, dangerous builtins/dunders,
    and any reference to `judge`. Only pure tensor math modules (`numpy`, `math`, `jax`)
    plus `__future__`/`typing` annotations are permitted.
    """
    violations: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name or ""
                root = mod.split(".")[0]
                if "judge" in mod.lower() or (alias.asname and "judge" in alias.asname.lower()):
                    violations.append(f"Forbidden reference to 'judge' in import '{mod}'")
                if root in FORBIDDEN_IMPORTS:
                    violations.append(f"Forbidden import: '{mod}'")
                elif root not in ALLOWED_IMPORT_ROOTS:
                    violations.append(
                        f"Disallowed import: '{mod}' (only numpy, math, jax allowed)"
                    )

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level and node.level > 0:
                violations.append("Disallowed relative import")
            root = mod.split(".")[0] if mod else ""
            if "judge" in mod.lower():
                violations.append(f"Forbidden reference to 'judge' in import from '{mod}'")
            if root in FORBIDDEN_IMPORTS:
                violations.append(f"Forbidden import: '{mod}'")
            elif root and root not in ALLOWED_IMPORT_ROOTS:
                violations.append(
                    f"Disallowed import: '{mod}' (only numpy, math, jax allowed)"
                )
            for alias in node.names:
                name = alias.name or ""
                if "judge" in name.lower() or (alias.asname and "judge" in alias.asname.lower()):
                    violations.append(f"Forbidden reference to 'judge' in import symbol '{name}'")
                if name in FORBIDDEN_CALLS:
                    violations.append(f"Forbidden imported symbol: '{name}'")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(f"Forbidden call: '{node.func.id}()'")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                violations.append(f"Forbidden call: '.{node.func.attr}()'")

        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CALLS:
                violations.append(f"Forbidden builtin reference: '{node.id}'")
            if node.id in FORBIDDEN_DUNDERS:
                violations.append(f"Forbidden dunder reference: '{node.id}'")
            if "judge" in node.id.lower():
                violations.append(f"Forbidden reference to 'judge' in identifier '{node.id}'")

        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDERS:
                violations.append(f"Forbidden dunder attribute access: '.{node.attr}'")
            if "judge" in node.attr.lower():
                violations.append(f"Forbidden reference to 'judge' in attribute '.{node.attr}'")

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if "judge" in node.name.lower():
                violations.append(f"Forbidden reference to 'judge' in definition '{node.name}'")

        elif isinstance(node, ast.arg):
            if "judge" in node.arg.lower():
                violations.append(f"Forbidden reference to 'judge' in argument '{node.arg}'")

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "judge" in node.value.lower():
                violations.append("Forbidden reference to 'judge' in string literal")

    deduped = list(dict.fromkeys(violations))
    return len(deduped) == 0, deduped


def sandboxed_plugin_benchmark(
    plugin_path: Union[str, pathlib.Path],
    max_latency_ratio: float = 3.0,
    timeout_s: float = 10.0,
) -> BenchmarkResult:
    """Run a plugin in an isolated subprocess and verify correctness, non-triviality, and latency.

    Checks:
      1. Module imports cleanly and defines callable `apply_weights(weights, config)`.
      2. Returns a dict with exact key preservation and exact NumPy shape preservation.
      3. All output tensor elements are finite (no NaN or Inf).
      4. Transformation is non-trivial (max abs diff > 1e-8 vs input snapshot).
      5. Median latency ratio vs baseline dict-of-array copy is `< max_latency_ratio`.
    """
    path = pathlib.Path(plugin_path)
    if not path.exists():
        return BenchmarkResult(
            passed=False,
            reason=f"Plugin file not found: {path}",
            plugin_time_s=0.0,
            baseline_time_s=0.0,
            latency_ratio=float("inf"),
            max_abs_diff=0.0,
        )

    harness = textwrap.dedent(
        f"""
        import importlib.util
        import json
        import statistics
        import time
        import numpy as np

        def _fail(reason, p_t=0.0, b_t=0.0, ratio=float("inf"), diff=0.0):
            print(json.dumps({{
                "ok": False,
                "reason": reason,
                "plugin_time_s": p_t,
                "baseline_time_s": b_t,
                "latency_ratio": ratio if np.isfinite(ratio) else -1.0,
                "max_abs_diff": diff,
            }}))
            raise SystemExit(0)

        try:
            spec = importlib.util.spec_from_file_location("live_scout_plugin", {str(path)!r})
            if spec is None or spec.loader is None:
                _fail("Failed to create module spec")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        except Exception as exc:
            _fail(f"Import/exec error: {{type(exc).__name__}}: {{exc}}")

        fn = getattr(mod, "apply_weights", None)
        if not callable(fn):
            _fail("Plugin must define callable apply_weights(weights, config)")

        rng = np.random.default_rng(0)
        orig = {{
            f"layer_{{i}}.weight": rng.normal(0.0, 0.1, (256, 256)).astype(np.float32)
            for i in range(4)
        }}
        orig["layer_0.bias"] = rng.normal(0.0, 0.05, (256,)).astype(np.float32)
        cfg = {{"strength": 0.1}}

        try:
            inp = {{k: v.copy() for k, v in orig.items()}}
            out = fn(inp, cfg)
        except Exception as exc:
            _fail(f"Execution error: {{type(exc).__name__}}: {{exc}}")

        if not isinstance(out, dict):
            _fail(f"Output must be dict, got {{type(out).__name__}}")
        if set(out.keys()) != set(orig.keys()):
            _fail("Keys mismatch between input and output weights")

        max_diff = 0.0
        for k, ref in orig.items():
            val = out[k]
            if not isinstance(val, np.ndarray):
                _fail(f"Output for '{{k}}' is not a numpy.ndarray")
            if val.shape != ref.shape:
                _fail(f"Shape mismatch on '{{k}}': expected {{ref.shape}}, got {{val.shape}}")
            if not np.all(np.isfinite(val)):
                _fail(f"Non-finite values (NaN/Inf) detected on '{{k}}'")
            diff = float(np.max(np.abs(val.astype(np.float64) - ref.astype(np.float64))))
            if diff > max_diff:
                max_diff = diff

        if max_diff <= 1e-8:
            _fail("Trivial transformation: output is identical to input", diff=max_diff)

        # Warmup
        for _ in range(2):
            _ = {{k: v.copy() for k, v in orig.items()}}
            _ = fn(orig, cfg)

        n_runs = 9
        base_times = []
        plug_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = {{k: v.copy() for k, v in orig.items()}}
            base_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            _ = fn(orig, cfg)
            plug_times.append(time.perf_counter() - t0)

        b_med = max(statistics.median(base_times), 1e-9)
        p_med = statistics.median(plug_times)
        ratio = p_med / b_med
        print(json.dumps({{
            "ok": True,
            "reason": "PASS",
            "plugin_time_s": p_med,
            "baseline_time_s": b_med,
            "latency_ratio": ratio,
            "max_abs_diff": max_diff,
        }}))
        """
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-c", harness],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return BenchmarkResult(
            passed=False,
            reason=f"Timed out after {timeout_s}s",
            plugin_time_s=timeout_s,
            baseline_time_s=0.0,
            latency_ratio=float("inf"),
            max_abs_diff=0.0,
        )

    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if proc.returncode != 0 or not lines:
        err = (proc.stderr or proc.stdout or "Unknown subprocess failure").strip()[:400]
        return BenchmarkResult(
            passed=False,
            reason=err,
            plugin_time_s=0.0,
            baseline_time_s=0.0,
            latency_ratio=float("inf"),
            max_abs_diff=0.0,
        )

    try:
        data = json.loads(lines[-1])
    except json.JSONDecodeError:
        err = (proc.stderr or proc.stdout or "Malformed benchmark output").strip()[:400]
        return BenchmarkResult(
            passed=False,
            reason=err,
            plugin_time_s=0.0,
            baseline_time_s=0.0,
            latency_ratio=float("inf"),
            max_abs_diff=0.0,
        )

    p_t = float(data.get("plugin_time_s", 0.0))
    b_t = float(data.get("baseline_time_s", 0.0))
    raw_ratio = float(data.get("latency_ratio", -1.0))
    ratio = float("inf") if raw_ratio < 0.0 else raw_ratio
    diff = float(data.get("max_abs_diff", 0.0))

    if not data.get("ok"):
        return BenchmarkResult(
            passed=False,
            reason=str(data.get("reason", "Benchmark failed")),
            plugin_time_s=p_t,
            baseline_time_s=b_t,
            latency_ratio=ratio,
            max_abs_diff=diff,
        )

    if not (ratio < max_latency_ratio):
        return BenchmarkResult(
            passed=False,
            reason=f"Latency ratio {ratio:.2f}x >= max allowed {max_latency_ratio:.2f}x",
            plugin_time_s=p_t,
            baseline_time_s=b_t,
            latency_ratio=ratio,
            max_abs_diff=diff,
        )

    return BenchmarkResult(
        passed=True,
        reason="PASS",
        plugin_time_s=p_t,
        baseline_time_s=b_t,
        latency_ratio=ratio,
        max_abs_diff=diff,
    )


class LivePaperScout:
    """Production Paper Scout: fetches, scores, AST-validates, and benchmarks plugins."""

    def __init__(
        self,
        plugins_dir: Union[str, pathlib.Path],
        api_router: Optional[KaggleAPIRouter] = None,
        max_latency_ratio: float = 3.0,
    ):
        self.plugins_dir = pathlib.Path(plugins_dir)
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        self.api_router = api_router
        self.max_latency_ratio = max_latency_ratio

    def scout_and_compile(
        self,
        papers: Optional[Sequence[LivePaperCandidate]] = None,
        max_plugins: int = 3,
    ) -> List[Dict[str, Any]]:
        candidates = (
            deduplicate_papers(papers) if papers is not None else fetch_live_papers()
        )
        green = [p for p in candidates if p.light == "GREEN"][:max_plugins]
        admitted: List[Dict[str, Any]] = []

        for idx, paper in enumerate(green):
            code = self._synthesize_plugin_code(paper)
            ast_ok, violations = validate_plugin_ast(code)
            if not ast_ok:
                continue

            safe_id = re.sub(r"[^a-zA-Z0-9_]", "_", paper.arxiv_id)
            plugin_file = self.plugins_dir / f"live_plugin_{idx}_{safe_id}.py"
            plugin_file.write_text(code, encoding="utf-8")

            bench = sandboxed_plugin_benchmark(
                plugin_file, max_latency_ratio=self.max_latency_ratio
            )
            if bench.passed:
                admitted.append(
                    {
                        "arxiv_id": paper.arxiv_id,
                        "title": paper.title,
                        "score": paper.score,
                        "sources": list(paper.sources),
                        "plugin_path": str(plugin_file),
                        "latency_ratio": round(bench.latency_ratio, 3),
                        "max_abs_diff": bench.max_abs_diff,
                    }
                )
            else:
                plugin_file.unlink(missing_ok=True)
        return admitted

    def _synthesize_plugin_code(self, paper: LivePaperCandidate) -> str:
        if self.api_router is not None:
            prompt = (
                "Write a self-contained Python module defining "
                "`apply_weights(weights: dict[str, np.ndarray], config: dict) -> dict[str, np.ndarray]` "
                "implementing a fast, zero-gradient weight-space transform inspired by this paper.\n"
                f"Title: {paper.title}\nAbstract: {paper.summary[:800]}\n"
                "Rules: ONLY import numpy, math, or jax. No OS/file/network/eval/exec calls. "
                "Return ONLY valid Python code."
            )
            generated = self.api_router.prompt(prompt, tier="heavy", estimated_cost_usd=0.25)
            if generated and "def apply_weights" in generated:
                cleaned = generated.strip()
                if cleaned.startswith("```"):
                    lines = cleaned.splitlines()
                    cleaned = "\n".join(
                        lines[1:-1] if lines and lines[-1].startswith("```") else lines[1:]
                    )
                return cleaned

        # Fast, pure-NumPy fallback weight-space damping plugin.
        return textwrap.dedent(
            f'''"""Auto-compiled weight-space damping plugin for {paper.arxiv_id}."""
import numpy as np


def apply_weights(weights, config):
    strength = float(config.get("strength", 0.05))
    alpha = np.float32(max(0.001, min(0.25, strength)))
    scale = np.float32(1.0) - alpha
    out = {{}}
    for k, w in weights.items():
        if w.ndim >= 2:
            out[k] = (w * scale).astype(w.dtype, copy=False)
        else:
            out[k] = (w * (np.float32(1.0) - np.float32(0.5) * alpha)).astype(
                w.dtype, copy=False
            )
    return out
'''
        )
