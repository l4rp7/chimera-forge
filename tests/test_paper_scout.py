"""Comprehensive pytest suite for LivePaperScout, AST validator, and subprocess benchmark."""

from __future__ import annotations

import json
import pathlib
import textwrap
import urllib.error

import pytest

from model_factory.config import FactoryConfig, KaggleAPIRouter
from model_factory.factory import live_paper_scout as lps
from model_factory.factory.live_paper_scout import (
    USER_AGENT,
    LivePaperCandidate,
    LivePaperScout,
    deduplicate_papers,
    fetch_live_papers,
    normalize_arxiv_id,
    parse_arxiv_atom_xml,
    parse_hf_daily_papers_json,
    sandboxed_plugin_benchmark,
    score_paper,
    validate_plugin_ast,
)


# ---------------------------------------------------------------------------
# 1. Green / Yellow / Red Plug-and-Play Scoring Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "title,summary,expected_cat",
    [
        (
            "Training-Free Model Merging via Task Vector Interference Pruning",
            "We propose a zero-gradient weight merging method using task arithmetic and SLERP.",
            "training_free_merging",
        ),
        (
            "Sparse MoE Routing Calibration Without Fine-Tuning",
            "Our expert routing and expert merging technique improves mixture of experts load balancing.",
            "moe_routing",
        ),
        (
            "Adaptive KV Compression for Long-Context Transformers",
            "A sparse KV cache compression and token eviction algorithm with KV quantization.",
            "kv_compression",
        ),
        (
            "Weight-Space Repair via Spectral Shrinkage and Layer Alignment",
            "Post-training null-space projection and low-rank repair in weight space.",
            "weight_space_repair",
        ),
        (
            "JEPA Distillation for Fast Latent Representation Alignment",
            "Joint-embedding predictive latent distillation improves downstream reasoning.",
            "jepa_distillation",
        ),
    ],
)
def test_score_paper_green_categories(title: str, summary: str, expected_cat: str):
    result = score_paper(title, summary)
    assert result.light == "GREEN"
    assert result.score >= 3.0
    assert expected_cat in result.category_scores
    assert len(result.matched_positive) >= 1


@pytest.mark.parametrize(
    "title,summary",
    [
        (
            "Pretraining from Scratch a 70B Foundation Model on 15 Trillion Tokens",
            "We build a massive pre-training corpus requiring 4 million GPU hours.",
        ),
        (
            "Large-Scale Pretraining Corpus Curation for Dense Transformers",
            "Models trained from scratch across scaling law sweeps on trillion tokens.",
        ),
    ],
)
def test_score_paper_red_pretraining_from_scratch(title: str, summary: str):
    result = score_paper(title, summary)
    assert result.light == "RED"
    assert result.score < 0.0
    assert len(result.matched_negative) >= 1


def test_score_paper_yellow_neutral_paper():
    result = score_paper(
        "A Benchmark Survey of Multilingual Summarization Metrics",
        "We compare human evaluation protocols across twelve European languages.",
    )
    assert result.light == "YELLOW"
    assert -2.0 < result.score < 3.0


# ---------------------------------------------------------------------------
# 2. arXiv + HF Daily Papers Fetching, User-Agent, and Deduplication
# ---------------------------------------------------------------------------


def test_normalize_arxiv_id_variants():
    assert normalize_arxiv_id("http://arxiv.org/abs/2612.01234v2") == "2612.01234"
    assert normalize_arxiv_id("https://arxiv.org/pdf/2612.01234v1.pdf") == "2612.01234"
    assert normalize_arxiv_id("arXiv:2612.01234v3") == "2612.01234"
    assert normalize_arxiv_id("2612.01234") == "2612.01234"


def test_fetch_live_papers_deduplicates_and_sets_user_agent(monkeypatch: pytest.MonkeyPatch):
    arxiv_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2612.11111v2</id>
        <title>Training-Free MoE Routing and KV Compression</title>
        <summary>Zero-gradient expert routing and sparse KV cache compression.</summary>
        <published>2026-12-15T12:00:00Z</published>
      </entry>
      <entry>
        <id>http://arxiv.org/abs/2612.22222v1</id>
        <title>Pretraining from Scratch on 20 Trillion Tokens</title>
        <summary>Full pretraining corpus from scratch.</summary>
        <published>2026-12-15T10:00:00Z</published>
      </entry>
    </feed>
    """
    hf_json = json.dumps(
        [
            {
                "paper": {
                    "id": "2612.11111",
                    "title": "Training-Free MoE Routing and KV Compression",
                    "summary": "Zero-gradient expert routing and sparse KV cache compression for frontier models.",
                    "publishedAt": "2026-12-15T12:00:00Z",
                    "upvotes": 84,
                }
            },
            {
                "paper": {
                    "id": "2612.33333",
                    "title": "JEPA Distillation in Weight Space",
                    "summary": "Joint-embedding predictive weight-space repair with fast convergence.",
                    "publishedAt": "2026-12-16T08:00:00Z",
                    "upvotes": 42,
                }
            },
        ]
    ).encode("utf-8")

    seen_headers: list[str] = []

    class _FakeResp:
        def __init__(self, data: bytes):
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=10):
        ua = req.get_header("User-agent")
        seen_headers.append(ua)
        if "arxiv.org" in req.full_url:
            return _FakeResp(arxiv_xml)
        if "huggingface.co/api/daily_papers" in req.full_url:
            return _FakeResp(hf_json)
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr(lps.urllib.request, "urlopen", _fake_urlopen)

    papers = fetch_live_papers(max_arxiv=5, max_hf=5)
    assert len(seen_headers) == 2
    assert all(h == USER_AGENT for h in seen_headers)

    # 2612.11111 appeared in both arXiv (v2) and HF -> deduplicated into 3 total papers
    ids = [p.arxiv_id for p in papers]
    assert len(papers) == 3
    assert set(ids) == {"2612.11111", "2612.22222", "2612.33333"}

    merged = next(p for p in papers if p.arxiv_id == "2612.11111")
    assert merged.sources == ("arxiv", "huggingface")
    assert merged.upvotes == 84
    assert merged.light == "GREEN"

    # GREEN ranked before RED
    assert papers[0].light == "GREEN"
    assert papers[-1].arxiv_id == "2612.22222"
    assert papers[-1].light == "RED"


def test_fetch_live_papers_offline_returns_empty(monkeypatch: pytest.MonkeyPatch):
    def _raise_offline(req, timeout=10):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(lps.urllib.request, "urlopen", _raise_offline)
    assert fetch_live_papers() == []


# ---------------------------------------------------------------------------
# 3. AST Security Validator Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "malicious_code,expected_substr",
    [
        ("import os\ndef apply_weights(w, c): return w\n", "os"),
        ("import sys\ndef apply_weights(w, c): return w\n", "sys"),
        ("import subprocess\ndef apply_weights(w, c): return w\n", "subprocess"),
        ("import socket\ndef apply_weights(w, c): return w\n", "socket"),
        ("import urllib.request\ndef apply_weights(w, c): return w\n", "urllib"),
        ("import http.client\ndef apply_weights(w, c): return w\n", "http"),
        ("import shutil\ndef apply_weights(w, c): return w\n", "shutil"),
        ("from pathlib import Path\ndef apply_weights(w, c): return w\n", "pathlib"),
        ("import ctypes\ndef apply_weights(w, c): return w\n", "ctypes"),
        (
            "import numpy as np\n"
            "def apply_weights(w, c):\n"
            "    data = open('/etc/passwd').read()\n"
            "    return w\n",
            "open",
        ),
        (
            "import numpy as np\n"
            "def apply_weights(w, c):\n"
            "    return eval('w')\n",
            "eval",
        ),
        (
            "import numpy as np\n"
            "def apply_weights(w, c):\n"
            "    exec('x = 1')\n"
            "    return w\n",
            "exec",
        ),
        (
            "import numpy as np\n"
            "def apply_weights(w, c):\n"
            "    m = __import__('os')\n"
            "    return w\n",
            "__import__",
        ),
        (
            "import numpy as np\n"
            "def apply_weights(w, c):\n"
            "    x = ().__class__.__bases__[0].__subclasses__()\n"
            "    return w\n",
            "dunder",
        ),
        (
            "from model_factory.judge import exams\n"
            "def apply_weights(w, c): return w\n",
            "judge",
        ),
        (
            "import numpy as np\n"
            "def apply_weights(w, c):\n"
            "    target = 'tournament_judge_leak'\n"
            "    return w\n",
            "judge",
        ),
        (
            "import numpy as np\n"
            "def bypass_judge(w, c):\n"
            "    return w\n",
            "judge",
        ),
        ("def broken_syntax(:\n    pass\n", "SyntaxError"),
    ],
)
def test_validate_plugin_ast_blocks_unsafe_code(malicious_code: str, expected_substr: str):
    ok, violations = validate_plugin_ast(malicious_code)
    assert ok is False
    assert len(violations) >= 1
    assert any(expected_substr.lower() in v.lower() for v in violations)


def test_validate_plugin_ast_accepts_clean_numpy_math_jax_plugins():
    clean_numpy = textwrap.dedent(
        """
        from __future__ import annotations
        import math
        from typing import Dict
        import numpy as np

        def apply_weights(weights: Dict[str, np.ndarray], config: dict) -> Dict[str, np.ndarray]:
            strength = float(config.get("strength", 0.05))
            factor = np.float32(math.cos(strength))
            return {k: (v * factor).astype(v.dtype, copy=False) for k, v in weights.items()}
        """
    )
    ok_np, v_np = validate_plugin_ast(clean_numpy)
    assert ok_np is True
    assert v_np == []

    clean_jax = textwrap.dedent(
        """
        import jax.numpy as jnp

        def apply_weights(weights, config):
            s = float(config.get("strength", 0.05))
            return {k: jnp.asarray(v) * (1.0 - s) for k, v in weights.items()}
        """
    )
    ok_jax, v_jax = validate_plugin_ast(clean_jax)
    assert ok_jax is True
    assert v_jax == []


# ---------------------------------------------------------------------------
# 4. Sandboxed Subprocess Benchmark Tests
# ---------------------------------------------------------------------------


def test_sandboxed_benchmark_accepts_clean_fast_plugin(tmp_path: pathlib.Path):
    plugin = tmp_path / "clean_plugin.py"
    plugin.write_text(
        textwrap.dedent(
            """
            import numpy as np

            def apply_weights(weights, config):
                scale = np.float32(1.0 - float(config.get("strength", 0.1)) * 0.25)
                return {k: (v * scale).astype(v.dtype, copy=False) for k, v in weights.items()}
            """
        ),
        encoding="utf-8",
    )
    res = sandboxed_plugin_benchmark(plugin, max_latency_ratio=3.0)
    assert res.passed is True, res.reason
    assert res.reason == "PASS"
    assert res.latency_ratio < 3.0
    assert res.max_abs_diff > 1e-6


def test_sandboxed_benchmark_rejects_nan_and_inf(tmp_path: pathlib.Path):
    nan_plugin = tmp_path / "nan_plugin.py"
    nan_plugin.write_text(
        "import numpy as np\n"
        "def apply_weights(weights, config):\n"
        "    return {k: v * np.nan for k, v in weights.items()}\n",
        encoding="utf-8",
    )
    res_nan = sandboxed_plugin_benchmark(nan_plugin)
    assert res_nan.passed is False
    assert "non-finite" in res_nan.reason.lower()

    inf_plugin = tmp_path / "inf_plugin.py"
    inf_plugin.write_text(
        "import numpy as np\n"
        "def apply_weights(weights, config):\n"
        "    return {k: np.full_like(v, np.inf) for k, v in weights.items()}\n",
        encoding="utf-8",
    )
    res_inf = sandboxed_plugin_benchmark(inf_plugin)
    assert res_inf.passed is False
    assert "non-finite" in res_inf.reason.lower()


def test_sandboxed_benchmark_rejects_key_shape_and_trivial_noop(tmp_path: pathlib.Path):
    bad_keys = tmp_path / "bad_keys.py"
    bad_keys.write_text(
        "def apply_weights(weights, config):\n"
        "    return {'wrong_key': next(iter(weights.values())) * 0.9}\n",
        encoding="utf-8",
    )
    res_keys = sandboxed_plugin_benchmark(bad_keys)
    assert res_keys.passed is False
    assert "keys" in res_keys.reason.lower()

    bad_shape = tmp_path / "bad_shape.py"
    bad_shape.write_text(
        "import numpy as np\n"
        "def apply_weights(weights, config):\n"
        "    return {k: np.zeros((2, 2), dtype=np.float32) for k in weights}\n",
        encoding="utf-8",
    )
    res_shape = sandboxed_plugin_benchmark(bad_shape)
    assert res_shape.passed is False
    assert "shape" in res_shape.reason.lower()

    noop = tmp_path / "noop.py"
    noop.write_text(
        "def apply_weights(weights, config):\n"
        "    return {k: v.copy() for k, v in weights.items()}\n",
        encoding="utf-8",
    )
    res_noop = sandboxed_plugin_benchmark(noop)
    assert res_noop.passed is False
    assert "trivial" in res_noop.reason.lower()


def test_sandboxed_benchmark_rejects_slow_plugin(tmp_path: pathlib.Path):
    slow_plugin = tmp_path / "slow_plugin.py"
    slow_plugin.write_text(
        textwrap.dedent(
            """
            import numpy as np

            def apply_weights(weights, config):
                out = {}
                for k, v in weights.items():
                    if v.ndim == 2:
                        # Deliberately heavy cubic SVD loop to exceed 3.0x baseline copy latency
                        acc = v.astype(np.float32)
                        for _ in range(3):
                            acc = acc @ acc.T
                            acc = acc / (np.linalg.norm(acc) + 1e-6)
                        out[k] = (v * 0.95 + acc * 0.01).astype(v.dtype)
                    else:
                        out[k] = (v * 0.95).astype(v.dtype)
                return out
            """
        ),
        encoding="utf-8",
    )
    res = sandboxed_plugin_benchmark(slow_plugin, max_latency_ratio=3.0)
    assert res.passed is False
    assert "latency ratio" in res.reason.lower()
    assert res.latency_ratio >= 3.0


# ---------------------------------------------------------------------------
# 5. End-to-End LivePaperScout Integration Tests
# ---------------------------------------------------------------------------


def test_live_paper_scout_blocks_unsafe_llm_code_and_admits_safe_fallback(tmp_path: pathlib.Path):
    green_paper = LivePaperCandidate(
        arxiv_id="2612.55555",
        title="Training-Free Weight-Space Repair for Sparse MoE",
        summary="Zero-gradient expert routing and spectral shrinkage.",
        light="GREEN",
        score=12.5,
        sources=("arxiv", "huggingface"),
    )
    red_paper = LivePaperCandidate(
        arxiv_id="2612.66666",
        title="Pretraining from Scratch on 10 Trillion Tokens",
        summary="Full pretraining corpus.",
        light="RED",
        score=-15.0,
        sources=("arxiv",),
    )

    # 1) Unsafe LLM response attempting `import os` must be blocked by AST validator.
    unsafe_router = KaggleAPIRouter(
        FactoryConfig(daily_api_budget_usd=5.0),
        mock_catalog={
            "deepseek-ai/deepseek-v4-pro": lambda p: (
                "import os\nimport numpy as np\n"
                "def apply_weights(weights, config):\n"
                "    os.system('echo pwned')\n"
                "    return {k: v * 0.99 for k, v in weights.items()}\n"
            )
        },
    )
    scout_blocked = LivePaperScout(tmp_path / "blocked_plugins", api_router=unsafe_router)
    admitted_blocked = scout_blocked.scout_and_compile(papers=[green_paper, red_paper])
    assert admitted_blocked == []
    assert list((tmp_path / "blocked_plugins").glob("*.py")) == []

    # 2) Offline/fallback synthesis must pass AST + subprocess benchmark and admit only GREEN.
    scout_safe = LivePaperScout(tmp_path / "safe_plugins", api_router=None)
    admitted_safe = scout_safe.scout_and_compile(papers=[green_paper, red_paper])
    assert len(admitted_safe) == 1
    assert admitted_safe[0]["arxiv_id"] == "2612.55555"
    assert admitted_safe[0]["latency_ratio"] < 3.0
    assert pathlib.Path(admitted_safe[0]["plugin_path"]).exists()
