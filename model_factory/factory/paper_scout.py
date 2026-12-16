"""Paper Scout: fetches recent plug-and-play AI papers and sandboxes auto-coded plugins."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import textwrap
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from model_factory.config import KaggleAPIRouter

USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"

GREEN_KEYWORDS = (
    "training-free",
    "zero-gradient",
    "model merging",
    "task vector",
    "kv cache",
    "test-time",
    "weight-space",
    "layer pruning",
    "expert routing",
    "lora merge",
)
RED_KEYWORDS = (
    "pretraining from scratch",
    "trillion tokens",
    "pre-training corpus",
)


@dataclass(frozen=True)
class PaperCandidate:
    arxiv_id: str
    title: str
    summary: str
    light: str  # "GREEN", "YELLOW", "RED"


def classify_paper_light(title: str, summary: str) -> str:
    """Fast heuristic Green/Yellow/Red filter for plug-and-play compatibility."""
    text = f"{title} {summary}".lower()
    if any(k in text for k in RED_KEYWORDS):
        return "RED"
    if any(k in text for k in GREEN_KEYWORDS):
        return "GREEN"
    return "YELLOW"


def fetch_recent_arxiv_papers(
    query: str = "cat:cs.LG+AND+(merging+OR+training-free+OR+weight-space+OR+routing)",
    max_results: int = 8,
    timeout_s: int = 10,
) -> List[PaperCandidate]:
    """Fetch recent arXiv abstracts safely; returns empty list if offline."""
    url = (
        "https://export.arxiv.org/api/query?"
        f"search_query={query}&sortBy=submittedDate&sortOrder=descending&max_results={max_results}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            xml_bytes = resp.read()
    except Exception:
        return []

    root = ET.fromstring(xml_bytes)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    papers: List[PaperCandidate] = []
    for entry in root.findall("a:entry", ns):
        raw_id = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
        arxiv_id = raw_id.rsplit("/", 1)[-1]
        title = " ".join((entry.findtext("a:title", default="", namespaces=ns) or "").split())
        summary = " ".join((entry.findtext("a:summary", default="", namespaces=ns) or "").split())
        papers.append(
            PaperCandidate(
                arxiv_id=arxiv_id,
                title=title,
                summary=summary,
                light=classify_paper_light(title, summary),
            )
        )
    return papers


def smoke_test_plugin_code(
    plugin_path: pathlib.Path,
    timeout_s: float = 5.0,
) -> Tuple[bool, str, float]:
    """Run an auto-generated plugin inside an isolated subprocess on dummy tensors.

    Rejects plugins that crash, time out, alter shapes, or produce NaN/Inf.
    """
    harness = textwrap.dedent(
        f"""
        import importlib.util, numpy as np
        spec = importlib.util.spec_from_file_location("scout_mod", {str(plugin_path)!r})
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert hasattr(mod, "apply_weights"), "Plugin must define apply_weights(weights, config)"
        rng = np.random.default_rng(0)
        dummy = {{"layer_0": rng.normal(0, 0.1, (16, 16)).astype(np.float32)}}
        out = mod.apply_weights(dummy, {{"strength": 0.5}})
        assert isinstance(out, dict) and set(out.keys()) == set(dummy.keys()), "Keys changed"
        for k, v in out.items():
            assert v.shape == dummy[k].shape, f"Shape mismatch on {{k}}"
            assert np.all(np.isfinite(v)), f"Non-finite values on {{k}}"
        print("OK")
        """
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", harness],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"Timed out after {timeout_s}s", timeout_s

    elapsed = time.perf_counter() - t0
    if proc.returncode != 0 or "OK" not in proc.stdout:
        msg = (proc.stderr or proc.stdout).strip()[:400]
        return False, msg or "Unknown plugin error", elapsed
    return True, "PASS", elapsed


class PaperScout:
    """Fetches Green-light papers, asks the API Brain to code plugins, and sandboxes them."""

    def __init__(self, plugins_dir: pathlib.Path, api_router: Optional[KaggleAPIRouter] = None):
        self.plugins_dir = plugins_dir
        self.api_router = api_router

    def scout_and_verify(self, papers: Optional[List[PaperCandidate]] = None) -> List[Dict[str, str]]:
        candidates = papers if papers is not None else fetch_recent_arxiv_papers()
        green = [p for p in candidates if p.light == "GREEN"][:2]
        admitted: List[Dict[str, str]] = []
        for idx, paper in enumerate(green):
            plugin_file = self.plugins_dir / f"scout_plugin_{idx}.py"
            code = self._synthesize_plugin_code(paper)
            plugin_file.write_text(code, encoding="utf-8")
            ok, reason, dt = smoke_test_plugin_code(plugin_file)
            if ok:
                admitted.append(
                    {
                        "arxiv_id": paper.arxiv_id,
                        "title": paper.title,
                        "plugin_path": str(plugin_file),
                        "smoke_time_s": f"{dt:.3f}",
                    }
                )
            else:
                plugin_file.unlink(missing_ok=True)
        return admitted

    def _synthesize_plugin_code(self, paper: PaperCandidate) -> str:
        if self.api_router is not None:
            prompt = (
                "Write a self-contained Python module defining "
                "`apply_weights(weights: dict[str, np.ndarray], config: dict) -> dict[str, np.ndarray]` "
                "implementing a safe, zero-gradient weight-space trick inspired by this paper:\n"
                f"Title: {paper.title}\nAbstract: {paper.summary[:800]}\n"
                "Return ONLY valid Python code using numpy."
            )
            generated = self.api_router.prompt(prompt, tier="heavy", estimated_cost_usd=0.25)
            if generated and "def apply_weights" in generated:
                cleaned = generated.strip()
                if cleaned.startswith("```"):
                    lines = cleaned.splitlines()
                    cleaned = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
                return cleaned

        # Safe fallback spectral-shrinkage plugin when offline / mock mode.
        return textwrap.dedent(
            f'''"""Auto-scouted spectral shrinkage plugin for {paper.arxiv_id}."""
import numpy as np


def apply_weights(weights, config):
    strength = float(config.get("strength", 0.05))
    out = {{}}
    for k, w in weights.items():
        if w.ndim == 2:
            u, s, vt = np.linalg.svd(w.astype(np.float32), full_matrices=False)
            cutoff = np.quantile(s, min(0.9, max(0.0, strength)))
            s_shrunk = np.where(s >= cutoff, s, s * (1.0 - 0.5 * strength))
            out[k] = ((u * s_shrunk) @ vt).astype(w.dtype)
        else:
            out[k] = w.copy()
    return out
'''
        )
