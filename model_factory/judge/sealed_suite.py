"""Rotating procedural + API-augmented OOD sealed exam suite and Judge integrity guard."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from model_factory.config import KaggleAPIRouter
from model_factory.judge.exams import ExamItem
from model_factory.judge.sandbox_exec import run_python_sandbox, verify_math_answer


class JudgeIntegrityGuard:
    """Computes and verifies SHA-256 digests over ALL `.py` files in `model_factory/judge/`."""

    def __init__(self, judge_dir: Optional[pathlib.Path] = None):
        self.judge_dir = pathlib.Path(judge_dir) if judge_dir is not None else pathlib.Path(__file__).resolve().parent
        self._baseline: Dict[str, str] = self.compute_hashes()

    def compute_hashes(self) -> Dict[str, str]:
        """Compute `{relative_posix_path: sha256_hex}` for every `.py` file in `judge_dir`."""
        hashes: Dict[str, str] = {}
        if not self.judge_dir.exists():
            return hashes
        for py_file in sorted(self.judge_dir.rglob("*.py")):
            if py_file.is_file():
                rel = py_file.relative_to(self.judge_dir).as_posix()
                hashes[rel] = hashlib.sha256(py_file.read_bytes()).hexdigest()
        return hashes

    @property
    def baseline_hashes(self) -> Dict[str, str]:
        return dict(self._baseline)

    def combined_digest(self, hashes: Optional[Dict[str, str]] = None) -> str:
        """Compute a single deterministic SHA-256 fingerprint across all tracked `.py` files."""
        table = self._baseline if hashes is None else hashes
        h = hashlib.sha256()
        for rel in sorted(table):
            h.update(f"{rel}:{table[rel]}\n".encode("utf-8"))
        return h.hexdigest()

    def snapshot(self) -> Dict[str, str]:
        """Refresh and lock the baseline SHA-256 snapshot."""
        self._baseline = self.compute_hashes()
        return dict(self._baseline)

    def verify(self, raise_on_tamper: bool = True) -> Tuple[bool, List[str]]:
        """Verify all `.py` files match the locked baseline; detect edits, additions, and deletions."""
        current = self.compute_hashes()
        diffs: List[str] = []

        all_paths = sorted(set(self._baseline.keys()) | set(current.keys()))
        for rel in all_paths:
            if rel not in self._baseline:
                diffs.append(f"ADDED: {rel}")
            elif rel not in current:
                diffs.append(f"DELETED: {rel}")
            elif current[rel] != self._baseline[rel]:
                diffs.append(f"MODIFIED: {rel}")

        if diffs and raise_on_tamper:
            raise RuntimeError(
                "SECURITY VIOLATION: Judge integrity check failed: " + "; ".join(diffs)
            )
        return (len(diffs) == 0), diffs


class SealedExamSuite:
    """Rotating procedural + API-augmented OOD exam generator across `coding`, `math`, and `logic`."""

    DOMAINS = ("coding", "math", "logic")

    def __init__(
        self,
        base_seed: int = 42,
        api_router: Optional[KaggleAPIRouter] = None,
        sandbox_timeout_s: float = 2.0,
        integrity_guard: Optional[JudgeIntegrityGuard] = None,
    ):
        self.base_seed = int(base_seed)
        self.api_router = api_router
        self.sandbox_timeout_s = float(sandbox_timeout_s)
        self.integrity_guard = integrity_guard or JudgeIntegrityGuard()
        self._run_counter = 0

    def rotated_seed(self, run_id: int) -> int:
        """Derive a deterministic 64-bit seed from `(base_seed, run_id)`."""
        digest = hashlib.sha256(f"{self.base_seed}:{run_id}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big")

    def _build_coding_item(self, rng: np.random.Generator, idx: int, run_id: int) -> ExamItem:
        template = idx % 3
        if template == 0:
            # Weighted sliding window sum with randomized weights
            w0 = int(rng.integers(1, 6))
            w1 = int(rng.integers(2, 8))
            w2 = int(rng.integers(1, 5))
            fn_name = f"weighted_window_{run_id}_{idx}"
            cases = []
            for _ in range(4):
                length = int(rng.integers(3, 8))
                arr = [int(x) for x in rng.integers(-9, 12, size=length)]
                expected = [w0 * arr[k] + w1 * arr[k + 1] + w2 * arr[k + 2] for k in range(length - 2)]
                cases.append((arr, expected))
            assertions = "\n".join(
                f"assert {fn_name}({arr!r}) == {exp!r}" for arr, exp in cases
            )
            ref_solution = (
                f"def {fn_name}(nums):\n"
                f"    return [{w0}*nums[i] + {w1}*nums[i+1] + {w2}*nums[i+2] for i in range(len(nums) - 2)]\n"
            )
            prompt = (
                f"Write a Python function `{fn_name}(nums: list[int]) -> list[int]` that returns "
                f"for every 3-element contiguous window `(a, b, c)` the value `{w0}*a + {w1}*b + {w2}*c`."
            )
        elif template == 1:
            # Modular polynomial evaluation at a list of points
            c2 = int(rng.integers(1, 7))
            c1 = int(rng.integers(-6, 7))
            c0 = int(rng.integers(1, 11))
            mod = int(rng.integers(17, 97))
            fn_name = f"poly_mod_{run_id}_{idx}"
            cases = []
            for _ in range(4):
                length = int(rng.integers(2, 6))
                xs = [int(x) for x in rng.integers(-15, 20, size=length)]
                expected = [((c2 * x * x + c1 * x + c0) % mod) for x in xs]
                cases.append((xs, expected))
            assertions = "\n".join(
                f"assert {fn_name}({xs!r}) == {exp!r}" for xs, exp in cases
            )
            ref_solution = (
                f"def {fn_name}(xs):\n"
                f"    return [(({c2}*x*x + ({c1})*x + {c0}) % {mod}) for x in xs]\n"
            )
            prompt = (
                f"Write a Python function `{fn_name}(xs: list[int]) -> list[int]` that maps each "
                f"integer `x` to `({c2}*x^2 + ({c1})*x + {c0}) mod {mod}` (Python `%` semantics)."
            )
        else:
            # Run-length encoding filtered by minimum run length
            min_run = int(rng.integers(1, 4))
            fn_name = f"rle_filter_{run_id}_{idx}"
            alphabet = ["a", "b", "c", "d"]
            cases = []
            for _ in range(4):
                s = "".join(alphabet[int(k)] * int(rng.integers(1, 5)) for k in rng.integers(0, 4, size=5))
                runs: List[Tuple[str, int]] = []
                for ch in s:
                    if runs and runs[-1][0] == ch:
                        runs[-1] = (ch, runs[-1][1] + 1)
                    else:
                        runs.append((ch, 1))
                expected = [(ch, cnt) for ch, cnt in runs if cnt >= min_run]
                cases.append((s, expected))
            assertions = "\n".join(
                f"assert {fn_name}({s!r}) == {exp!r}" for s, exp in cases
            )
            ref_solution = (
                f"def {fn_name}(s):\n"
                f"    runs = []\n"
                f"    for ch in s:\n"
                f"        if runs and runs[-1][0] == ch:\n"
                f"            runs[-1] = (ch, runs[-1][1] + 1)\n"
                f"        else:\n"
                f"            runs.append((ch, 1))\n"
                f"    return [(ch, cnt) for ch, cnt in runs if cnt >= {min_run}]\n"
            )
            prompt = (
                f"Write a Python function `{fn_name}(s: str) -> list[tuple[str, int]]` that computes "
                f"run-length encoding of `s` and keeps only runs with length >= {min_run}."
            )

        timeout_s = self.sandbox_timeout_s

        def _verifier(pred: str, tests: str = assertions, t_s: float = timeout_s) -> bool:
            return run_python_sandbox(pred, tests, timeout_s=t_s).passed

        return ExamItem(
            item_id=f"coding_r{run_id}_{idx}",
            domain="coding",
            prompt=prompt,
            expected_answer=ref_solution,
            verifier_fn=_verifier,
        )

    def _build_math_item(self, rng: np.random.Generator, idx: int, run_id: int) -> ExamItem:
        template = idx % 3
        if template == 0:
            # Exact rational sum reduced to lowest terms
            n1 = int(rng.integers(1, 13))
            d1 = int(rng.integers(2, 11))
            n2 = int(rng.integers(1, 13))
            d2 = int(rng.integers(2, 11))
            num = n1 * d2 + n2 * d1
            den = d1 * d2
            g = math.gcd(num, den)
            ans = f"{num // g}/{den // g}" if (den // g) != 1 else str(num // g)
            prompt = f"Compute the exact value of {n1}/{d1} + {n2}/{d2}. Put your final answer in \\boxed{{...}}."
        elif template == 1:
            # 2x2 matrix determinant
            a, b, c, d = [int(x) for x in rng.integers(-19, 25, size=4)]
            ans = str(a * d - b * c)
            prompt = (
                f"Compute the determinant of the 2x2 matrix [[{a}, {b}], [{c}, {d}]]. "
                f"Put your final answer in \\boxed{{...}}."
            )
        else:
            # Modular exponentiation
            base = int(rng.integers(3, 19))
            exp = int(rng.integers(3, 9))
            mod = int(rng.integers(11, 53))
            ans = str(pow(base, exp, mod))
            prompt = f"Compute ({base}^{exp}) mod {mod}. Put your final answer in \\boxed{{...}}."

        return ExamItem(
            item_id=f"math_r{run_id}_{idx}",
            domain="math",
            prompt=prompt,
            expected_answer=ans,
            verifier_fn=lambda pred, target=ans: verify_math_answer(pred, target),
        )

    def _build_logic_item(self, rng: np.random.Generator, idx: int, run_id: int) -> ExamItem:
        template = idx % 3
        if template == 0:
            # Second-order arithmetic sequence (constant second difference)
            a0 = int(rng.integers(1, 12))
            d1 = int(rng.integers(2, 9))
            d2 = int(rng.integers(2, 7))
            seq = [a0]
            step = d1
            for _ in range(4):
                seq.append(seq[-1] + step)
                step += d2
            ans = str(seq[-1])
            prompt = (
                f"Find the next integer in the sequence {seq[:-1]} (hint: inspect second differences). "
                f"Return only the integer."
            )
            verifier = lambda pred, target=ans: verify_math_answer(pred, target)
        elif template == 1:
            # Boolean gate evaluation
            p = bool(rng.integers(0, 2))
            q = bool(rng.integers(0, 2))
            r = bool(rng.integers(0, 2))
            val = (p ^ q) and (not r or p)
            ans = "True" if val else "False"
            prompt = (
                f"Evaluate the boolean expression ((P XOR Q) AND ((NOT R) OR P)) "
                f"for P={p}, Q={q}, R={r}. Return only True or False."
            )
            verifier = lambda pred, target=ans: target.lower() in pred.strip().lower().split()
        else:
            # Cyclic shift / modular day reasoning
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            start_idx = int(rng.integers(0, 7))
            offset = int(rng.integers(15, 120))
            ans = days[(start_idx + offset) % 7]
            prompt = (
                f"If today is {days[start_idx]}, what day of the week will it be in {offset} days? "
                f"Return only the day name."
            )
            verifier = lambda pred, target=ans: target.lower() in pred.strip().lower()

        return ExamItem(
            item_id=f"logic_r{run_id}_{idx}",
            domain="logic",
            prompt=prompt,
            expected_answer=ans,
            verifier_fn=verifier,
        )

    def _generate_api_items(self, count: int, run_id: int) -> List[ExamItem]:
        """Optionally augment the sealed suite with API-generated OOD items when a router is active."""
        if count <= 0 or self.api_router is None:
            return []
        raw = self.api_router.prompt(
            f"Generate {count} novel OOD exam items as a JSON list of objects with keys "
            f"'domain' ('math' or 'logic'), 'prompt', and 'expected_answer'. Run ID: {run_id}.",
            tier="fast",
            estimated_cost_usd=0.02,
        )
        if not raw:
            return []
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if not isinstance(payload, list):
            return []

        items: List[ExamItem] = []
        for i, entry in enumerate(payload[:count]):
            if not isinstance(entry, dict):
                continue
            domain = str(entry.get("domain", "")).strip().lower()
            prompt = str(entry.get("prompt", "")).strip()
            expected = str(entry.get("expected_answer", "")).strip()
            if domain not in {"math", "logic"} or not prompt or not expected:
                continue
            if domain == "math":
                verifier = lambda pred, target=expected: verify_math_answer(pred, target)
            else:
                verifier = lambda pred, target=expected: target.lower() in pred.strip().lower()
            items.append(
                ExamItem(
                    item_id=f"api_{domain}_r{run_id}_{i}",
                    domain=domain,
                    prompt=prompt,
                    expected_answer=expected,
                    verifier_fn=verifier,
                )
            )
        return items

    def generate(
        self,
        n_coding: int = 4,
        n_math: int = 4,
        n_logic: int = 4,
        run_id: Optional[int] = None,
        api_augment: int = 0,
    ) -> List[ExamItem]:
        """Verify Judge integrity and generate a rotated OOD exam suite across all 3 domains."""
        self.integrity_guard.verify(raise_on_tamper=True)

        if run_id is None:
            run_id = self._run_counter
            self._run_counter += 1

        rng = np.random.default_rng(self.rotated_seed(run_id))
        items: List[ExamItem] = []
        for i in range(n_coding):
            items.append(self._build_coding_item(rng, i, run_id))
        for i in range(n_math):
            items.append(self._build_math_item(rng, i, run_id))
        for i in range(n_logic):
            items.append(self._build_logic_item(rng, i, run_id))

        if api_augment > 0:
            items.extend(self._generate_api_items(api_augment, run_id))

        return items
