"""Hardened, timeout-enforced Python sandbox execution and math answer verification."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import re
import subprocess
import sys
import tempfile
import time
from typing import FrozenSet, Optional, Tuple


BLOCKED_IMPORTS: FrozenSet[str] = frozenset(
    {
        "os",
        "subprocess",
        "socket",
        "urllib",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "multiprocessing",
        "http",
        "ftplib",
        "telnetlib",
        "webbrowser",
        "pty",
        "fcntl",
        "resource",
        "signal",
        "builtins",
        "sys",
        "inspect",
        "pickle",
        "marshal",
        "gc",
    }
)

BLOCKED_CALLS: FrozenSet[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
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

BLOCKED_DUNDER_ATTRS: FrozenSet[str] = frozenset(
    {
        "__class__",
        "__base__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
        "__dict__",
        "__import__",
        "__loader__",
        "__spec__",
        "__reduce__",
        "__reduce_ex__",
    }
)


@dataclass(frozen=True)
class ExecutionResult:
    passed: bool
    stdout: str
    stderr: str
    timed_out: bool = False
    blocked_reason: Optional[str] = None
    returncode: Optional[int] = None
    elapsed_s: float = 0.0


def extract_code_block(text: str) -> str:
    """Extract Python source from a markdown code fence if present."""
    stripped = text.strip()
    fence_match = re.search(r"```(?:python|py)?\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


def check_ast_safety(
    code: str,
    blocked_imports: FrozenSet[str] = BLOCKED_IMPORTS,
    blocked_calls: FrozenSet[str] = BLOCKED_CALLS,
) -> Tuple[bool, Optional[str]]:
    """Static AST pre-check that blocks dangerous imports and dynamic execution primitives."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in blocked_imports:
                    return False, f"Blocked import: '{root}'"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in blocked_imports:
                    return False, f"Blocked import from: '{root}'"
        elif isinstance(node, ast.Name):
            if node.id in {"__builtins__", "__loader__", "__spec__"}:
                return False, f"Blocked restricted name: '{node.id}'"
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_DUNDER_ATTRS or node.attr in {"system", "popen"}:
                return False, f"Blocked dunder/system attribute: '{node.attr}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in blocked_calls:
                return False, f"Blocked builtin call: '{node.func.id}'"
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"__import__", "system", "popen"}:
                return False, f"Blocked attribute call: '{node.func.attr}'"

    return True, None


def run_python_sandbox(
    candidate_code: str,
    test_assertions: str,
    timeout_s: float = 2.0,
    blocked_imports: FrozenSet[str] = BLOCKED_IMPORTS,
) -> ExecutionResult:
    """Execute candidate Python code + hidden unit-test assertions in an isolated subprocess."""
    code = extract_code_block(candidate_code)
    if not code:
        return ExecutionResult(
            passed=False,
            stdout="",
            stderr="Empty candidate code.",
            blocked_reason="Empty candidate code.",
        )

    safe, reason = check_ast_safety(code, blocked_imports=blocked_imports)
    if not safe:
        return ExecutionResult(
            passed=False,
            stdout="",
            stderr=reason or "AST safety check failed.",
            timed_out=False,
            blocked_reason=reason,
            returncode=None,
            elapsed_s=0.0,
        )

    combined_script = f"{code}\n\n# --- HIDDEN UNIT TESTS ---\n{test_assertions.strip()}\n"
    start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="judge_sbx_") as tmpdir:
        script_path = f"{tmpdir}/candidate_test.py"
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(combined_script)

        try:
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
                env={"PYTHONHASHSEED": "0", "PATH": ""},
            )
            elapsed = time.monotonic() - start
            return ExecutionResult(
                passed=(proc.returncode == 0),
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
                blocked_reason=None,
                returncode=proc.returncode,
                elapsed_s=round(elapsed, 4),
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - start
            out_str = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_str = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            timeout_msg = f"TimeoutExpired: execution exceeded {timeout_s:.2f}s"
            full_err = f"{err_str}\n{timeout_msg}".strip() if err_str else timeout_msg
            return ExecutionResult(
                passed=False,
                stdout=out_str,
                stderr=full_err,
                timed_out=True,
                blocked_reason=None,
                returncode=None,
                elapsed_s=round(elapsed, 4),
            )


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last \\boxed{...} expression, handling nested braces."""
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def _normalize_math_expr(expr: str) -> str:
    """Normalize LaTeX fractions, dollar delimiters, and thousand separators."""
    s = expr.strip()
    s = s.strip("$").strip()
    # Convert \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b} -> (a)/(b)
    s = re.sub(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", s)
    # Remove LaTeX spacing commands and commas inside numbers
    s = re.sub(r"\\[,;! ]", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = s.rstrip(".").strip()
    return s


def _parse_numeric(token: str) -> Tuple[Optional[Fraction], Optional[float]]:
    """Parse an integer, fraction (e.g. '3/4'), or float token."""
    cleaned = _normalize_math_expr(token)
    if not cleaned:
        return None, None
    # Reject whitespace inside a single numeric token except around '/'
    compact = re.sub(r"\s*/\s*", "/", cleaned)
    if re.fullmatch(r"[+-]?\d+/[+-]?\d+", compact):
        try:
            frac = Fraction(compact)
            return frac, float(frac)
        except (ValueError, ZeroDivisionError):
            return None, None
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", compact):
        try:
            frac = Fraction(compact)
            return frac, float(compact)
        except ValueError:
            try:
                return None, float(compact)
            except ValueError:
                return None, None
    return None, None


def _extract_candidate_numeric_token(text: str) -> str:
    """Extract the most likely final numeric/fraction answer from free-form text."""
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return boxed

    normalized = _normalize_math_expr(text)
    frac, flt = _parse_numeric(normalized)
    if frac is not None or flt is not None:
        return normalized

    # Fall back to the last standalone fraction or number in the response.
    matches = re.findall(
        r"[+-]?\d+\s*/\s*[+-]?\d+|[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?",
        normalized,
    )
    if matches:
        return matches[-1]
    return normalized


def verify_math_answer(pred: str, expected: str, tol: float = 1e-6) -> bool:
    """Verify a predicted math answer against expected (integers, fractions, floats, \\boxed{...})."""
    if pred is None or expected is None:
        return False

    pred_token = _extract_candidate_numeric_token(str(pred))
    exp_token = _extract_candidate_numeric_token(str(expected))

    pred_frac, pred_float = _parse_numeric(pred_token)
    exp_frac, exp_float = _parse_numeric(exp_token)

    if pred_frac is not None and exp_frac is not None:
        if pred_frac == exp_frac:
            return True
        return abs(float(pred_frac) - float(exp_frac)) <= tol

    if pred_float is not None and exp_float is not None:
        return abs(pred_float - exp_float) <= tol

    return _normalize_math_expr(pred_token).lower() == _normalize_math_expr(exp_token).lower()
