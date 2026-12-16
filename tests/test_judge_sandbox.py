"""Tests for hardened Python sandbox execution, math verification, rotating OOD suite, and SHA-256 guard."""

from __future__ import annotations

import json
import pathlib
import shutil
import time

import pytest

from model_factory.config import FactoryConfig, KaggleAPIRouter
from model_factory.judge.sandbox_exec import (
    check_ast_safety,
    run_python_sandbox,
    verify_math_answer,
)
from model_factory.judge.sealed_suite import JudgeIntegrityGuard, SealedExamSuite


# ---------------------------------------------------------------------------
# 1. Sandbox execution tests
# ---------------------------------------------------------------------------


def test_sandbox_valid_code_passes():
    code = """
def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
"""
    tests = "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(10) == 55\n"
    res = run_python_sandbox(code, tests, timeout_s=2.0)
    assert res.passed is True
    assert res.timed_out is False
    assert res.blocked_reason is None
    assert res.returncode == 0


def test_sandbox_fenced_code_and_failure_stderr():
    fenced_code = "```python\ndef add(a, b):\n    return a - b\n```"
    tests = "assert add(2, 3) == 5"
    res = run_python_sandbox(fenced_code, tests, timeout_s=2.0)
    assert res.passed is False
    assert res.timed_out is False
    assert res.blocked_reason is None
    assert "AssertionError" in res.stderr


def test_sandbox_infinite_loop_timeout_kill():
    code = """
def spin():
    while True:
        pass
"""
    tests = "spin()"
    t0 = time.monotonic()
    res = run_python_sandbox(code, tests, timeout_s=0.5)
    elapsed = time.monotonic() - t0
    assert res.passed is False
    assert res.timed_out is True
    assert "TimeoutExpired" in res.stderr
    assert elapsed < 3.0


@pytest.mark.parametrize(
    "snippet,expected_mod",
    [
        ("import os\ndef f(): return os.getcwd()", "os"),
        ("from os import path\ndef f(): return path", "os"),
        ("import subprocess\ndef f(): return subprocess.run(['ls'])", "subprocess"),
        ("from subprocess import Popen\ndef f(): return Popen", "subprocess"),
        ("import socket\ndef f(): return socket.gethostname()", "socket"),
        ("import urllib.request\ndef f(): return urllib.request", "urllib"),
        ("import shutil\ndef f(): return shutil", "shutil"),
        ("from pathlib import Path\ndef f(): return Path('.')", "pathlib"),
    ],
)
def test_sandbox_ast_blocks_dangerous_imports(snippet: str, expected_mod: str):
    safe, reason = check_ast_safety(snippet)
    assert safe is False
    assert reason is not None and expected_mod in reason

    res = run_python_sandbox(snippet, "assert True", timeout_s=2.0)
    assert res.passed is False
    assert res.timed_out is False
    assert res.blocked_reason is not None and expected_mod in res.blocked_reason
    assert expected_mod in res.stderr


def test_sandbox_ast_blocks_dynamic_import_builtin():
    snippet = "def f(): return __import__('os').listdir('.')"
    res = run_python_sandbox(snippet, "f()", timeout_s=2.0)
    assert res.passed is False
    assert res.blocked_reason is not None
    assert "__import__" in res.blocked_reason


# ---------------------------------------------------------------------------
# 2. Math answer verification tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pred,expected,should_match",
    [
        ("42", "42", True),
        ("-17", "-17", True),
        ("43", "42", False),
        ("3/4", "3/4", True),
        ("6/8", "3/4", True),
        ("0.75", "3/4", True),
        ("3/4", "0.75", True),
        (r"Therefore the answer is \boxed{3/4}.", "3/4", True),
        (r"We simplify to \boxed{\frac{3}{4}}.", "0.75", True),
        (r"First \boxed{1/2}, wait actually \boxed{-5/8}.", "-0.625", True),
        ("3.1415926", "3.1415927", True),
        ("3.14", "3.14159", False),
        ("1,250", "1250", True),
        ("The final value is -42.", "-42", True),
    ],
)
def test_verify_math_answer(pred: str, expected: str, should_match: bool):
    assert verify_math_answer(pred, expected, tol=1e-6) is should_match


# ---------------------------------------------------------------------------
# 3. Rotating procedural + API-augmented sealed OOD suite tests
# ---------------------------------------------------------------------------


def test_sealed_suite_generates_all_three_domains_and_verifies():
    suite_maker = SealedExamSuite(base_seed=123, sandbox_timeout_s=2.0)
    items = suite_maker.generate(n_coding=3, n_math=3, n_logic=3, run_id=0)

    assert len(items) == 9
    domains = {item.domain for item in items}
    assert domains == {"coding", "math", "logic"}

    # Every item's reference expected_answer must pass its own verifier
    for item in items:
        assert item.verifier_fn(item.expected_answer) is True, f"Reference failed for {item.item_id}"


def test_sealed_suite_deterministic_rotation():
    s1 = SealedExamSuite(base_seed=99)
    s2 = SealedExamSuite(base_seed=99)

    run0_a = s1.generate(n_coding=2, n_math=2, n_logic=2, run_id=0)
    run0_b = s2.generate(n_coding=2, n_math=2, n_logic=2, run_id=0)
    run1 = s1.generate(n_coding=2, n_math=2, n_logic=2, run_id=1)

    assert [x.prompt for x in run0_a] == [x.prompt for x in run0_b]
    assert [x.expected_answer for x in run0_a] == [x.expected_answer for x in run0_b]
    assert [x.prompt for x in run0_a] != [x.prompt for x in run1]


def test_sealed_suite_api_augmentation():
    mock_payload = json.dumps(
        [
            {"domain": "math", "prompt": "What is 7/8 + 1/8?", "expected_answer": "1"},
            {"domain": "logic", "prompt": "If A > B and B > C, who is smallest?", "expected_answer": "C"},
        ]
    )
    router = KaggleAPIRouter(FactoryConfig(), mock_catalog={"gemini-3-flash": lambda _p: mock_payload})
    suite_maker = SealedExamSuite(base_seed=7, api_router=router)
    items = suite_maker.generate(n_coding=1, n_math=1, n_logic=1, run_id=0, api_augment=2)

    api_items = [it for it in items if it.item_id.startswith("api_")]
    assert len(api_items) == 2
    assert api_items[0].verifier_fn(r"\boxed{1}") is True
    assert api_items[1].verifier_fn("The smallest is C") is True


# ---------------------------------------------------------------------------
# 4. JudgeIntegrityGuard SHA-256 tamper detection tests
# ---------------------------------------------------------------------------


def test_judge_integrity_guard_covers_all_py_files_and_detects_tampering(tmp_path: pathlib.Path):
    real_judge_dir = pathlib.Path(__file__).resolve().parents[1] / "model_factory" / "judge"
    real_guard = JudgeIntegrityGuard(real_judge_dir)
    real_hashes = real_guard.baseline_hashes
    assert "exams.py" in real_hashes
    assert "sandbox_exec.py" in real_hashes
    assert "sealed_suite.py" in real_hashes
    ok, diffs = real_guard.verify(raise_on_tamper=True)
    assert ok is True and diffs == []

    # Copy judge directory to an isolated temp directory to safely test tampering
    sandbox_judge = tmp_path / "judge_copy"
    shutil.copytree(real_judge_dir, sandbox_judge)
    guard = JudgeIntegrityGuard(sandbox_judge)
    initial_digest = guard.combined_digest()
    assert len(initial_digest) == 64

    # 1) Modify an existing .py file -> must raise RuntimeError
    target = sandbox_judge / "sandbox_exec.py"
    target.write_text(target.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    ok, diffs = guard.verify(raise_on_tamper=False)
    assert ok is False
    assert any("MODIFIED: sandbox_exec.py" in d for d in diffs)
    with pytest.raises(RuntimeError, match="SECURITY VIOLATION"):
        guard.verify(raise_on_tamper=True)

    # Restore baseline via snapshot, then test ADDED file detection
    guard.snapshot()
    rogue = sandbox_judge / "backdoor.py"
    rogue.write_text("x = 1\n", encoding="utf-8")
    ok, diffs = guard.verify(raise_on_tamper=False)
    assert ok is False
    assert any("ADDED: backdoor.py" in d for d in diffs)

    # Snapshot again, then test DELETED file detection
    guard.snapshot()
    rogue.unlink()
    ok, diffs = guard.verify(raise_on_tamper=False)
    assert ok is False
    assert any("DELETED: backdoor.py" in d for d in diffs)
