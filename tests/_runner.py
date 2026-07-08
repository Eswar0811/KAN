"""Tiny standalone test runner: lets test_*.py files run via `python
tests/test_x.py` (calls every test_* function in __main__ and reports
pass/fail) as well as via `pytest tests/` if pytest is installed -- this repo
doesn't have pytest in requirements.txt by default, so tests shouldn't be
unusable without it.
"""
from __future__ import annotations

import sys
import traceback


def run_module_tests(module) -> None:
    test_fns = [(name, fn) for name, fn in vars(module).items() if name.startswith("test_") and callable(fn)]
    if not test_fns:
        print("No test_* functions found.")
        sys.exit(1)

    failures = []
    for name, fn in test_fns:
        try:
            fn()
            print(f"PASS: {name}")
        except Exception:
            print(f"FAIL: {name}")
            traceback.print_exc()
            failures.append(name)

    print(f"\n{len(test_fns) - len(failures)}/{len(test_fns)} passed")
    if failures:
        sys.exit(1)
