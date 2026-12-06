"""Synthetic unit tests for release and benchmark receipt validation (W05)."""
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import verify_release_receipts as vrr  # noqa: E402


def test_verify_receipt_validation():
    good = {
        "archive_retained": False,
        "windows_msvc": {"ctest_normal": {"passed": 10, "total": 10}},
        "wasm": {"archive_retained": False, "runtime_tests": {"passed": 5, "failed": 0}},
        "selected_files": ["tests/test_api.py"],
    }
    vrr.validate_verify_receipt(good, require_selected_files=True)

    bad_archive = {**good, "archive_retained": True}
    with pytest.raises(AssertionError, match="archive_retained"):
        vrr.validate_verify_receipt(bad_archive)

    bad_counts = {**good, "windows_msvc": {"ctest_normal": {"passed": 11, "total": 10}}}
    with pytest.raises(AssertionError, match="passed > total"):
        vrr.validate_verify_receipt(bad_counts)


def test_benchmark_receipt_derives_summary_and_rejects_tampering():
    r1 = {"api": "a.fast", "reference_ms": 10.0, "cpp_ms": 2.0, "speedup": 5.0, "threads": 1}
    r2 = {"api": "b.slow", "reference_ms": 3.0, "cpp_ms": 4.0, "speedup": 0.75, "threads": 1}
    bench = {
        "metadata": {"worker_counts": [1]},
        "environment": {"reference_thread_limits": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}},
        "summary": {
            "measured_count": 2,
            "faster_count": 1,
            "slower_count": 1,
            "fallback_count": 0,
            "error_count": 1,
            "median_speedup": (5.0 + 0.75) / 2.0,
            "geomean_speedup": math.sqrt(5.0 * 0.75),
            "min_speedup": 0.75,
            "max_speedup": 5.0,
            "top_speedups": [r1, r2],
            "slowest_cases": [r2, r1],
        },
        "results": [r1, r2],
        "fallbacks": [],
        "errors": [{"api": "c.err", "error": "ImportError"}],
    }
    vrr.validate_benchmark_receipt(bench)

    bad_ratio = {**bench, "results": [{**r1, "speedup": 9.9}, r2]}
    with pytest.raises(AssertionError, match="Speedup mismatch"):
        vrr.validate_benchmark_receipt(bad_ratio)

    bad_threads = {**bench, "results": [{**r1, "threads": 4}, r2]}
    with pytest.raises(AssertionError, match="threads=1"):
        vrr.validate_benchmark_receipt(bad_threads)
