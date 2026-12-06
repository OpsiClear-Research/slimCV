"""Receipt validator deriving release/benchmark summaries from recorded cases (W05)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Sequence


def validate_verify_receipt(receipt: dict, *, require_selected_files: bool = False) -> None:
    """Validate verification receipt archive cleanup, counts, and profile metadata."""
    if receipt.get("archive_retained") is not False:
        raise AssertionError(f"Expected archive_retained=false, got {receipt.get('archive_retained')!r}")

    wasm = receipt.get("wasm")
    if isinstance(wasm, dict) and wasm.get("archive_retained") is not False:
        raise AssertionError(f"Expected wasm.archive_retained=false, got {wasm.get('archive_retained')!r}")

    for section_name, section in receipt.items():
        if not isinstance(section, dict):
            continue
        for key in ("ctest_normal", "ctest_scalar", "sdk_consumer", "normal", "scalar", "runtime_tests"):
            sub = section.get(key)
            if isinstance(sub, dict) and "passed" in sub:
                passed = sub["passed"]
                if passed < 0:
                    raise AssertionError(f"{section_name}.{key}.passed < 0")
                if "total" in sub and passed > sub["total"]:
                    raise AssertionError(f"{section_name}.{key}: passed > total")
                if sub.get("failed", 0) != 0 or sub.get("errors", 0) != 0:
                    raise AssertionError(f"{section_name}.{key} reports failures or errors: {sub}")

    if require_selected_files and "selected_files" not in receipt and "steps" not in receipt:
        raise AssertionError("Receipt missing selected_files or command step trace")


def validate_benchmark_receipt(
    receipt: dict,
    *,
    repo_root: Path | None = None,
    check_fingerprint: bool = False,
    rel_tol: float = 1e-6,
) -> None:
    """Validate benchmark receipt metadata, case speedups, summaries, and thread pinning."""
    meta = receipt["metadata"]
    env = receipt["environment"]
    summary = receipt["summary"]
    results = receipt["results"]
    errors = receipt.get("errors", [])
    fallbacks = receipt.get("fallbacks", [])

    if meta.get("worker_counts") != [1]:
        raise AssertionError(f"Expected single-worker metadata [1], got {meta.get('worker_counts')!r}")
    thread_limits = env.get("reference_thread_limits", {})
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if key in thread_limits and str(thread_limits[key]) != "1":
            raise AssertionError(f"Expected {key}=1, got {thread_limits[key]!r}")

    speedups: list[float] = []
    for row in results:
        if row.get("threads") != 1:
            raise AssertionError(f"Expected threads=1 in {row.get('api')!r}, got {row.get('threads')!r}")
        ref_ms = float(row["reference_ms"])
        cpp_ms = float(row["cpp_ms"])
        expected_ratio = ref_ms / cpp_ms
        if not math.isclose(float(row["speedup"]), expected_ratio, rel_tol=rel_tol):
            raise AssertionError(f"Speedup mismatch for {row['api']}: {row['speedup']} != {expected_ratio}")
        speedups.append(expected_ratio)

    assert summary["measured_count"] == len(results)
    assert summary["error_count"] == len(errors)
    assert summary["fallback_count"] == len(fallbacks)
    faster = sum(1 for s in speedups if s >= 1.0)
    slower = sum(1 for s in speedups if s < 1.0)
    assert summary["faster_count"] == faster
    assert summary["slower_count"] == slower
    if speedups:
        assert math.isclose(summary["median_speedup"], statistics.median(speedups), rel_tol=rel_tol)
        geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
        assert math.isclose(summary["geomean_speedup"], geomean, rel_tol=rel_tol)
        assert math.isclose(summary["min_speedup"], min(speedups), rel_tol=rel_tol)
        assert math.isclose(summary["max_speedup"], max(speedups), rel_tol=rel_tol)

    if "top_speedups" in summary and results:
        expected_top = sorted(results, key=lambda r: r["speedup"], reverse=True)[: len(summary["top_speedups"])]
        for got, want in zip(summary["top_speedups"], expected_top):
            assert got["api"] == want["api"] and math.isclose(got["speedup"], want["speedup"], rel_tol=rel_tol)
    if "slowest_cases" in summary and results:
        expected_slow = sorted(results, key=lambda r: r["speedup"])[: len(summary["slowest_cases"])]
        for got, want in zip(summary["slowest_cases"], expected_slow):
            assert got["api"] == want["api"] and math.isclose(got["speedup"], want["speedup"], rel_tol=rel_tol)

    if check_fingerprint:
        if repo_root is None:
            repo_root = Path(__file__).resolve().parents[1]
        bench_dir = str(repo_root / "benchmarks")
        if bench_dir not in sys.path:
            sys.path.insert(0, bench_dir)
        from provenance import source_fingerprint

        actual = source_fingerprint(repo_root)["source_sha256"]
        recorded = receipt["source_fingerprint"]["source_sha256"]
        if actual != recorded:
            raise AssertionError(f"Source fingerprint mismatch: {actual} != {recorded}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate SlimCV verification and benchmark receipts")
    parser.add_argument("--verify-receipt", type=Path, default=None)
    parser.add_argument("--bench-receipt", type=Path, default=None)
    parser.add_argument("--check-fingerprint", action="store_true")
    args = parser.parse_args(argv)
    if args.verify_receipt:
        validate_verify_receipt(json.loads(args.verify_receipt.read_text(encoding="utf-8")))
        print(f"Verified verify-receipt: {args.verify_receipt}")
    if args.bench_receipt:
        validate_benchmark_receipt(
            json.loads(args.bench_receipt.read_text(encoding="utf-8")),
            check_fingerprint=args.check_fingerprint,
        )
        print(f"Verified bench-receipt: {args.bench_receipt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
