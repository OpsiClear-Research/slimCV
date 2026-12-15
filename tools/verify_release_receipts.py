"""Validate SlimCV release, benchmark, formal, and KernelVerify receipts."""
from __future__ import annotations

import argparse
from functools import partial
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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


def _passed(value: object, name: str) -> dict:
    if not isinstance(value, dict) or value.get("passed") is not True:
        raise AssertionError(f"{name} must report passed=true")
    if value.get("status", "passed") != "passed" or value.get("skipped"):
        raise AssertionError(f"{name} did not run successfully")
    return value


def _integer(record: dict, key: str) -> int:
    value = record.get(key)
    if type(value) is not int:
        raise AssertionError(f"{key} must be an integer, got {value!r}")
    return value


def _nonempty_list(record: dict, key: str) -> list:
    items = record.get(key)
    if not isinstance(items, list) or not items:
        raise AssertionError(f"{key} must be a nonempty list")
    return items


def _successful_child(value: object, name: str) -> dict:
    child = _passed(value, name)
    if _integer(child, "exit_code") != 0:
        raise AssertionError(f"{name} exited with {child['exit_code']}")
    return child


def _validate_proof_header(receipt: dict, *, version: int = 1) -> None:
    _passed(receipt, "receipt")
    if _integer(receipt, "schema_version") != version:
        raise AssertionError(f"Unsupported schema_version; expected {version}")


def _validate_pins(value: object, *, require_count: bool = False) -> None:
    pins = _passed(value, "pins")
    entries = _nonempty_list(pins, "entries")
    if require_count and _integer(pins, "checked") != len(entries):
        raise AssertionError("pins.checked must equal the number of entries")
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("matched") is not True:
            raise AssertionError("Each pin must report matched=true")
        path = entry.get("path")
        if not isinstance(path, str) or not path.strip():
            raise AssertionError("Each pin must have a path")
        expected = entry.get("expected_sha256")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise AssertionError(f"{path}: invalid expected_sha256")
        if entry.get("actual_sha256") != expected:
            raise AssertionError(f"{path}: actual_sha256 differs from expected_sha256")
        if "bytes" in entry and _integer(entry, "bytes") <= 0:
            raise AssertionError(f"{path}: bytes must be positive")


def _validate_lean(lean: dict, *, minimum_reports: int) -> None:
    if lean.get("errors") != []:
        raise AssertionError("Lean errors must be an empty list")
    if minimum_reports > 0 or "axiom_reports" in lean:
        if _integer(lean, "axiom_reports") < minimum_reports:
            raise AssertionError(f"Lean axiom_reports must be at least {minimum_reports}")


def _validate_scripts(suite: dict, minimum_controls: int) -> None:
    if _integer(suite, "caught_negative_controls") < minimum_controls:
        raise AssertionError(f"Expected at least {minimum_controls} caught negative controls")
    for index, value in enumerate(_nonempty_list(suite, "scripts")):
        script = _successful_child(value, f"scripts[{index}]").get("script")
        if not isinstance(script, str) or not script.strip():
            raise AssertionError(f"scripts[{index}] must name the executed script")


def _validate_commands(layer: dict, name: str) -> None:
    for index, value in enumerate(_nonempty_list(layer, "commands")):
        command = _successful_child(value, f"{name}.commands[{index}]")
        argv = _nonempty_list(command, "argv")
        if not all(isinstance(arg, str) for arg in argv) or not argv[0].strip():
            raise AssertionError(f"{name}.commands[{index}].argv must contain an executable and string arguments")


def _validate_current_formal(entries: list, smt: dict, tools: object) -> None:
    from formal.run_formal import SMT_VERIFIERS, valid_lean_tool_version

    for tool in ("lean", "lake"):
        if not isinstance(tools, dict) or not valid_lean_tool_version(tool, tools.get(tool)):
            raise AssertionError(f"tools.{tool} must record the project toolchain version")

    # Multiple independent slices can come from a single source file.
    manifest = json.loads((ROOT / "formal/source_pins.json").read_text(encoding="utf-8"))
    expected = {(p["path"], p["lean_module"], p["sha256"]) for p in manifest["pins"]}
    for entry in entries:
        module = entry.get("lean_module")
        if not isinstance(module, str) or (entry["path"], module, entry["actual_sha256"]) not in expected:
            raise AssertionError(f"Unexpected formal pin for {entry['path']}")
        expected.remove((entry["path"], module, entry["actual_sha256"]))
    if expected:
        raise AssertionError("Missing formal source pins")

    seen = set()
    caught = 0
    for script in smt["scripts"]:
        name = script["script"]
        if name in seen:
            raise AssertionError(f"Duplicate SMT script: {name}")
        seen.add(name)
        checks = _nonempty_list(script, "checks")
        validator = SMT_VERIFIERS.get(name)
        if validator is not None and not validator(checks):
            raise AssertionError(f"{name}: missing or invalid proofs or negative controls")
        controls = 0
        for check in checks:
            if not isinstance(check, dict) or (check.get("kind"), check.get("status")) not in (
                ("positive", "PROVED"), ("negative", "CAUGHT")
            ):
                raise AssertionError(f"{name}: invalid or unsuccessful SMT check")
            controls += check["status"] == "CAUGHT"
        if not 0 < controls < len(checks):
            raise AssertionError(f"{name}: expected both proofs and negative controls")
        caught += controls
    if not SMT_VERIFIERS.keys() <= seen or caught != smt["caught_negative_controls"]:
        raise AssertionError("Missing SMT scripts or inconsistent negative control count")


def validate_formal_receipt(receipt: dict) -> None:
    """Require matching source pins and successful Lean and SMT executions."""
    # Version 1 lacks named proof evidence; it cannot establish current coverage.
    _validate_proof_header(receipt, version=2)
    _validate_pins(receipt.get("source_pins"))
    suites = receipt.get("suites")
    if not isinstance(suites, dict):
        raise AssertionError("Missing formal suites")
    lean = _successful_child(suites.get("lean"), "suites.lean")
    smt = _passed(suites.get("smt"), "suites.smt")
    if lean.get("status") != "passed" or smt.get("status") != "passed":
        raise AssertionError("Both formal suites must report status=passed")
    _validate_lean(lean, minimum_reports=1)
    _validate_scripts(smt, minimum_controls=1)
    _validate_current_formal(receipt["source_pins"]["entries"], smt, receipt.get("tools"))


def validate_kernelverify_receipt(receipt: dict) -> None:
    """Require successful evidence for all four SlimCV KernelVerify layers."""
    if isinstance(receipt, dict) and receipt.get("schema") == "kernelverify.receipt.v1":
        if __package__:
            from .verify_native_receipt import validate_native_receipt
        else:
            from verify_native_receipt import validate_native_receipt
        return validate_native_receipt(receipt)
    _validate_proof_header(receipt)
    if "structural" in receipt:
        raise AssertionError("structural must be nested under layers")
    layers = receipt.get("layers")
    if not isinstance(layers, dict):
        raise AssertionError("Missing KernelVerify layers")
    structural = _passed(layers.get("structural"), "layers.structural")
    _validate_pins(structural.get("pins"), require_count=True)
    lean = _successful_child(structural.get("lean"), "structural.lean")
    _validate_lean(lean, minimum_reports=0)
    refinement = _passed(layers.get("refinement"), "layers.refinement")
    _validate_scripts(refinement, minimum_controls=3)
    boundary = _passed(layers.get("boundary"), "layers.boundary")
    _validate_commands(boundary, "boundary")
    _successful_child(boundary.get("sanitizer"), "boundary.sanitizer")
    performance = _passed(layers.get("performance"), "layers.performance")
    _validate_commands(performance, "performance")


def validate_gaussian_receipt(
    receipt: dict, *, require_cuda: bool = False, check_fingerprint: bool = False
) -> None:
    """Check recorded executions offline; optionally match this checkout and installed extension."""
    from formal.gaussian_evidence import validate_evidence

    try:
        validate_evidence(receipt, require_cuda=require_cuda, check_fingerprint=check_fingerprint)
        if receipt["kind"] == "gaussian_perf":
            from formal.verify_gaussian_perf import validate_performance

            validate_performance(receipt)
            if receipt["baseline"]["mode"] == "compare":
                validate_evidence(receipt["baseline"]["reference"], require_cuda=require_cuda)
    except ValueError as exc:
        raise AssertionError(str(exc)) from exc


def validate_mask_receipt(
    receipt: dict, *, require_cuda: bool = False, check_fingerprint: bool = False
) -> None:
    """Require complete, bitwise mask executions with no implicit backend fallback."""
    from formal.mask_evidence import validate_evidence

    try:
        validate_evidence(receipt, require_cuda=require_cuda, check_fingerprint=check_fingerprint)
    except ValueError as exc:
        raise AssertionError(str(exc)) from exc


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-receipt", type=Path, default=None)
    parser.add_argument("--formal-receipt", type=Path)
    parser.add_argument("--kernelverify-receipt", type=Path)
    parser.add_argument("--gaussian-receipt", type=Path, help="Gaussian correctness or performance evidence")
    parser.add_argument("--mask-receipt", type=Path, help="Threshold and packed mask correctness evidence")
    parser.add_argument("--require-cuda", action="store_true", help="Reject non-CUDA Gaussian or mask evidence")
    parser.add_argument("--bench-receipt", type=Path, default=None)
    parser.add_argument("--check-fingerprint", action="store_true")
    args = parser.parse_args(argv)
    if args.require_cuda and not (args.gaussian_receipt or args.mask_receipt):
        parser.error("--require-cuda requires --gaussian-receipt or --mask-receipt")
    for path, validate in (
        (args.formal_receipt, validate_formal_receipt),
        (args.kernelverify_receipt, validate_kernelverify_receipt),
        (args.gaussian_receipt, partial(validate_gaussian_receipt, require_cuda=args.require_cuda,
                                        check_fingerprint=args.check_fingerprint)),
        (args.mask_receipt, partial(validate_mask_receipt, require_cuda=args.require_cuda,
                                    check_fingerprint=args.check_fingerprint)),
    ):
        if path is not None:
            try:
                validate(json.loads(path.read_text(encoding="utf-8")))
            except (AssertionError, OSError, ValueError) as exc:
                print(f"{path}: {exc}", file=sys.stderr)
                return 1
            print(f"Verified {path}")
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
