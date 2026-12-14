"""Synthetic unit tests for release and benchmark receipt validation (W05)."""
import json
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


def _formal_receipt():
    digest = "aB09" * 16
    return {
        "schema_version": 1,
        "passed": True,
        "source_pins": {
            "passed": True,
            "entries": [
                {"path": "src/example.cpp", "matched": True, "expected_sha256": digest, "actual_sha256": digest}
            ],
        },
        "suites": {
            "lean": {"status": "passed", "passed": True, "exit_code": 0,
                     "axiom_reports": 1, "errors": [], "elapsed_ms": 1.5},
            "smt": {"status": "passed", "passed": True, "caught_negative_controls": 1,
                    "scripts": [{"script": "check.py", "exit_code": 0, "passed": True}]},
        },
    }


def _kernelverify_receipt():
    formal = _formal_receipt()
    return {
        "schema_version": 1,
        "passed": True,
        "layers": {
            "structural": {
                "passed": True,
                "pins": {"checked": 1, **formal["source_pins"]},
                "lean": formal["suites"]["lean"],
            },
            "refinement": {**formal["suites"]["smt"], "caught_negative_controls": 3},
            "boundary": {
                "passed": True,
                "commands": [{"argv": ["pytest", "-q"], "exit_code": 0, "passed": True}],
                "sanitizer": {"status": "passed", "exit_code": 0, "passed": True},
            },
            "performance": {
                "passed": True,
                "commands": [{"argv": ["python", "perf.py"], "exit_code": 0, "passed": True}],
                "elapsed_ms": 0.5,
            },
        },
    }


@pytest.fixture(params=["formal", "kernelverify"])
def proof_receipt(request):
    if request.param == "formal":
        receipt = _formal_receipt()
        return receipt, vrr.validate_formal_receipt, receipt["source_pins"]
    receipt = _kernelverify_receipt()
    return receipt, vrr.validate_kernelverify_receipt, receipt["layers"]["structural"]["pins"]


def test_valid_proof_receipts(proof_receipt):
    receipt, validate, _ = proof_receipt
    validate(receipt)


@pytest.mark.parametrize(("field", "invalid"), [
    ("schema_version", True), ("schema_version", 1.0), ("schema_version", 3),
    ("passed", False), ("passed", 1),
])
def test_proof_receipt_header(proof_receipt, field, invalid):
    receipt, validate, _ = proof_receipt
    receipt[field] = invalid
    with pytest.raises(AssertionError):
        validate(receipt)


@pytest.mark.parametrize("change", [
    {"actual_sha256": "b" * 64},
    {"expected_sha256": "a" * 63, "actual_sha256": "a" * 63},
    {"expected_sha256": "g" * 64, "actual_sha256": "g" * 64},
    {"expected_sha256": None, "actual_sha256": None},
    {"matched": False}, {"matched": 1}, {"path": ""}, {"bytes": True}, {"bytes": 1.0},
])
def test_proof_receipt_pin_evidence(proof_receipt, change):
    receipt, validate, pins = proof_receipt
    pins["entries"][0].update(change)
    with pytest.raises(AssertionError):
        validate(receipt)


_MISSING = object()


def _change_field(receipt, path, value):
    *parents, field = path.split(".")
    for parent in parents:
        receipt = receipt[int(parent)] if isinstance(receipt, list) else receipt[parent]
    if value is _MISSING:
        del receipt[field]
    else:
        receipt[field] = value


@pytest.mark.parametrize(("path", "invalid"), [
    ("source_pins", _MISSING), ("source_pins.entries", []), ("source_pins.passed", False),
    ("suites", _MISSING), ("suites.lean", _MISSING), ("suites.smt", {}),
    ("suites.lean.status", "skipped_missing_tool"), ("suites.smt.status", "not_selected"),
    ("suites.lean.status", _MISSING), ("suites.smt.status", _MISSING),
    ("suites.lean.exit_code", 2), ("suites.lean.exit_code", False), ("suites.lean.exit_code", 0.0),
    ("suites.lean.errors", ["sorryAx"]), ("suites.lean.axiom_reports", 0),
    ("suites.lean.axiom_reports", True), ("suites.lean.axiom_reports", 1.0),
    ("suites.smt.caught_negative_controls", 0), ("suites.smt.caught_negative_controls", True),
    ("suites.smt.caught_negative_controls", 1.0), ("suites.smt.scripts", []),
    ("suites.smt.scripts.0.script", ""), ("suites.smt.scripts.0.passed", 1),
    ("suites.smt.scripts.0.exit_code", 1), ("suites.smt.scripts.0.exit_code", False),
    ("suites.smt.scripts.0.exit_code", 0.0),
])
def test_formal_requires_executed_suites_and_pins(path, invalid):
    receipt = _formal_receipt()
    _change_field(receipt, path, invalid)
    with pytest.raises(AssertionError):
        vrr.validate_formal_receipt(receipt)


def _current_formal_receipt():
    from formal.run_formal import verify_source_pins
    from formal.smt.checks import MASK_CONTROLS, MASK_PROOFS
    from formal.smt.gaussian_checks import GAUSSIAN_CONTROLS, GAUSSIAN_PROOFS

    receipt = _formal_receipt()
    receipt["schema_version"] = 2
    receipt["source_pins"] = verify_source_pins(ROOT, ROOT / "formal/source_pins.json")
    smt = receipt["suites"]["smt"]
    smt["scripts"] = [
        {"script": name, "exit_code": 0, "passed": True, "checks": [
            {"name": "check", "kind": "positive", "status": "PROVED"},
            {"name": "control", "kind": "negative", "status": "CAUGHT"},
        ]}
        for name in ("verify_resize_cast.py", "verify_fft_angle.py", "verify_simd_equiv.py")
    ]
    for name, proofs, controls in (("gaussian", GAUSSIAN_PROOFS, GAUSSIAN_CONTROLS),
                                   ("mask", MASK_PROOFS, MASK_CONTROLS)):
        checks = [{"name": n, "kind": "positive", "status": "PROVED", "detail": "proof"}
                  for n in sorted(proofs)]
        checks.extend({"name": n, "kind": "negative", "status": "CAUGHT", "detail": "counterexample"}
                      for n in sorted(controls))
        smt["scripts"].append({"script": f"verify_{name}_equiv.py", "exit_code": 0, "passed": True, "checks": checks})
    smt["caught_negative_controls"] = 3 + len(GAUSSIAN_CONTROLS) + len(MASK_CONTROLS)
    return receipt


def test_current_formal_requires_all_pinned_slices():
    receipt = _current_formal_receipt()
    vrr.validate_formal_receipt(receipt)
    entries = receipt["source_pins"]["entries"]
    entries[-1] = entries[0]
    with pytest.raises(AssertionError, match="pin"):
        vrr.validate_formal_receipt(receipt)


@pytest.mark.parametrize("suite", ["gaussian", "mask"])
@pytest.mark.parametrize("defect", ["missing_script", "no_proof", "no_control", "timeout", "wrong_count"])
def test_current_formal_rejects_incomplete_named_proofs(suite, defect):
    receipt = _current_formal_receipt()
    smt = receipt["suites"]["smt"]
    script = next(s for s in smt["scripts"] if s["script"] == f"verify_{suite}_equiv.py")
    checks = script["checks"]
    if defect == "missing_script":
        smt["scripts"].remove(script)
        smt["caught_negative_controls"] -= sum(row["kind"] == "negative" for row in checks)
    elif defect == "no_proof":
        checks.pop(0)
    elif defect == "no_control":
        checks.pop()
        smt["caught_negative_controls"] -= 1
    elif defect == "timeout":
        checks[0]["status"] = "TIMEOUT"
    else:
        smt["caught_negative_controls"] += 1
    with pytest.raises(AssertionError):
        vrr.validate_formal_receipt(receipt)


@pytest.mark.parametrize("layer", ["structural", "refinement", "boundary", "performance"])
@pytest.mark.parametrize("invalid", [_MISSING, {}, {"passed": True}])
def test_kernelverify_requires_each_layer(layer, invalid):
    receipt = _kernelverify_receipt()
    _change_field(receipt["layers"], layer, invalid)
    with pytest.raises(AssertionError):
        vrr.validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize(("path", "invalid"), [
    ("structural", {"passed": True}), ("layers", _MISSING), ("layers", {}),
    ("layers.structural.pins.checked", 2), ("layers.structural.pins.checked", True),
    ("layers.structural.pins.checked", 1.0), ("layers.structural.pins.entries", []),
    ("layers.structural.lean.exit_code", 1), ("layers.structural.lean.exit_code", False),
    ("layers.structural.lean.axiom_reports", True), ("layers.structural.lean.axiom_reports", 1.0),
    ("layers.structural.lean.errors", _MISSING), ("layers.structural.lean.errors", ["sorryAx"]),
    ("layers.refinement.caught_negative_controls", 2), ("layers.refinement.caught_negative_controls", 3.0),
    ("layers.refinement.scripts", []), ("layers.refinement.scripts.0.script", ""),
    ("layers.refinement.scripts.0.exit_code", 1), ("layers.refinement.scripts.0.passed", False),
    ("layers.boundary.commands", []), ("layers.boundary.commands.0.argv", _MISSING),
    ("layers.boundary.commands.0.exit_code", 1), ("layers.boundary.commands.0.passed", False),
    ("layers.boundary.sanitizer", _MISSING), ("layers.boundary.sanitizer", []),
    ("layers.boundary.sanitizer.passed", 1), ("layers.boundary.sanitizer.exit_code", 1),
    ("layers.boundary.sanitizer.exit_code", 0.0), ("layers.performance.commands", []),
    ("layers.performance.commands.0.argv", "python"), ("layers.performance.commands.0.argv", []),
    ("layers.performance.commands.0.argv", ["perf", 1]), ("layers.performance.commands.0.exit_code", 2),
    ("layers.performance.commands.0.exit_code", False), ("layers.performance.commands.0.passed", False),
])
def test_kernelverify_rejects_invalid_evidence(path, invalid):
    receipt = _kernelverify_receipt()
    _change_field(receipt, path, invalid)
    with pytest.raises(AssertionError):
        vrr.validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize(("flag", "make_receipt"), [
    ("--formal-receipt", _formal_receipt), ("--kernelverify-receipt", _kernelverify_receipt),
])
def test_proof_receipt_cli(flag, make_receipt, tmp_path, capsys):
    path = tmp_path / "receipt.json"
    argv = [flag, str(path)]
    assert vrr.main(argv) != 0  # missing file
    path.write_text("{", encoding="utf-8")
    assert vrr.main(argv) != 0  # malformed JSON
    receipt = make_receipt()
    path.write_text(json.dumps(receipt), encoding="utf-8")
    assert vrr.main(argv) == 0
    capsys.readouterr()
    pins = receipt["source_pins"] if flag == "--formal-receipt" else receipt["layers"]["structural"]["pins"]
    pins["entries"][0]["actual_sha256"] = "0" * 64
    path.write_text(json.dumps(receipt), encoding="utf-8")
    assert vrr.main(argv) != 0
    error = capsys.readouterr().err
    assert str(path) in error and "actual_sha256" in error
