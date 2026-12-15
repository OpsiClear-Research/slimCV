"""Offline native KernelVerify receipts; no prover, toolchain or GPU required."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

from formal.smt.c_checks import EIKONAL_CONTROLS, EIKONAL_PROOFS, LIE_SMALL_LA_CONTROLS, LIE_SMALL_LA_PROOFS
from formal.smt.checks import MASK_CONTROLS, MASK_PROOFS
from formal.smt.cycle5_checks import EXACT_PRED_CONTROLS, EXACT_PRED_PROOFS
from formal.smt.cycle6_checks import MOT_KALMAN_CONTROLS, MOT_KALMAN_PROOFS, POLYGON_CLIP_CONTROLS, POLYGON_CLIP_PROOFS
from formal.smt.gaussian_checks import GAUSSIAN_CONTROLS, GAUSSIAN_PROOFS
from formal.smt.parabolic_checks import PARABOLIC_CONTROLS, PARABOLIC_PROOFS
from formal.verify_extensions_perf import EXTRA_CASES
from tools.verify_release_receipts import validate_kernelverify_receipt


ROOT = Path(__file__).resolve().parents[1]
HOST = "/build/another-checkout"
BINARY = sha256(b"test executable").hexdigest()
BINARY64_CHECKS = {
    "eikonal-quad-refinement": (EIKONAL_PROOFS, EIKONAL_CONTROLS),
    "exact-predicates-refinement": (EXACT_PRED_PROOFS, EXACT_PRED_CONTROLS),
    "lie-small-la-refinement": (LIE_SMALL_LA_PROOFS, LIE_SMALL_LA_CONTROLS),
    "mot-kalman-refinement": (MOT_KALMAN_PROOFS, MOT_KALMAN_CONTROLS),
    "polygon-clip-refinement": (POLYGON_CLIP_PROOFS, POLYGON_CLIP_CONTROLS),
}
LLVM_CHECKS = {
    **BINARY64_CHECKS,
    "gaussian-refinement": (GAUSSIAN_PROOFS, GAUSSIAN_CONTROLS),
    "mask-refinement": (MASK_PROOFS, MASK_CONTROLS),
    "parabolic-refinement": (PARABOLIC_PROOFS, PARABOLIC_CONTROLS),
}
AVX2_METRICS = {
    "bool_speedup": 3.1, "poly_speedup": 2.4, "sgm_speedup": 3.2, "fast9_speedup": 1.9,
    "orient2d_filter_speedup": 1.8, "dis_stats_speedup": 2.1, "dram_bw_gbs": 25.7, "peak_avx2_gops": 87.2,
}
EXTENSION_MODULES = json.loads((ROOT / "spec/extensions.json").read_bytes())["modules"]
EXTENSION_CASES = (*EXTENSION_MODULES, *EXTRA_CASES)


def _extension_metrics(cases):
    return {
        f"{case}_{suffix}": value
        for case in cases
        for suffix, value in (("median_ns", 125), ("baseline_ns", 100), ("ratio", 1.25))
    }


def _metrics(name):
    if name == "avx2-kernels-perf":
        return AVX2_METRICS.copy()
    if name == "extensions-perf-cpu":
        return _extension_metrics(EXTENSION_CASES)
    return {"median_ns": 123}


def _check(spec):
    kind = spec["kind"]
    row = {
        "name": spec["name"], "kind": kind, "command": spec["command"],
        "passed": True, "exit_code": 0, "executable": "/bin/check", "executable_sha256": BINARY,
        "digest_scope": "direct_command_only", "status": "tested",
    }
    if kind == "llvm":
        names, controls = LLVM_CHECKS.get(spec["name"], (("equivalence",), ("mutant",)))
        proofs = [{"name": name, "status": "proved", "detail": "UNSAT"} for name in sorted(names)]
        proofs.extend({"name": name, "status": "caught", "detail": "SAT"} for name in sorted(controls))
        row.update(status="proved", result={"passed": True, "checks": proofs})
    elif kind == "performance":
        row.update(status="measured", result={"passed": True, "metrics": _metrics(spec["name"])})
    return row


def _receipt(filename="kernelverify.json"):
    raw = (ROOT / filename).read_bytes()
    registry = json.loads(raw)
    checks = [_check(spec) for spec in registry["checks"]]
    pins, audits = [], []
    if "lean_axioms_file" in registry:
        axioms = registry["lean_axioms_file"]
        for spec in registry["lean_theorems"]:
            pins.append({**spec, "pin_verified": True, "source_file": f"{HOST}/{spec['source_file']}",
                         "lean_sha256": sha256((ROOT / spec["lean_file"]).read_bytes()).hexdigest(),
                         "axioms_file": f"{HOST}/{axioms}"})
        audits.append({
            "passed": True, "status": "proved", "exit_code": 0, "axiom_reports": len(pins),
            "axioms_file": f"{HOST}/{axioms}", "axioms_sha256": sha256((ROOT / axioms).read_bytes()).hexdigest(),
            "lean_launcher": "/bin/lean", "lean_launcher_sha256": BINARY,
            "lake_launcher": "/bin/lake", "lake_launcher_sha256": BINARY,
        })
    return {
        "schema": "kernelverify.receipt.v1", "all_passed": True, "skipped": [], "target_archs": [],
        "registry": registry["name"], "registry_path": f"{HOST}/{filename}", "repo_root": HOST,
        "registry_sha256": sha256(raw).hexdigest(), "verifier_path": "/bin/kernelverify", "verifier_sha256": BINARY,
        "contract": {"passed": True, "checked_pins": len(pins), "checked_checks": len(checks),
                     "checked_mutations": 0, "checked_kernels": 0},
        "project_checks": {"passed": True, "skipped": 0, "checks": checks},
        "layer1_structural": {"passed": True, "lean_toolchain_status": "checked" if audits else "not_required",
                              "pins": pins, "lean_audits": audits},
    }


@pytest.mark.parametrize("filename", [
    "kernelverify.json", "kernelverify-cuda.json", "kernelverify-vulkan.json", "kernelverify-extensions.json",
])
def test_cli_uses_trusted_registry_not_receipt_path(filename, tmp_path):
    receipt = _receipt(filename)
    path = tmp_path / "receipt.json"
    command = [sys.executable, "-S", str(ROOT / "tools/verify_release_receipts.py"), "--kernelverify-receipt", str(path)]
    path.write_text(json.dumps(receipt), encoding="utf-8")
    subprocess.run(command, cwd=tmp_path, check=True)

    # A consistent receipt for a reduced registry is not a release receipt.
    reduced = json.loads((ROOT / filename).read_bytes())
    reduced["checks"].pop()
    forged = tmp_path / filename
    forged.write_text(json.dumps(reduced), encoding="utf-8")
    receipt["registry_path"] = str(forged)
    receipt["registry_sha256"] = sha256(forged.read_bytes()).hexdigest()
    receipt["contract"]["checked_checks"] -= 1
    receipt["project_checks"]["checks"].pop()
    path.write_text(json.dumps(receipt), encoding="utf-8")
    failed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert failed.returncode == 1 and "registry_sha256" in failed.stderr


@pytest.mark.parametrize(("section", "change"), [
    (None, {"all_passed": 1}), (None, {"registry": "other"}), (None, {"registry": []}),
    (None, {"skipped": ["project: gaussian-perf-cuda"]}), (None, {"cuda_error": "failed"}),
    ("contract", {"checked_pins": False}), ("contract", {"checked_checks": 0}),
    ("project_checks", {"passed": False}), ("project_checks", {"skipped": 1}),
    ("project_checks", {"status": "skipped"}), (None, {"layer2_refinement": {"passed": False}}),
    ("layer1_structural", {"passed": False}), ("layer1_structural", {"pins": [{}]}),
])
def test_native_rejects_inconsistent_summary(section, change):
    receipt = _receipt("kernelverify-cuda.json")
    (receipt[section] if section else receipt).update(change)
    with pytest.raises(AssertionError):
        validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize("damage", ["optional", "skipped", "failed", "missing"])
def test_vulkan_requires_successful_forced_native_execution(damage):
    receipt = _receipt("kernelverify-vulkan.json")
    checks = receipt["project_checks"]["checks"]
    native = next(row for row in checks if row["name"] == "vulkan-native")
    if damage == "optional":
        native["command"].remove("--vulkan-only")
    elif damage == "skipped":
        native["status"] = "skipped"
    elif damage == "failed":
        native["exit_code"] = 1
    else:
        checks.remove(native)
    with pytest.raises(AssertionError, match="vulkan-native"):
        validate_kernelverify_receipt(receipt)


def test_project_checks_must_cover_each_name_once():
    receipt = _receipt("kernelverify-cuda.json")
    checks = receipt["project_checks"]["checks"]
    checks.reverse()
    validate_kernelverify_receipt(receipt)
    checks.pop()
    with pytest.raises(AssertionError, match="Missing project checks"):
        validate_kernelverify_receipt(receipt)
    checks.append(checks[0])
    with pytest.raises(AssertionError, match="duplicate"):
        validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize("change", [
    {"name": "unregistered"}, {"kind": "boundary"}, {"command": ["true"]}, {"status": "tested"},
    {"status": "skipped"}, {"passed": 1}, {"exit_code": False}, {"exit_code": 1}, {"executable_sha256": "g" * 64},
    {"result": {"passed": True, "metrics": {}}}, {"result": {"passed": False, "metrics": {"ms": 2}}},
])
def test_measured_check_cannot_be_downgraded(change):
    receipt = _receipt("kernelverify-cuda.json")
    next(row for row in receipt["project_checks"]["checks"] if row["kind"] == "performance").update(change)
    with pytest.raises(AssertionError):
        validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize("key", AVX2_METRICS)
def test_avx2_requires_each_kernel_and_calibration(key):
    receipt = _receipt()
    row = next(r for r in receipt["project_checks"]["checks"] if r["name"] == "avx2-kernels-perf")
    metrics = row["result"]["metrics"]
    metrics["unrelated"] = metrics.pop(key)
    with pytest.raises(AssertionError, match=key):
        validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize("key, value", [
    ("sgm_speedup", False), ("fast9_speedup", "2.5"), ("dram_bw_gbs", float("inf")), ("peak_avx2_gops", 0),
])
def test_avx2_rejects_invalid_measurements(key, value):
    receipt = _receipt()
    row = next(r for r in receipt["project_checks"]["checks"] if r["name"] == "avx2-kernels-perf")
    row["result"]["metrics"][key] = value
    with pytest.raises(AssertionError, match=key):
        validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize("case", EXTENSION_CASES)
def test_extensions_require_each_case(case):
    receipt = _receipt("kernelverify-extensions.json")
    metrics = receipt["project_checks"]["checks"][0]["result"]["metrics"]
    metrics["other_median_ns"] = metrics.pop(f"{case}_median_ns")
    with pytest.raises(AssertionError, match=case):
        validate_kernelverify_receipt(receipt)


def test_extensions_reject_seven_module_receipt():
    receipt = _receipt("kernelverify-extensions.json")
    receipt["project_checks"]["checks"][0]["result"]["metrics"] = _extension_metrics(EXTENSION_MODULES)
    with pytest.raises(AssertionError, match="fft_prime"):
        validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize("case", EXTRA_CASES)
def test_extensions_reject_regression_hidden_by_rounded_ratio(case):
    receipt = _receipt("kernelverify-extensions.json")
    metrics = receipt["project_checks"]["checks"][0]["result"]["metrics"]
    metrics[f"{case}_median_ns"] = 125.00001
    with pytest.raises(AssertionError, match=f"{case}_ratio exceeds"):
        validate_kernelverify_receipt(receipt)


def test_extensions_accept_rounded_ratios_and_improvements():
    receipt = _receipt("kernelverify-extensions.json")
    metrics = receipt["project_checks"]["checks"][0]["result"]["metrics"]
    metrics.update(fft_median_ns=80, fft_baseline_ns=900, fft_ratio=0.088889)
    validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize("change", [
    {"fft_median_ns": -1}, {"fft_baseline_ns": 0}, {"fft_ratio": True},
    {"fft_ratio": float("nan")}, {"fft_baseline_ns": float("inf")}, {"fft_ratio": 1.0},
    {"fft_median_ns": 126, "fft_ratio": 1.26}, {"fft_median_ns": 125.00001},
])
def test_extensions_reject_invalid_or_regressed_measurements(change):
    receipt = _receipt("kernelverify-extensions.json")
    metrics = receipt["project_checks"]["checks"][0]["result"]["metrics"]
    metrics.update(change)
    with pytest.raises(AssertionError, match="fft"):
        validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "no-proof", "unknown", "failed"])
def test_proof_and_control_thresholds_are_per_check(damage):
    receipt = _receipt()
    results = [row["result"] for row in receipt["project_checks"]["checks"] if row["kind"] == "llvm"]
    result = max(results, key=lambda r: len(r["checks"]))
    claims = result["checks"]
    if damage == "missing":
        claims.pop()
    elif damage == "duplicate":
        claims[-1] = claims[-2]
    elif damage == "no-proof":
        claims[0]["status"] = "tested"
    elif damage == "unknown":
        claims.append({"name": "unresolved", "status": "unknown", "detail": "timeout"})
    else:
        result["passed"] = False
    with pytest.raises(AssertionError):
        validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize(("name", "obligation"), [
    (name, obligation) for name, (proofs, controls) in BINARY64_CHECKS.items()
    for obligation in sorted(proofs | controls)
])
def test_binary64_refinement_requires_named_proofs_and_controls(name, obligation):
    receipt = _receipt()
    row = next(r for r in receipt["project_checks"]["checks"] if r["name"] == name)
    claim = next(c for c in row["result"]["checks"] if c["name"] == obligation)
    claim["name"] = "unrelated"
    with pytest.raises(AssertionError, match=name):
        validate_kernelverify_receipt(receipt)


def test_native_gaussian_requires_paired_vertical_window():
    receipt = _receipt()
    row = next(r for r in receipt["project_checks"]["checks"] if r["name"] == "gaussian-refinement")
    claims = row["result"]["checks"]
    row["result"]["checks"] = [c for c in claims if c["name"] != "gaussian.vertical_pair.9"]
    with pytest.raises(AssertionError, match="gaussian-refinement"):
        validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize("filename", ["kernelverify.json", "kernelverify-cuda.json"])
@pytest.mark.parametrize("status", ["proved", "caught"])
def test_unrelated_claim_cannot_replace_a_named_mask_obligation(filename, status):
    receipt = _receipt(filename)
    row = next(r for r in receipt["project_checks"]["checks"] if r["name"] == "mask-refinement")
    claim = next(claim for claim in row["result"]["checks"] if claim["status"] == status)
    claim["name"] = "unrelated"
    with pytest.raises(AssertionError, match="mask-refinement"):
        validate_kernelverify_receipt(receipt)


@pytest.mark.parametrize(("section", "change"), [
    ("pins", {"pin_verified": 1}), ("pins", {"sha256": BINARY}), ("pins", {"lean_sha256": BINARY}),
    ("pins", {"source_file": "/other/src/execution.cpp"}), ("pins", {"start_marker": ""}),
    ("pins", {"theorem": "different_theorem"}), ("lean_audits", {"status": "skipped"}),
    ("lean_audits", {"exit_code": False}), ("lean_audits", {"axioms_sha256": BINARY}),
    ("lean_audits", {"axiom_reports": 0}),
])
def test_native_lean_evidence_is_bound_to_the_registered_sources(section, change):
    receipt = _receipt()
    receipt["layer1_structural"][section][0].update(change)
    with pytest.raises(AssertionError):
        validate_kernelverify_receipt(receipt)
