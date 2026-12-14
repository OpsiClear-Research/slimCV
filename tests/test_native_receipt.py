"""Offline native KernelVerify receipts; no prover, toolchain or GPU required."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

from formal.smt.checks import MASK_CONTROLS, MASK_PROOFS
from formal.smt.gaussian_checks import GAUSSIAN_CONTROLS, GAUSSIAN_PROOFS
from tools.verify_release_receipts import validate_kernelverify_receipt


ROOT = Path(__file__).resolve().parents[1]
HOST = "/build/another-checkout"
BINARY = sha256(b"test executable").hexdigest()


def _check(spec):
    kind = spec["kind"]
    row = {
        "name": spec["name"], "kind": kind, "command": spec["command"],
        "passed": True, "exit_code": 0, "executable": "/bin/check", "executable_sha256": BINARY,
        "digest_scope": "direct_command_only", "status": "tested",
    }
    if kind == "llvm":
        names, controls = {
            "gaussian-refinement": (GAUSSIAN_PROOFS, GAUSSIAN_CONTROLS),
            "mask-refinement": (MASK_PROOFS, MASK_CONTROLS),
        }.get(spec["name"], (("equivalence",), ("mutant",)))
        proofs = [{"name": name, "status": "proved", "detail": "UNSAT"} for name in sorted(names)]
        proofs.extend({"name": name, "status": "caught", "detail": "SAT"} for name in sorted(controls))
        row.update(status="proved", result={"passed": True, "checks": proofs})
    elif kind == "performance":
        row.update(status="measured", result={"passed": True, "metrics": {"median_ns": 123}})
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


@pytest.mark.parametrize("filename", ["kernelverify.json", "kernelverify-cuda.json"])
def test_cli_uses_trusted_registry_not_receipt_path(filename, tmp_path):
    receipt = _receipt(filename)
    path = tmp_path / "receipt.json"
    command = [sys.executable, str(ROOT / "tools/verify_release_receipts.py"), "--kernelverify-receipt", str(path)]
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
