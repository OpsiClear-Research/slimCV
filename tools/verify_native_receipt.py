"""Validate native KernelVerify project-check receipts against SlimCV's local registries."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys


_ROOT = Path(__file__).resolve().parents[1]
_REGISTRIES = {
    "slimcv": "kernelverify.json",
    "slimcv-cuda": "kernelverify-cuda.json",
    "slimcv-extensions": "kernelverify-extensions.json",
    "slimcv-vulkan": "kernelverify-vulkan.json",
}
_STATUS = {"llvm": "proved", "boundary": "tested", "sanitizer": "tested", "performance": "measured"}


def _require(value: object, label: str, **fields: object) -> dict:
    if not isinstance(value, dict):
        raise AssertionError(f"{label} must be an object")
    for key, expected in fields.items():
        actual = value.get(key)
        if type(actual) is not type(expected) or actual != expected:
            raise AssertionError(f"{label}.{key} must be {expected!r}")
    return value


def _rows(section: dict, key: str) -> list[dict]:
    rows = section.get(key)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise AssertionError(f"{key} must be a list of objects")
    return rows


def _binary(record: dict, path_key: str, digest_key: str) -> None:
    # These executables belong to the producing host. Never open receipt-supplied paths.
    path, digest = record.get(path_key), record.get(digest_key)
    if not isinstance(path, str) or not path.strip() or "\0" in path:
        raise AssertionError(f"Missing {path_key}")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise AssertionError(f"Invalid {digest_key}")


def _llvm(result: dict, name: str, minimum: int) -> None:
    from formal.smt.c_checks import valid_eikonal_checks, valid_lie_small_la_checks
    from formal.smt.checks import valid_mask_checks
    from formal.smt.cycle5_checks import valid_exact_pred_checks
    from formal.smt.cycle6_checks import valid_mot_kalman_checks, valid_polygon_clip_checks
    from formal.smt.gaussian_checks import valid_gaussian_checks
    from formal.smt.parabolic_checks import valid_parabolic_checks

    checks = _rows(result, "checks")
    validator = {
        "eikonal-quad-refinement": valid_eikonal_checks,
        "exact-predicates-refinement": valid_exact_pred_checks,
        "gaussian-refinement": valid_gaussian_checks,
        "lie-small-la-refinement": valid_lie_small_la_checks,
        "mask-refinement": valid_mask_checks,
        "mot-kalman-refinement": valid_mot_kalman_checks,
        "parabolic-refinement": valid_parabolic_checks,
        "polygon-clip-refinement": valid_polygon_clip_checks,
    }.get(name)
    if validator is not None and not validator(checks, native=True):
        raise AssertionError(f"{name}: missing or invalid named proofs or negative controls")
    proved = False
    caught = set()
    for claim in checks:
        label, status = claim.get("name"), claim.get("status")
        if not isinstance(label, str) or not label.strip() or "\0" in label or not isinstance(claim.get("detail"), str):
            raise AssertionError(f"{name}: invalid LLVM obligation")
        if status == "proved":
            proved = True
        elif status == "caught":
            if label in caught:
                raise AssertionError(f"{name}: duplicate negative control {label}")
            caught.add(label)
        elif status != "tested":
            raise AssertionError(f"{name}: unresolved LLVM obligation {label}")
    if not proved or len(caught) < minimum:
        raise AssertionError(f"{name}: expected a positive proof and at least {minimum} caught negative controls")


def _metric(metrics: dict, name: str, key: str) -> float:
    value = metrics.get(key)
    if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
        raise AssertionError(f"{name}: {key} must be a finite positive number")
    return value


def _performance(result: dict, name: str) -> None:
    metrics = result.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise AssertionError(f"{name}: missing performance metrics")
    if name == "avx2-kernels-perf":
        keys = ("bool_speedup", "poly_speedup", "sgm_speedup", "fast9_speedup",
                "orient2d_filter_speedup", "dis_stats_speedup", "dram_bw_gbs", "peak_avx2_gops")
        for key in keys:
            _metric(metrics, name, key)
        if len(metrics) != len(keys):
            raise AssertionError(f"{name}: unexpected performance metrics")
    elif name == "extensions-perf-cpu":
        from formal.verify_extensions_perf import EXTRA_CASES
        from formal.verify_pipeline_perf import POLICY

        modules = json.loads((_ROOT / "spec/extensions.json").read_bytes())["modules"]
        cases = (*modules, *EXTRA_CASES)
        limit = POLICY["max_baseline_ratio"]
        for case in cases:
            median = _metric(metrics, name, f"{case}_median_ns")
            baseline = _metric(metrics, name, f"{case}_baseline_ns")
            ratio = _metric(metrics, name, f"{case}_ratio")
            actual = median / baseline
            # KernelVerify can round the serialized ratio to six decimal places.
            if not math.isclose(ratio, actual, rel_tol=1e-6, abs_tol=1e-6):
                raise AssertionError(f"{name}: inconsistent {case}_ratio")
            if ratio > limit or actual > limit:
                raise AssertionError(f"{name}: {case}_ratio exceeds {limit}")
        if len(metrics) != 3 * len(cases):
            raise AssertionError(f"{name}: unexpected performance metrics")


def _project_checks(receipt: dict, checks: list[dict]) -> None:
    project = _require(receipt.get("project_checks"), "project_checks", passed=True, skipped=0)
    if project.get("status") == "skipped":
        raise AssertionError("Project checks were skipped")
    remaining = {check["name"]: check for check in checks}
    for row in _rows(project, "checks"):
        name = row.get("name")
        if not isinstance(name, str) or name not in remaining:
            raise AssertionError(f"Unexpected or duplicate project check {name!r}")
        check = remaining.pop(name)
        kind = check["kind"]
        if kind not in _STATUS:
            raise AssertionError(f"{name}: unsupported project check kind {kind}")
        _require(row, name, kind=kind, command=check["command"], status=_STATUS[kind], passed=True,
                 exit_code=0, digest_scope="direct_command_only")
        _binary(row, "executable", "executable_sha256")
        if kind == "llvm":
            result = _require(row.get("result"), f"{name}.result", passed=True)
            _llvm(result, name, check.get("require_negative_controls", 1))
        elif kind == "performance":
            result = _require(row.get("result"), f"{name}.result", passed=True)
            _performance(result, name)
    if remaining:
        raise AssertionError(f"Missing project checks: {', '.join(remaining)}")


def _source_digest(pin: dict) -> str:
    # KernelVerify hashes complete LF-terminated lines, not just the marker substring.
    source = (_ROOT / pin["source_file"]).read_bytes().replace(b"\r\n", b"\n")
    if not source.endswith(b"\n"):
        source = source.removesuffix(b"\r") + b"\n"
    start, end = pin["start_marker"].encode(), pin["end_marker"].encode()
    first = source.find(start)
    if first < 0 or source.find(start, first + 1) >= 0:
        raise AssertionError(f"{pin['theorem']}: missing or ambiguous start marker")
    last = first if start == end else source.find(end, first + len(start))
    if last < 0:
        raise AssertionError(f"{pin['theorem']}: missing end marker")
    begin = source.rfind(b"\n", 0, first) + 1
    stop = source.index(b"\n", last + len(end) - 1) + 1
    return sha256(memoryview(source)[begin:stop]).hexdigest()


def _structural(receipt: dict, registry: dict) -> None:
    specs = registry.get("lean_theorems", [])
    layer = _require(receipt.get("layer1_structural"), "layer1_structural", passed=True,
                     lean_toolchain_status="checked" if specs else "not_required")
    pins, audits = _rows(layer, "pins"), _rows(layer, "lean_audits")
    if len(pins) != len(specs) or len(audits) != (1 if specs else 0):
        raise AssertionError("Lean pins or audits do not match the registry")
    if not specs:
        return

    # Native source and audit paths are rooted at the checkout on the producing host.
    root = receipt.get("repo_root")
    if not isinstance(root, str) or not root.startswith("/"):
        raise AssertionError("Missing native repo_root")
    host = PurePosixPath(root)
    axioms = registry["lean_axioms_file"]
    audit_file = str(host / axioms)
    audit = _require(audits[0], "Lean audit", passed=True, status="proved", exit_code=0,
                     axioms_file=audit_file, axioms_sha256=sha256((_ROOT / axioms).read_bytes()).hexdigest())
    reports = audit.get("axiom_reports")
    if type(reports) is not int or reports < len({spec["theorem"] for spec in specs}):
        raise AssertionError("Insufficient Lean axiom_reports for the registered theorems")
    for tool in ("lean", "lake"):
        _binary(audit, f"{tool}_launcher", f"{tool}_launcher_sha256")
    lean_digests = {}
    for pin, spec in zip(pins, specs):
        theorem, lean = spec["theorem"], spec["lean_file"]
        if lean not in lean_digests:
            lean_digests[lean] = sha256((_ROOT / lean).read_bytes()).hexdigest()
        _require(pin, theorem, theorem=theorem, pin_verified=True, lean_file=lean,
                 lean_sha256=lean_digests[lean], axioms_file=audit_file,
                 source_file=str(host / spec["source_file"]), start_marker=spec["start_marker"],
                 end_marker=spec["end_marker"], sha256=spec["sha256"])
        if _source_digest(spec) != spec["sha256"]:
            raise AssertionError(f"{theorem}: pinned source region changed")


def validate_native_receipt(receipt: dict) -> None:
    """Require a complete, unskipped run of the named local project registry."""
    _require(receipt, "receipt", schema="kernelverify.receipt.v1", all_passed=True, skipped=[], target_archs=[])
    name = receipt.get("registry")
    if not isinstance(name, str) or name not in _REGISTRIES:
        raise AssertionError(f"Unknown SlimCV registry: {name!r}")
    raw = (_ROOT / _REGISTRIES[name]).read_bytes()
    _require(receipt, "receipt", registry_sha256=sha256(raw).hexdigest())
    registry = _require(json.loads(raw), "registry", name=name)
    checks = registry.get("checks")
    kernel_fields = ("cuda_error", "layer2_refinement", "layer3_boundary", "layer4_performance")
    if not checks or registry.get("kernels") or any(key in receipt for key in kernel_fields):
        raise AssertionError("Expected a project-only SlimCV registry and receipt")
    _binary(receipt, "verifier_path", "verifier_sha256")
    _require(receipt.get("contract"), "contract", passed=True, checked_checks=len(checks), checked_kernels=0,
             checked_mutations=0, checked_pins=len(registry.get("lean_theorems", [])))
    _project_checks(receipt, checks)
    _structural(receipt, registry)
