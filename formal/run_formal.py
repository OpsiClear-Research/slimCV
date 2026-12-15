"""Unified runner for SlimCV's Basis formal verification layer (Lean 4 + LLVM-IR/Z3 + source pins)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

if __package__:
    from .smt.c_checks import (
        valid_eikonal_checks,
        valid_fast_checks,
        valid_lie_small_la_checks,
        valid_lifting_checks,
        valid_sgm_checks,
    )
    from .smt.checks import valid_mask_checks
    from .smt.cycle5_checks import (
        EXACT_PRED_CONTROLS,
        EXACT_PRED_PROOFS,
        VULKAN_DISPATCH_CONTROLS,
        VULKAN_DISPATCH_PROOFS,
        valid_exact_pred_checks,
        valid_vulkan_dispatch_checks,
    )
    from .smt.cycle6_checks import (
        MOT_KALMAN_CONTROLS,
        MOT_KALMAN_PROOFS,
        POLYGON_CLIP_CONTROLS,
        POLYGON_CLIP_PROOFS,
        valid_mot_kalman_checks,
        valid_polygon_clip_checks,
    )
    from .smt.gaussian_checks import valid_gaussian_checks
    from .smt.parabolic_checks import valid_parabolic_checks
else:
    from smt.c_checks import (
        valid_eikonal_checks,
        valid_fast_checks,
        valid_lie_small_la_checks,
        valid_lifting_checks,
        valid_sgm_checks,
    )
    from smt.checks import valid_mask_checks
    from smt.cycle5_checks import (
        EXACT_PRED_CONTROLS,
        EXACT_PRED_PROOFS,
        VULKAN_DISPATCH_CONTROLS,
        VULKAN_DISPATCH_PROOFS,
        valid_exact_pred_checks,
        valid_vulkan_dispatch_checks,
    )
    from smt.cycle6_checks import (
        MOT_KALMAN_CONTROLS,
        MOT_KALMAN_PROOFS,
        POLYGON_CLIP_CONTROLS,
        POLYGON_CLIP_PROOFS,
        valid_mot_kalman_checks,
        valid_polygon_clip_checks,
    )
    from smt.gaussian_checks import valid_gaussian_checks
    from smt.parabolic_checks import valid_parabolic_checks


ROOT = Path(__file__).resolve().parents[1]
SMT_VERIFIERS = {
    "verify_resize_cast.py": None,
    "verify_fft_angle.py": None,
    "verify_simd_equiv.py": None,
    "verify_gaussian_equiv.py": valid_gaussian_checks,
    "verify_mask_equiv.py": valid_mask_checks,
    "verify_parabolic_equiv.py": valid_parabolic_checks,
    "verify_eikonal_quad.py": valid_eikonal_checks,
    "verify_sgm_simd.py": valid_sgm_checks,
    "verify_fast_simd.py": valid_fast_checks,
    "verify_lifting_53.py": valid_lifting_checks,
    "verify_lie_small_la.py": valid_lie_small_la_checks,
    "verify_exact_predicates.py": valid_exact_pred_checks,
    "verify_vulkan_dispatch.py": valid_vulkan_dispatch_checks,
    "verify_mot_kalman.py": valid_mot_kalman_checks,
    "verify_polygon_clip.py": valid_polygon_clip_checks,
}
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
AXIOM_LINE_RE = re.compile(r"depends on axioms:\s*\[([^\]]*)\]")


def _with_elan_path(env: dict[str, str]) -> dict[str, str]:
    out = dict(env)
    elan_bin = Path.home() / ".elan" / "bin"
    if elan_bin.is_dir():
        sep = os.pathsep
        out["PATH"] = f"{elan_bin}{sep}{out.get('PATH', '')}"
    return out


def _resolve_exec(override_var: str, name: str, env: dict[str, str]) -> str | None:
    override = env.get(override_var)
    # Keep relative overrides valid after changing cwd, without resolving elan launcher symlinks.
    exe = override if override and Path(override).is_file() else shutil.which(override or name, path=env.get("PATH"))
    return os.path.abspath(exe) if exe else None


def _probe_version(exe: str | None, args: list[str], env: dict[str, str], *, cwd: Path | None = None) -> str | None:
    if not exe:
        return None
    try:
        proc = subprocess.run([exe, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode:
        return None
    lines = (proc.stdout.strip() or proc.stderr.strip()).splitlines()
    return lines[0].strip() if lines else None


def valid_lean_tool_version(tool: str, version: object) -> bool:
    """Accept Lean and Lake version banners, not launcher diagnostics or availability markers."""
    return isinstance(version, str) and re.match(rf"{tool}\s+\(?(?:version\s+)?\d+\.\d+", version, re.I) is not None


def verify_source_pins(repo_root: Path, pins_path: Path) -> dict[str, Any]:
    """Fail if verified C++ source slices drifted from formal/source_pins.json."""
    if not pins_path.is_file():
        return {"passed": False, "error": f"Missing source pins file: {pins_path}", "entries": []}
    data = json.loads(pins_path.read_text(encoding="utf-8"))
    entries = []
    all_ok = True
    for pin in data.get("pins", []):
        rel = pin["path"]
        target = repo_root / rel
        if not target.is_file():
            entries.append({"path": rel, "lean_module": pin.get("lean_module"), "matched": False, "reason": "file_missing"})
            all_ok = False
            continue
        text = target.read_text(encoding="utf-8").replace("\r\n", "\n")
        start = pin["start_marker"]
        end = pin["end_marker"]
        if text.count(start) != 1:
            entries.append({"path": rel, "lean_module": pin.get("lean_module"), "matched": False, "reason": "start_marker_missing_or_ambiguous"})
            all_ok = False
            continue
        i = text.index(start)
        j = text.find(end, i)
        if j < 0:
            entries.append({"path": rel, "lean_module": pin.get("lean_module"), "matched": False, "reason": "end_marker_missing"})
            all_ok = False
            continue
        region = text[i : j + len(end)]
        actual_hash = hashlib.sha256(region.encode("utf-8")).hexdigest()
        matched = actual_hash == pin["sha256"]
        if not matched:
            all_ok = False
        entries.append({
            "path": rel,
            "lean_module": pin.get("lean_module"),
            "expected_sha256": pin["sha256"],
            "actual_sha256": actual_hash,
            "matched": matched,
        })
    return {"passed": all_ok and bool(entries), "entries": entries}


def _check_axioms_output(output: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if "sorryAx" in output or re.search(r"\bdeclaration uses ['`]?sorry\b", output):
        errors.append("Found forbidden sorry / sorryAx in Lean verification output")
    matches = AXIOM_LINE_RE.findall(output)
    for raw in matches:
        used = {tok.strip() for tok in raw.split(",") if tok.strip()}
        disallowed = sorted(used - ALLOWED_AXIOMS)
        if disallowed:
            errors.append(f"Disallowed Lean axioms: {disallowed}")
    return len(errors) == 0, errors


def run_lean_suite(lean_dir: Path, env: dict[str, str], require_tools: bool) -> dict[str, Any]:
    t0 = time.monotonic()
    lake = _resolve_exec("SLIMCV_FORMAL_LAKE", "lake", env)
    lean = _resolve_exec("SLIMCV_FORMAL_LEAN", "lean", env) if env.get("SLIMCV_FORMAL_LEAN") else "lean"
    if not lake or not lean:
        status = "failed" if require_tools else "skipped_missing_tool"
        return {
            "status": status,
            "passed": not require_tools,
            "reason": "Missing lean or lake binary on PATH",
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }
    if not lean_dir.is_dir():
        return {
            "status": "failed",
            "passed": False,
            "reason": f"Missing Lean directory: {lean_dir}",
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }

    # Elan selects the toolchain from the working directory. Ask Lake for the same
    # Lean that will run the axiom audit, not an unrelated launcher on the host PATH.
    lean_args = ["env", lean]
    versions = {}
    for tool, args in (("lake", ["--version"]), ("lean", [*lean_args, "--version"])):
        version = _probe_version(lake, args, env, cwd=lean_dir)
        versions[tool] = version if valid_lean_tool_version(tool, version) else None
    missing = [tool for tool, version in versions.items() if not version]
    if missing:
        return {
            "status": "failed" if require_tools else "skipped_missing_tool",
            "passed": not require_tools,
            "reason": f"Missing tool version: {', '.join(missing)}",
            "tools": versions,
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }

    build = subprocess.run([lake, "build"], cwd=str(lean_dir), env=env, capture_output=True, text=True)
    build_out = (build.stdout or "") + "\n" + (build.stderr or "")
    if build.returncode != 0 or "sorry" in build_out.lower():
        return {
            "status": "failed",
            "passed": False,
            "exit_code": build.returncode,
            "reason": "lake build failed or reported sorry warning",
            "tools": versions,
            "output_tail": build_out.strip()[-1200:],
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }

    axioms = subprocess.run(
        [lake, *lean_args, "SlimCVProofs/AxiomsCheck.lean"],
        cwd=str(lean_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    ax_out = (axioms.stdout or "") + "\n" + (axioms.stderr or "")
    ax_ok, ax_errors = _check_axioms_output(ax_out)
    ok = axioms.returncode == 0 and ax_ok
    return {
        "status": "passed" if ok else "failed",
        "passed": ok,
        "exit_code": axioms.returncode,
        "tools": versions,
        "axiom_reports": len(AXIOM_LINE_RE.findall(ax_out)),
        "errors": ax_errors,
        "output_tail": ax_out.strip()[-1200:],
        "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
    }


def _parse_json_stdout(stdout: str) -> dict[str, Any] | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
    return None


def run_smt_suite(smt_dir: Path, env: dict[str, str], require_tools: bool) -> dict[str, Any]:
    t0 = time.monotonic()
    clang = _resolve_exec("SLIMCV_FORMAL_CLANG", "clang++", env)
    try:
        import z3  # type: ignore
        z3_ver = z3.get_version_string()
    except ImportError:
        z3_ver = None

    if not clang or not z3_ver:
        status = "failed" if require_tools else "skipped_missing_tool"
        return {
            "status": status,
            "passed": not require_tools,
            "reason": f"Missing required SMT tool (clang++={clang!r}, z3={z3_ver!r})",
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }

    scripts = [smt_dir / name for name in SMT_VERIFIERS]
    missing = [str(s) for s in scripts if not s.is_file()]
    if missing:
        return {
            "status": "failed",
            "passed": False,
            "reason": f"Missing SMT verifier scripts: {missing}",
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }

    results = []
    all_ok = True
    caught_negatives = 0
    original_controls = 0
    child_env = dict(env)
    child_env["SLIMCV_FORMAL_CLANG"] = clang
    for script in scripts:
        proc = subprocess.run(
            [sys.executable, str(script), "--json"],
            cwd=str(ROOT),
            env=child_env,
            capture_output=True,
            text=True,
        )
        payload = _parse_json_stdout(proc.stdout or "")
        checks = payload.get("checks", []) if isinstance(payload, dict) else []
        script_ok = proc.returncode == 0 and isinstance(payload, dict) and payload.get("passed") is True
        if not isinstance(checks, list) or not all(isinstance(row, dict) for row in checks):
            checks = []
            script_ok = False
        caught = sum(1 for c in checks if c.get("status") == "CAUGHT")
        validator = SMT_VERIFIERS[script.name]
        if validator is None:
            original_controls += caught
        else:
            script_ok = script_ok and validator(checks)
        caught_negatives += caught
        if not script_ok:
            all_ok = False
        results.append({
            "script": script.name,
            "exit_code": proc.returncode,
            "passed": script_ok,
            "checks": checks,
            "stderr_tail": (proc.stderr or "").strip()[-600:],
        })

    if not original_controls:  # Named suites cannot replace the original independent control gate.
        all_ok = False
    return {
        "status": "passed" if all_ok else "failed",
        "passed": all_ok,
        "scripts": results,
        "caught_negative_controls": caught_negatives,
        "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true", help="Run Lean 4 core proofs & source-pin checks")
    parser.add_argument("--smt", action="store_true", help="Run Clang LLVM-IR -> Z3 SMT verifiers")
    parser.add_argument("--all", action="store_true", help="Run both Lean 4 and LLVM-IR/Z3 suites (default)")
    tool_mode = parser.add_mutually_exclusive_group()
    tool_mode.add_argument("--require-tools", action="store_true", help="Fail if Lean/Clang/Z3 tools are unavailable (default)")
    tool_mode.add_argument("--optional-tools", action="store_true", help="Mark missing tools as skipped_missing_tool instead of failing")
    parser.add_argument("--receipt", type=Path, default=None, help="Optional JSON receipt output path")
    args = parser.parse_args(argv)

    run_lean = args.lean or args.all or (not args.lean and not args.smt)
    run_smt = args.smt or args.all or (not args.lean and not args.smt)
    require_tools = not args.optional_tools

    env = _with_elan_path(dict(os.environ))
    repo_root = Path(env.get("SLIMCV_FORMAL_REPO_ROOT", str(ROOT)))
    lean_dir = Path(env.get("SLIMCV_FORMAL_LEAN_DIR", str(repo_root / "formal" / "lean")))
    smt_dir = Path(env.get("SLIMCV_FORMAL_SMT_DIR", str(repo_root / "formal" / "smt")))
    pins_path = Path(env.get("SLIMCV_FORMAL_PINS", str(repo_root / "formal" / "source_pins.json")))

    pin_res = verify_source_pins(repo_root, pins_path) if run_lean else {"passed": True, "skipped": True, "entries": []}
    lean_res = run_lean_suite(lean_dir, env, require_tools) if run_lean else {"status": "not_selected", "passed": True}
    lean_tools = lean_res.pop("tools", {})
    smt_res = run_smt_suite(smt_dir, env, require_tools) if run_smt else {"status": "not_selected", "passed": True}

    overall_passed = bool(pin_res["passed"] and lean_res["passed"] and smt_res["passed"])

    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    except (OSError, subprocess.SubprocessError):
        git_head = "unknown"

    try:
        import z3  # type: ignore
        z3_version = z3.get_version_string()
    except ImportError:
        z3_version = None

    receipt: dict[str, Any] = {
        "schema_version": 2,
        "framework": "Basis",
        "git_head": git_head,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "require_tools": require_tools,
        "tools": {
            "lean": lean_tools.get("lean"),
            "lake": lean_tools.get("lake"),
            "clang++": _probe_version(_resolve_exec("SLIMCV_FORMAL_CLANG", "clang++", env), ["--version"], env),
            "z3": z3_version,
        },
        "source_pins": pin_res,
        "suites": {
            "lean": lean_res,
            "smt": smt_res,
        },
        "passed": overall_passed,
    }

    if args.receipt is not None:
        _atomic_write_json(args.receipt, receipt)

    print(json.dumps({
        "passed": overall_passed,
        "pins_passed": pin_res["passed"],
        "lean": lean_res["status"],
        "smt": smt_res["status"],
    }))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
