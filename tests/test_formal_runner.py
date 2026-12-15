import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "formal" / "run_formal.py"


def test_formal_excluded_from_packaging_and_sdk():
    pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    packages = pyproj["tool"]["scikit-build"]["wheel"]["packages"]
    assert all("formal" not in p for p in packages)

    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    wasm_cmake = (ROOT / "wasm" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "formal/" not in cmake and "formal\\" not in cmake
    assert "formal/" not in wasm_cmake and "formal\\" not in wasm_cmake

    wf = (ROOT / ".github" / "workflows" / "formal.yml").read_text(encoding="utf-8")
    assert "formal/run_formal.py" in wf
    assert "--require-tools" in wf


def test_source_pins_match_current_cpp_tree():
    from formal import run_formal  # noqa: E402
    res = run_formal.verify_source_pins(ROOT, ROOT / "formal" / "source_pins.json")
    assert res["passed"] is True, res
    assert len(res["entries"]) >= 2


def test_optional_vs_require_tools_when_missing(tmp_path):
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    lean_dir = tmp_path / "lean"
    lean_dir.mkdir()
    smt_dir = tmp_path / "smt"
    smt_dir.mkdir()
    receipt = tmp_path / "receipt.json"

    env = {
        **os.environ,
        "PATH": str(empty_bin),
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "SLIMCV_FORMAL_LEAN_DIR": str(lean_dir),
        "SLIMCV_FORMAL_SMT_DIR": str(smt_dir),
        "SLIMCV_FORMAL_CLANG": str(empty_bin / "missing_clang++"),
        "SLIMCV_FORMAL_LAKE": str(empty_bin / "missing_lake"),
        "SLIMCV_FORMAL_LEAN": str(empty_bin / "missing_lean"),
    }

    fail_proc = subprocess.run(
        [sys.executable, str(RUNNER), "--all", "--require-tools", "--receipt", str(receipt)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert fail_proc.returncode != 0
    assert json.loads(receipt.read_text(encoding="utf-8"))["passed"] is False

    ok_proc = subprocess.run(
        [sys.executable, str(RUNNER), "--all", "--optional-tools", "--receipt", str(receipt)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0
    data = json.loads(receipt.read_text(encoding="utf-8"))
    assert data["passed"] is True
    assert data["suites"]["lean"]["status"] == "skipped_missing_tool"


def _make_fake_tool(directory: Path, name: str, py_body: str) -> Path:
    script = directory / f"{name}_impl.py"
    script.write_text(py_body, encoding="utf-8")
    if sys.platform == "win32":
        wrapper = directory / f"{name}.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        wrapper = directory / name
        wrapper.write_text(f'#!/usr/bin/env sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return wrapper


@pytest.mark.parametrize(("broken", "optional", "status"), [
    ("none", False, "passed"),
    ("lake", False, "failed"),
    ("lean", False, "failed"),
    ("lean", True, "skipped_missing_tool"),
])
def test_lean_probes_use_project_toolchain(tmp_path, broken, optional, status):
    project = tmp_path / "project"
    project.mkdir()
    (project / "lean-toolchain").write_text("4.36.0-project", encoding="utf-8")
    lake = _make_fake_tool(tmp_path, "project-lake", """
import os
from pathlib import Path
import sys
version = Path("lean-toolchain").read_text(encoding="utf-8")
args = sys.argv[1:]
if args == ["--version"]:
    print("Lake version 5.0.0-project")
    if os.environ["BROKEN_TOOL"] == "lake":
        sys.exit(1)
elif args == ["env", "lean", "--version"]:
    if os.environ["BROKEN_TOOL"] != "lean":
        print(f"Lean (version {version})")
elif args == ["env", "lean", "SlimCVProofs/AxiomsCheck.lean"]:
    print("'SlimCVProofs.partBegin_succ' depends on axioms: [propext]")
elif args != ["build"]:
    sys.exit(2)
""")
    env = {
        **os.environ,
        "SLIMCV_FORMAL_LAKE": lake.name,
        "SLIMCV_FORMAL_LEAN_DIR": str(project),
        "BROKEN_TOOL": broken,
    }
    env.pop("SLIMCV_FORMAL_LEAN", None)
    receipt = tmp_path / "receipt.json"
    mode = "--optional-tools" if optional else "--require-tools"
    proc = subprocess.run(
        [sys.executable, str(RUNNER), "--lean", mode, "--receipt", str(receipt)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    data = json.loads(receipt.read_text(encoding="utf-8"))
    assert proc.returncode == (1 if status == "failed" else 0), proc.stdout + proc.stderr
    assert data["passed"] is (status != "failed")
    assert data["suites"]["lean"]["status"] == status
    assert data["tools"]["lean"] == (None if broken == "lean" else "Lean (version 4.36.0-project)")
    assert data["tools"]["lake"] == (None if broken == "lake" else "Lake version 5.0.0-project")


def test_hermetic_runner_schema_drift_and_failure_gates(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_repo = tmp_path / "repo"
    (fake_repo / "src").mkdir(parents=True)
    pins_copy = tmp_path / "source_pins.json"
    shutil.copy2(ROOT / "formal" / "source_pins.json", pins_copy)
    for pin in json.loads(pins_copy.read_text(encoding="utf-8"))["pins"]:
        src_file = ROOT / pin["path"]
        dst_file = fake_repo / pin["path"]
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)

    lean_dir = tmp_path / "lean"
    lean_dir.mkdir()
    smt_dir = tmp_path / "smt"
    smt_dir.mkdir()

    lake_mode_file = tmp_path / "lake_mode.txt"
    lake_mode_file.write_text("clean", encoding="utf-8")
    fake_lake = _make_fake_tool(fake_bin, "lake", """
import os
import subprocess
import sys
if sys.argv[1:] == ["--version"]:
    print("Lake version 5.0.0-test")
elif sys.argv[1:2] == ["build"]:
    print("build ok")
elif sys.argv[1:3] == ["env", os.environ["SLIMCV_FORMAL_LEAN"]]:
    sys.exit(subprocess.call(sys.argv[2:]))
else:
    sys.exit(2)
""".lstrip())
    fake_lean = _make_fake_tool(fake_bin, "custom-lean", f"""
import sys
from pathlib import Path
mode = Path(r"{lake_mode_file}").read_text(encoding="utf-8").strip()
if sys.argv[1:] == ["--version"]:
    print("Lean (version 4.36.0-test)")
elif any("AxiomsCheck.lean" in arg for arg in sys.argv):
    if mode == "sorry":
        print("'SlimCVProofs.bad' depends on axioms: [propext, sorryAx]")
    else:
        print("'SlimCVProofs.partBegin_succ' depends on axioms: [propext, Classical.choice, Quot.sound]")
""".lstrip())
    fake_clang = _make_fake_tool(fake_bin, "clangpp", """
import sys
print("clang version 18.1.3-test")
""")

    from formal.smt.c_checks import (
        EIKONAL_CONTROLS,
        EIKONAL_PROOFS,
        FAST_CONTROLS,
        FAST_PROOFS,
        LIE_SMALL_LA_CONTROLS,
        LIE_SMALL_LA_PROOFS,
        LIFTING_CONTROLS,
        LIFTING_PROOFS,
        SGM_CONTROLS,
        SGM_PROOFS,
    )
    from formal.smt.checks import MASK_CONTROLS, MASK_PROOFS
    from formal.smt.cycle5_checks import (
        EXACT_PRED_CONTROLS,
        EXACT_PRED_PROOFS,
        VULKAN_DISPATCH_CONTROLS,
        VULKAN_DISPATCH_PROOFS,
    )
    from formal.smt.cycle6_checks import (
        MOT_KALMAN_CONTROLS,
        MOT_KALMAN_PROOFS,
        POLYGON_CLIP_CONTROLS,
        POLYGON_CLIP_PROOFS,
    )
    from formal.smt.gaussian_checks import GAUSSIAN_CONTROLS, GAUSSIAN_PROOFS
    from formal.smt.parabolic_checks import PARABOLIC_CONTROLS, PARABOLIC_PROOFS

    def named_checks(proofs, controls):
        return [
            {"name": name, "kind": kind, "status": status, "detail": "fixture"}
            for names, kind, status in ((proofs, "positive", "PROVED"), (controls, "negative", "CAUGHT"))
            for name in sorted(names)
        ]

    gaussian_checks = named_checks(GAUSSIAN_PROOFS, GAUSSIAN_CONTROLS)
    mask_checks = named_checks(MASK_PROOFS, MASK_CONTROLS)
    parabolic_checks = named_checks(PARABOLIC_PROOFS, PARABOLIC_CONTROLS)
    eikonal_checks = named_checks(EIKONAL_PROOFS, EIKONAL_CONTROLS)
    sgm_checks = named_checks(SGM_PROOFS, SGM_CONTROLS)
    fast_checks = named_checks(FAST_PROOFS, FAST_CONTROLS)
    lifting_checks = named_checks(LIFTING_PROOFS, LIFTING_CONTROLS)
    lie_small_la_checks = named_checks(LIE_SMALL_LA_PROOFS, LIE_SMALL_LA_CONTROLS)
    exact_pred_checks = named_checks(EXACT_PRED_PROOFS, EXACT_PRED_CONTROLS)
    vulkan_dispatch_checks = named_checks(VULKAN_DISPATCH_PROOFS, VULKAN_DISPATCH_CONTROLS)
    mot_kalman_checks = named_checks(MOT_KALMAN_PROOFS, MOT_KALMAN_CONTROLS)
    polygon_clip_checks = named_checks(POLYGON_CLIP_PROOFS, POLYGON_CLIP_CONTROLS)
    smt_fail = tmp_path / "smt_fail.flag"
    for mod, checks in [
        ("verify_resize_cast.py", '[{"name": "trunc_i64", "status": "PROVED"}, {"name": "mutant", "status": "CAUGHT"}]'),
        ("verify_fft_angle.py", '[{"name": "fft_edge", "status": "PROVED"}]'),
        ("verify_simd_equiv.py", '[{"name": "simd_u64", "status": "PROVED"}, {"name": "mutant_bias", "status": "CAUGHT"}]'),
        ("verify_gaussian_equiv.py", json.dumps(gaussian_checks)),
        ("verify_mask_equiv.py", json.dumps(mask_checks)),
        ("verify_parabolic_equiv.py", json.dumps(parabolic_checks)),
        ("verify_eikonal_quad.py", json.dumps(eikonal_checks)),
        ("verify_sgm_simd.py", json.dumps(sgm_checks)),
        ("verify_fast_simd.py", json.dumps(fast_checks)),
        ("verify_lifting_53.py", json.dumps(lifting_checks)),
        ("verify_lie_small_la.py", json.dumps(lie_small_la_checks)),
        ("verify_exact_predicates.py", json.dumps(exact_pred_checks)),
        ("verify_vulkan_dispatch.py", json.dumps(vulkan_dispatch_checks)),
        ("verify_mot_kalman.py", json.dumps(mot_kalman_checks)),
        ("verify_polygon_clip.py", json.dumps(polygon_clip_checks)),
    ]:
        (smt_dir / mod).write_text(f"""
import json, sys
from pathlib import Path
fail = Path(r"{smt_fail}").exists()
payload = {{"tool": "{mod}", "passed": not fail, "checks": {checks}}}
print(json.dumps(payload))
sys.exit(1 if fail else 0)
""", encoding="utf-8")

    fake_py = tmp_path / "py"
    fake_py.mkdir()
    (fake_py / "z3.py").write_text('def get_version_string():\n    return "4.13.0-test"\n', encoding="utf-8")
    existing_pp = os.environ.get("PYTHONPATH", "")
    fake_pp = f"{fake_py}{os.pathsep}{existing_pp}" if existing_pp else str(fake_py)

    receipt = tmp_path / "out" / "receipt.json"
    env = {
        **os.environ,
        "PYTHONPATH": fake_pp,
        "SLIMCV_FORMAL_REPO_ROOT": str(fake_repo),
        "SLIMCV_FORMAL_LEAN_DIR": str(lean_dir),
        "SLIMCV_FORMAL_SMT_DIR": str(smt_dir),
        "SLIMCV_FORMAL_PINS": str(pins_copy),
        "SLIMCV_FORMAL_LAKE": str(fake_lake),
        "SLIMCV_FORMAL_LEAN": str(fake_lean),
        "SLIMCV_FORMAL_CLANG": str(fake_clang),
    }

    ok = subprocess.run(
        [sys.executable, str(RUNNER), "--all", "--require-tools", "--receipt", str(receipt)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    assert rec["schema_version"] == 2
    assert rec["passed"] is True
    assert rec["source_pins"]["passed"] is True
    assert rec["suites"]["lean"]["status"] == "passed"
    assert rec["tools"]["lean"] == "Lean (version 4.36.0-test)"
    assert rec["tools"]["lake"] == "Lake version 5.0.0-test"
    expected_controls = (
        2
        + len(GAUSSIAN_CONTROLS)
        + len(MASK_CONTROLS)
        + len(PARABOLIC_CONTROLS)
        + len(EIKONAL_CONTROLS)
        + len(SGM_CONTROLS)
        + len(FAST_CONTROLS)
        + len(LIFTING_CONTROLS)
        + len(LIE_SMALL_LA_CONTROLS)
        + len(EXACT_PRED_CONTROLS)
        + len(VULKAN_DISPATCH_CONTROLS)
        + len(MOT_KALMAN_CONTROLS)
        + len(POLYGON_CLIP_CONTROLS)
    )
    assert rec["suites"]["smt"]["caught_negative_controls"] == expected_controls

    # 1) sorryAx in AxiomCheck fails even when lake exits 0
    lake_mode_file.write_text("sorry", encoding="utf-8")
    bad_ax = subprocess.run(
        [sys.executable, str(RUNNER), "--lean", "--require-tools", "--receipt", str(receipt)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad_ax.returncode != 0
    lake_mode_file.write_text("clean", encoding="utf-8")

    # 2) SMT failure fails gate
    smt_fail.write_text("1", encoding="utf-8")
    bad_smt = subprocess.run(
        [sys.executable, str(RUNNER), "--smt", "--require-tools"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad_smt.returncode != 0
    smt_fail.unlink()

    # Controls from another script cannot compensate, even when the child
    # claims success and returns the right number of controls.
    for mod, rows in (
        ("verify_gaussian_equiv.py", gaussian_checks),
        ("verify_mask_equiv.py", mask_checks),
        ("verify_parabolic_equiv.py", parabolic_checks),
        ("verify_eikonal_quad.py", eikonal_checks),
        ("verify_sgm_simd.py", sgm_checks),
        ("verify_fast_simd.py", fast_checks),
        ("verify_lifting_53.py", lifting_checks),
        ("verify_lie_small_la.py", lie_small_la_checks),
        ("verify_exact_predicates.py", exact_pred_checks),
        ("verify_vulkan_dispatch.py", vulkan_dispatch_checks),
        ("verify_mot_kalman.py", mot_kalman_checks),
        ("verify_polygon_clip.py", polygon_clip_checks),
    ):
        script = smt_dir / mod
        missing = {"passed": True, "checks": [*rows[:-1], {**rows[-1], "name": "different_mutant"}]}
        script.write_text(f"print({json.dumps(missing)!r})\n", encoding="utf-8")
        incomplete = subprocess.run(
            [sys.executable, str(RUNNER), "--smt", "--require-tools", "--receipt", str(receipt)],
            env=env,
            capture_output=True,
            text=True,
        )
        assert incomplete.returncode != 0
        assert json.loads(receipt.read_text(encoding="utf-8"))["suites"]["smt"]["passed"] is False
        restored = {"passed": True, "checks": rows}
        script.write_text(f"print({json.dumps(restored)!r})\n", encoding="utf-8")

    # 3) Source-pin drift in C++ breaks Lean gate
    exec_cpp = fake_repo / "src" / "execution.cpp"
    orig_exec = exec_cpp.read_text(encoding="utf-8")
    exec_cpp.write_text(orig_exec.replace("block*id+std::min(id,extra)", "block*id+0"), encoding="utf-8")
    bad_pin = subprocess.run(
        [sys.executable, str(RUNNER), "--lean", "--require-tools"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad_pin.returncode != 0


def test_cycle4_pins_and_formal_entries_present():
    from formal import run_formal

    assert "verify_lie_small_la.py" in run_formal.SMT_VERIFIERS
    assert run_formal.SMT_VERIFIERS["verify_lie_small_la.py"] is run_formal.valid_lie_small_la_checks

    pins = json.loads((ROOT / "formal" / "source_pins.json").read_text(encoding="utf-8"))["pins"]
    markers = {(p["path"], p["start_marker"], p["end_marker"]) for p in pins}
    assert ("src/lie.cpp", "// FORMAL_PIN_START:LIE_SMALL_ANGLE", "// FORMAL_PIN_END:LIE_SMALL_ANGLE") in markers
    assert ("src/usac.cpp", "// FORMAL_PIN_START:USAC_SAMPLE", "// FORMAL_PIN_END:USAC_SAMPLE") in markers

    res = run_formal.verify_source_pins(ROOT, ROOT / "formal" / "source_pins.json")
    assert res["passed"] is True, res
    lie_entry = next(e for e in res["entries"] if e["path"] == "src/lie.cpp")
    usac_entry = next(e for e in res["entries"] if e["path"] == "src/usac.cpp")
    assert lie_entry["matched"] is True
    assert usac_entry["matched"] is True

    kv = json.loads((ROOT / "kernelverify.json").read_text(encoding="utf-8"))
    check_names = {c["name"] for c in kv["checks"]}
    assert "lie-small-la-refinement" in check_names
    assert "schedule-dag-smt" in check_names
    theorems = {t["theorem"] for t in kv["lean_theorems"]}
    assert "usac_sample_append_invariant" in theorems


def test_cycle4_schedule_smt_cli_and_z3():
    help_proc = subprocess.run(
        [sys.executable, str(ROOT / "formal" / "verify_schedule.py"), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--smt" in help_proc.stdout
    assert "--json" in help_proc.stdout

    try:
        import z3  # type: ignore
    except ImportError:
        from formal import verify_schedule
        assert callable(verify_schedule.verify_smt)
        return

    assert z3.get_version_string()
    proc = subprocess.run(
        [sys.executable, str(ROOT / "formal" / "verify_schedule.py"), "--smt", "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    names = {c["name"]: c["status"] for c in payload["checks"]}
    assert names["schedule.dag_remap_rgb2gray_gaussian_sobel"] == "PROVED"
    assert names["schedule.guided_filter_var_eps_and_bounds"] == "PROVED"
    assert names["schedule.mutant.guided_filter_zero_eps"] == "CAUGHT"


def test_cycle5_stage1_pins_and_formal_entries_present():
    from formal import run_formal

    assert len(run_formal.SMT_VERIFIERS) >= 13
    assert run_formal.SMT_VERIFIERS["verify_exact_predicates.py"] is run_formal.valid_exact_pred_checks
    assert run_formal.SMT_VERIFIERS["verify_vulkan_dispatch.py"] is run_formal.valid_vulkan_dispatch_checks

    pins = json.loads((ROOT / "formal" / "source_pins.json").read_text(encoding="utf-8"))["pins"]
    assert len(pins) >= 35
    markers = {(p["path"], p["start_marker"], p["end_marker"]) for p in pins}
    assert ("src/spatial_geometry.cpp", "// FORMAL_PIN_START:EXACT_PREDICATES", "// FORMAL_PIN_END:EXACT_PREDICATES") in markers
    assert ("src/vision3d_tsdf.cpp", "// FORMAL_PIN_START:TSDF_VOXEL_INDEX", "// FORMAL_PIN_END:TSDF_VOXEL_INDEX") in markers
    assert ("src/tomography_3d.cpp", "// FORMAL_PIN_START:FDK_RAY_BOUNDS", "// FORMAL_PIN_END:FDK_RAY_BOUNDS") in markers
    assert ("src/pipeline_vulkan.cpp", "// FORMAL_PIN_START:VULKAN_DISPATCH_BOUNDS", "// FORMAL_PIN_END:VULKAN_DISPATCH_BOUNDS") in markers

    res = run_formal.verify_source_pins(ROOT, ROOT / "formal" / "source_pins.json")
    assert res["passed"] is True, res
    for rel in ("src/spatial_geometry.cpp", "src/vision3d_tsdf.cpp", "src/tomography_3d.cpp", "src/pipeline_vulkan.cpp"):
        entry = next(e for e in res["entries"] if e["path"] == rel)
        assert entry["matched"] is True

    kv = json.loads((ROOT / "kernelverify.json").read_text(encoding="utf-8"))
    check_names = {c["name"] for c in kv["checks"]}
    assert "exact-predicates-refinement" in check_names
    assert "vulkan-dispatch-refinement" in check_names
    theorems = {t["theorem"] for t in kv["lean_theorems"]}
    assert "tsdf_world_voxel_injective" in theorems
    assert "fdk_bilinear_corners_lt" in theorems
    assert "vk_packed_mask_bits_cover" in theorems


def test_cycle6_pins_and_formal_entries_present():
    from formal import run_formal

    assert len(run_formal.SMT_VERIFIERS) == 15
    assert run_formal.SMT_VERIFIERS["verify_mot_kalman.py"] is run_formal.valid_mot_kalman_checks
    assert run_formal.SMT_VERIFIERS["verify_polygon_clip.py"] is run_formal.valid_polygon_clip_checks

    pins = json.loads((ROOT / "formal" / "source_pins.json").read_text(encoding="utf-8"))["pins"]
    assert len(pins) >= 39
    markers = {(p["path"], p["start_marker"], p["end_marker"]) for p in pins}
    assert ("src/tracking_mot.cpp", "// FORMAL_PIN_START:MOT_KALMAN_PSD", "// FORMAL_PIN_END:MOT_KALMAN_PSD") in markers
    assert ("src/vision3d_poisson.cpp", "// FORMAL_PIN_START:POISSON_GRID_BOUNDS", "// FORMAL_PIN_END:POISSON_GRID_BOUNDS") in markers
    assert ("src/geom2d_ops.cpp", "// FORMAL_PIN_START:POLYGON_CLIP_INVARIANTS", "// FORMAL_PIN_END:POLYGON_CLIP_INVARIANTS") in markers
    assert ("src/gpu_vulkan_kernels.cpp", "// FORMAL_PIN_START:VULKAN_HOOK_DISPATCH", "// FORMAL_PIN_END:VULKAN_HOOK_DISPATCH") in markers

    res = run_formal.verify_source_pins(ROOT, ROOT / "formal" / "source_pins.json")
    assert res["passed"] is True, res
    for rel in (
        "src/tracking_mot.cpp",
        "src/vision3d_poisson.cpp",
        "src/geom2d_ops.cpp",
        "src/gpu_vulkan_kernels.cpp",
    ):
        entry = next(e for e in res["entries"] if e["path"] == rel)
        assert entry["matched"] is True

    kv = json.loads((ROOT / "kernelverify.json").read_text(encoding="utf-8"))
    check_names = {c["name"] for c in kv["checks"]}
    assert "mot-kalman-refinement" in check_names
    assert "polygon-clip-refinement" in check_names
    theorems = {t["theorem"] for t in kv["lean_theorems"]}
    assert "mot_symm_preserves_quad" in theorems
    assert "poisson_world_voxel_injective" in theorems
    assert "vk_hook_dispatch_cover" in theorems
