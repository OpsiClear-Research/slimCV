import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tomllib

import pytest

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
    fake_lake = _make_fake_tool(fake_bin, "lake", f"""
import sys
from pathlib import Path
mode = Path(r"{lake_mode_file}").read_text(encoding="utf-8").strip()
if sys.argv[1:] == ["--version"]:
    print("Lake version 5.0.0-test")
elif sys.argv[1:2] == ["build"]:
    print("build ok")
elif any("AxiomsCheck.lean" in arg for arg in sys.argv):
    if mode == "sorry":
        print("'SlimCVProofs.bad' depends on axioms: [propext, sorryAx]")
    else:
        print("'SlimCVProofs.partBegin_succ' depends on axioms: [propext, Classical.choice, Quot.sound]")
""".lstrip())
    fake_lean = _make_fake_tool(fake_bin, "lean", """
import sys
print("Lean (version 4.36.0-test)")
""")
    fake_clang = _make_fake_tool(fake_bin, "clangpp", """
import sys
print("clang version 18.1.3-test")
""")

    from formal.smt.checks import MASK_CONTROLS, MASK_PROOFS
    from formal.smt.gaussian_checks import GAUSSIAN_CONTROLS, GAUSSIAN_PROOFS

    def named_checks(proofs, controls):
        return [
            {"name": name, "kind": kind, "status": status, "detail": "fixture"}
            for names, kind, status in ((proofs, "positive", "PROVED"), (controls, "negative", "CAUGHT"))
            for name in sorted(names)
        ]

    gaussian_checks = named_checks(GAUSSIAN_PROOFS, GAUSSIAN_CONTROLS)
    mask_checks = named_checks(MASK_PROOFS, MASK_CONTROLS)
    smt_fail = tmp_path / "smt_fail.flag"
    for mod, checks in [
        ("verify_resize_cast.py", '[{"name": "trunc_i64", "status": "PROVED"}, {"name": "mutant", "status": "CAUGHT"}]'),
        ("verify_fft_angle.py", '[{"name": "fft_edge", "status": "PROVED"}]'),
        ("verify_simd_equiv.py", '[{"name": "simd_u64", "status": "PROVED"}, {"name": "mutant_bias", "status": "CAUGHT"}]'),
        ("verify_gaussian_equiv.py", json.dumps(gaussian_checks)),
        ("verify_mask_equiv.py", json.dumps(mask_checks)),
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
    assert rec["suites"]["smt"]["caught_negative_controls"] == 2 + len(GAUSSIAN_CONTROLS) + len(MASK_CONTROLS)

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
    for name, rows in (("gaussian", gaussian_checks), ("mask", mask_checks)):
        script = smt_dir / f"verify_{name}_equiv.py"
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
