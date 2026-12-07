"""Check the formal and sanitizer CLI plans without requiring their toolchains."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import verify


def test_kernelverify_pins_match_formal_manifest():
    config = tomllib.loads((ROOT / "kernelverify.toml").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "formal/source_pins.json").read_text(encoding="utf-8"))
    assert config["structural"]["pins"] == manifest["pins"]


def test_formal_dry_run(capsys):
    assert verify.main(["--profile", "formal", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["profile"] == "formal"
    assert plan["repo_root"] == str(ROOT)
    assert plan["build_dir"] is None
    step, = plan["steps"]
    assert step["cwd"] == str(ROOT)
    assert step["argv"] == [
        sys.executable, "formal/run_formal.py", "--all", "--require-tools",
        "--receipt", "build/verify-receipts/formal-verify.json",
    ]


def test_formal_cli_propagates_execution_failure(monkeypatch):
    execute = Mock(return_value={"status": "FAIL"})
    monkeypatch.setattr(verify, "execute_plan", execute)
    revision = subprocess.CompletedProcess([], 0, stdout="abc123\n")
    monkeypatch.setattr(verify.subprocess, "run", Mock(return_value=revision))
    assert verify.main(["--profile", "formal"]) == 1
    plan, = execute.call_args.args
    assert plan.profile == "formal"
    assert execute.call_args.kwargs["source_revision"] == "abc123"


def test_asan_ubsan_dry_run(capsys):
    assert verify.main(["--profile", "asan-ubsan", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["profile"] == "asan-ubsan"
    assert Path(plan["build_dir"]) == ROOT / "build/asan-ubsan"
    assert all(step["cwd"] == str(ROOT) for step in plan["steps"])
    configure, build, ctest = plan["steps"]
    bdir = "build/asan-ubsan"
    assert configure["argv"][:7] == ["cmake", "-S", ".", "-B", bdir, "-G", "Ninja"]
    assert {
        "-DCMAKE_CXX_COMPILER=g++", "-DCMAKE_C_COMPILER=gcc", "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
        "-DSLIMCV_BUILD_PYTHON=OFF", "-DBUILD_TESTING=ON", "-DSLIMCV_INSTALL_SDK=OFF",
        "-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer",
    } <= set(configure["argv"])
    assert build["argv"][:5] == ["cmake", "--build", bdir, "--parallel", "--target"]
    assert set(build["argv"][5:]) == {
        "test_pixel_ops_native", "test_bezier_curve_native", "test_graph_algebra_proof",
        "test_profile_coordinates_native", "test_fft_native", "test_resample_native",
    }
    assert ctest["argv"][:4] == ["ctest", "--test-dir", bdir, "--output-on-failure"]
    pattern = re.compile(ctest["argv"][ctest["argv"].index("-R") + 1])
    names = ("pixel_ops_native", "bezier_curve_native", "graph_algebra_proof_native",
             "profile_coordinates_native", "fft_native", "resample_native")
    assert all(pattern.search(name) for name in names)
    assert not pattern.search("windowed_resample_native")
    assert ctest["env_set"] == {
        "ASAN_OPTIONS": "detect_leaks=0", "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
    }


@pytest.mark.parametrize("profile", ["formal", "asan-ubsan"])
def test_execute_plan_with_mock_runner(profile, tmp_path, monkeypatch):
    monkeypatch.setenv("ASAN_OPTIONS", "inherited")
    monkeypatch.setenv("SLIMCV_DISABLE_SIMD", "1")
    runner = Mock(return_value=subprocess.CompletedProcess([], 0))
    plan = verify.build_plan(profile, root=tmp_path)
    path = tmp_path / "receipt.json"
    receipt = verify.execute_plan(plan, runner=runner, receipt_path=path)
    assert receipt == json.loads(path.read_text(encoding="utf-8"))
    assert receipt["status"] == "PASS"
    assert receipt["counts"]["passed_steps"] == len(plan.steps)
    assert [call.args[0] for call in runner.call_args_list] == [list(step.argv) for step in plan.steps]
    assert all(call.kwargs["cwd"] == str(tmp_path) for call in runner.call_args_list)
    if profile == "asan-ubsan":
        env = runner.call_args.kwargs["env"]
        assert env["ASAN_OPTIONS"] == "detect_leaks=0"
        assert env["UBSAN_OPTIONS"] == "print_stacktrace=1:halt_on_error=1"
        assert "SLIMCV_DISABLE_SIMD" not in env


def test_kernelverify_manifest_targets_exist():
    config = tomllib.loads((ROOT / "kernelverify.toml").read_text(encoding="utf-8"))
    structural = config["structural"]
    assert (ROOT / structural["lean_dir"] / structural["axioms_file"]).is_file()
    for script in config["refinement"]["scripts"]:
        assert (ROOT / script).is_file(), script
    perf_cmds = config["performance"]["commands"]
    assert len(perf_cmds) >= 1
    for argv in perf_cmds:
        for tok in argv:
            if tok.endswith(".py"):
                assert (ROOT / tok).is_file(), tok


def test_live_formal_and_kernelverify_receipt_schemas():
    import json

    def _is_strict_int(val: object) -> bool:
        return type(val) is int

    def _assert_formal_receipt(data: dict) -> None:
        assert _is_strict_int(data.get("schema_version")) and data["schema_version"] == 1
        assert data.get("passed") is True
        pins = data.get("source_pins")
        assert isinstance(pins, dict) and pins.get("passed") is True
        entries = pins.get("entries")
        assert isinstance(entries, list) and len(entries) >= 1
        for entry in entries:
            assert isinstance(entry, dict)
            assert isinstance(entry.get("path"), str) and entry["path"]
            assert entry.get("matched") is True
            assert isinstance(entry.get("expected_sha256"), str)
            assert isinstance(entry.get("actual_sha256"), str)
        suites = data.get("suites")
        assert isinstance(suites, dict)
        lean = suites.get("lean")
        assert isinstance(lean, dict) and lean.get("passed") is True
        assert _is_strict_int(lean.get("exit_code")) and lean["exit_code"] == 0
        assert _is_strict_int(lean.get("axiom_reports")) and lean["axiom_reports"] >= 1
        assert lean.get("errors") == []
        smt = suites.get("smt")
        assert isinstance(smt, dict) and smt.get("passed") is True
        assert _is_strict_int(smt.get("caught_negative_controls")) and smt["caught_negative_controls"] >= 1
        scripts = smt.get("scripts")
        assert isinstance(scripts, list) and len(scripts) >= 1
        for item in scripts:
            assert isinstance(item, dict)
            assert isinstance(item.get("script"), str) and item["script"]
            assert _is_strict_int(item.get("exit_code")) and item["exit_code"] == 0
            assert item.get("passed") is True

    def _assert_kernelverify_receipt(data: dict) -> None:
        assert _is_strict_int(data.get("schema_version")) and data["schema_version"] == 1
        assert data.get("passed") is True
        assert "structural" not in data, "kernelverify receipt must nest structural under layers"
        layers = data.get("layers")
        assert isinstance(layers, dict)

        structural = layers.get("structural")
        assert isinstance(structural, dict) and structural.get("passed") is True
        pins = structural.get("pins")
        assert isinstance(pins, dict) and pins.get("passed") is True
        assert _is_strict_int(pins.get("checked")) and pins["checked"] >= 1
        entries = pins.get("entries")
        assert isinstance(entries, list) and len(entries) >= 1
        for entry in entries:
            assert isinstance(entry, dict) and isinstance(entry.get("path"), str) and entry.get("matched") is True
        lean = structural.get("lean")
        assert isinstance(lean, dict) and lean.get("passed") is True
        assert _is_strict_int(lean.get("exit_code")) and lean["exit_code"] == 0
        assert lean.get("errors") == []

        refinement = layers.get("refinement")
        assert isinstance(refinement, dict) and refinement.get("passed") is True
        assert _is_strict_int(refinement.get("caught_negative_controls")) and refinement["caught_negative_controls"] >= 1
        scripts = refinement.get("scripts")
        assert isinstance(scripts, list) and len(scripts) >= 1
        for item in scripts:
            assert isinstance(item, dict) and isinstance(item.get("script"), str)
            assert _is_strict_int(item.get("exit_code")) and item["exit_code"] == 0
            assert item.get("passed") is True

        boundary = layers.get("boundary")
        assert isinstance(boundary, dict) and boundary.get("passed") is True
        b_cmds = boundary.get("commands")
        assert isinstance(b_cmds, list) and len(b_cmds) >= 1
        for cmd in b_cmds:
            assert isinstance(cmd, dict)
            assert _is_strict_int(cmd.get("exit_code")) and cmd["exit_code"] == 0
            assert cmd.get("passed") is True
        sanitizer = boundary.get("sanitizer")
        assert isinstance(sanitizer, dict) and sanitizer.get("passed") is True
        assert _is_strict_int(sanitizer.get("exit_code")) and sanitizer["exit_code"] == 0

        performance = layers.get("performance")
        assert isinstance(performance, dict) and performance.get("passed") is True
        p_cmds = performance.get("commands")
        assert isinstance(p_cmds, list) and len(p_cmds) >= 1
        for cmd in p_cmds:
            assert isinstance(cmd, dict) and isinstance(cmd.get("argv"), list)
            assert _is_strict_int(cmd.get("exit_code")) and cmd["exit_code"] == 0
            assert cmd.get("passed") is True

    # Flat top-level structural key without layers must always be rejected.
    rejected = False
    try:
        _assert_kernelverify_receipt({"schema_version": 1, "passed": True, "structural": {"passed": True}})
    except AssertionError:
        rejected = True
    assert rejected, "Expected flat top-level structural schema to fail validation"

    receipt_dir = ROOT / "build" / "verify-receipts"
    formal_path = receipt_dir / "formal-verify.json"
    if formal_path.is_file():
        _assert_formal_receipt(json.loads(formal_path.read_text(encoding="utf-8")))

    kv_path = receipt_dir / "kernelverify-slimcv.json"
    if kv_path.is_file():
        _assert_kernelverify_receipt(json.loads(kv_path.read_text(encoding="utf-8")))
