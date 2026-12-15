"""Check the formal and sanitizer CLI plans without requiring their toolchains."""
import json
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import Mock

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import verify
from verify_release_receipts import validate_formal_receipt, validate_kernelverify_receipt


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
        "test_tv_chambolle_native", "test_fft_angle_native", "test_resize_clip_native",
        "test_image_layout_stats_native", "test_windowed_resample_native",
        "test_image_nd_native", "test_gaussian_raw_native", "test_pipeline_native", "test_pipeline_image_native",
        "test_pipeline_tiles_native", "test_pipeline_batch_native", "test_pipeline_ir_native",
    }
    assert ctest["argv"][:5] == ["ctest", "--test-dir", bdir, "--output-on-failure", "--no-tests=error"]
    pattern = re.compile(ctest["argv"][ctest["argv"].index("-R") + 1])
    names = (
        "pixel_ops_native", "bezier_curve_native", "graph_algebra_proof_native",
        "profile_coordinates_native", "fft_native", "resample_native",
        "tv_chambolle_native", "fft_angle_native", "resize_clip_native",
        "image_layout_stats_native", "windowed_resample_native",
        "image_nd_native", "gaussian_raw_native", "pipeline_native", "pipeline_image_native",
        "pipeline_tiles_native_scalar", "pipeline_batch_native", "pipeline_ir_native",
    )
    assert all(pattern.search(name) for name in names)
    assert not pattern.search("other_resample_native")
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


@pytest.mark.parametrize(("filename", "validate"), [
    ("formal-verify.json", validate_formal_receipt),
    ("kernelverify-slimcv.json", validate_kernelverify_receipt),
])
def test_live_formal_and_kernelverify_receipt_schemas(filename, validate):
    path = ROOT / "build" / "verify-receipts" / filename
    if not path.is_file():
        pytest.skip(f"Local receipt is absent: {filename}")
    validate(json.loads(path.read_text(encoding="utf-8")))
