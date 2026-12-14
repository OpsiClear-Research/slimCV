"""Hermetic unit tests for SlimCV verification profiles, receipts, and cleanup (W01-W03)."""
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import verify  # noqa: E402


def test_repo_root_and_isolated_build_plans():
    assert verify.repo_root() == ROOT
    assert verify.SUPPORTED_PYTHON_VERSIONS == ("3.11", "3.12", "3.13")
    plans = {
        "msvc": verify.build_plan("msvc"),
        "gcc13": verify.build_plan("gcc13"),
        "wasm": verify.build_plan("wasm"),
        "py311": verify.build_plan("python-msvc", python_version="3.11"),
        "py312": verify.build_plan("python-msvc", python_version="3.12"),
        "py313": verify.build_plan("python-msvc", python_version="3.13"),
        "gpy311": verify.build_plan("python-gcc13", python_version="3.11"),
        "gpy312": verify.build_plan("python-gcc13", python_version="3.12"),
        "gpy313": verify.build_plan("python-gcc13", python_version="3.13"),
    }
    build_dirs = {plans[k].build_dir for k in ("msvc", "gcc13", "wasm")}
    assert len(build_dirs) == 3
    assert plans["wasm"].build_dir == ROOT / "build" / "wasm"
    venvs = {plans[k].venv_dir for k in ("py311", "py312", "py313", "gpy311", "gpy312", "gpy313")}
    assert len(venvs) == 6
    assert any(s.argv[:2] == ("cmake", "-S") and "Ninja" in s.argv for s in plans["msvc"].steps)
    assert any("-DCMAKE_CXX_COMPILER=g++-13" in s.argv for s in plans["gcc13"].steps)
    assert any("--config-settings" in s.argv and "build-dir=build/gcc13-wheel/{wheel_tag}" in s.argv for s in plans["gpy313"].steps)
    assert any("CXX" in s.env_set and s.env_set["CXX"] == "g++-13" for s in plans["gpy313"].steps)
    for key in ("py311", "py312", "py313"):
        install_step = next(s for s in plans[key].steps if s.name == "install")
        assert "cmake.define.SLIMCV_INSTALL_SDK=OFF" in install_step.argv


def test_preflight_checks_compiler_identity():
    with pytest.raises(EnvironmentError, match="cl"):
        verify.preflight_compiler("msvc", which=lambda _: None)

    def ok_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="13.3.0\n", stderr="")

    assert "13.3.0" in verify.preflight_compiler("gcc13", which=lambda _: "/usr/bin/g++-13", run=ok_run)

    def bad_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="12.2.0\n", stderr="")

    with pytest.raises(EnvironmentError, match="major version 13"):
        verify.preflight_compiler("python-gcc13", which=lambda _: "/usr/bin/g++-13", run=bad_run)


def test_cmake_cache_rejects_mismatched_source_generator_and_compiler(tmp_path):
    cache = tmp_path / "CMakeCache.txt"
    cache.write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={ROOT.as_posix()}\n"
        "CMAKE_GENERATOR:INTERNAL=Ninja\n"
        "CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/g++-13\n"
        "CMAKE_CXX_COMPILER_ID:STRING=GNU\n",
        encoding="utf-8",
    )
    verify.validate_cmake_cache(cache, expected_source=ROOT, expected_generator="Ninja", expected_compiler="g++-13")
    with pytest.raises(ValueError, match="source mismatch"):
        verify.validate_cmake_cache(cache, expected_source=tmp_path, expected_generator="Ninja")
    with pytest.raises(ValueError, match="generator mismatch"):
        verify.validate_cmake_cache(cache, expected_source=ROOT, expected_generator="Visual Studio 17 2022")
    with pytest.raises(ValueError, match="compiler mismatch"):
        verify.validate_cmake_cache(cache, expected_source=ROOT, expected_generator="Ninja", expected_compiler="MSVC")


def test_child_env_isolation_receipts_and_archive_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIMCV_DISABLE_SIMD", "1")
    before = dict(os.environ)
    observed = []
    seen_artifact_dirs = []

    def stub_runner(cmd, cwd=None, env=None, capture_output=True, text=True):
        observed.append((cmd, cwd, "SLIMCV_DISABLE_SIMD" in env, env.get("SLIMCV_DISABLE_SIMD")))
        adir = Path(env["SLIMCV_ARTIFACT_DIR"])
        seen_artifact_dirs.append(adir)
        (adir / "dummy.whl").write_bytes(b"wheel")
        (adir / "dummy.tgz").write_bytes(b"tgz")
        if len(observed) == 4:
            return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="boom")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    plan = verify.build_plan("msvc")
    receipt_pass = verify.execute_plan(
        verify.ProfilePlan("wasm", plan.repo_root, plan.build_dir, "Ninja", "em++", None, None, plan.steps[:3]),
        runner=stub_runner,
        source_revision="abc1234",
        compiler_version="em++ 3.1.50",
        receipt_path=tmp_path / "pass.json",
    )
    assert dict(os.environ) == before
    assert observed[2][2] is False  # normal ctest step stripped inherited SLIMCV_DISABLE_SIMD
    assert receipt_pass["status"] == "PASS"
    assert receipt_pass["archive_retained"] is False
    assert sorted(receipt_pass["removed_archives"]) == ["dummy.tgz", "dummy.whl"]
    assert not seen_artifact_dirs[0].exists()

    observed.clear()
    seen_artifact_dirs.clear()
    receipt_fail = verify.execute_plan(
        plan,
        runner=stub_runner,
        source_revision="abc1234",
        compiler_version="MSVC 19.44",
        receipt_path=tmp_path / "fail.json",
    )
    assert dict(os.environ) == before
    assert receipt_fail["status"] == "FAIL"
    assert receipt_fail["counts"]["failed_steps"] == 1
    assert receipt_fail["steps"][-1]["exit_code"] == 2
    assert receipt_fail["archive_retained"] is False
    assert sorted(receipt_fail["removed_archives"]) == ["dummy.tgz", "dummy.whl"]
    assert not seen_artifact_dirs[0].exists()
    loaded = json.loads((tmp_path / "fail.json").read_text(encoding="utf-8"))
    assert loaded["source_revision"] == "abc1234"
    assert loaded["compiler_version"] == "MSVC 19.44"


def test_cli_dry_run():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "verify.py"), "--profile", "wasm", "--dry-run"],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(proc.stdout)
    assert data["profile"] == "wasm"
    assert [s["name"] for s in data["steps"]] == ["npm-ci", "build", "test"]


def test_perf_plan_and_dry_run(capsys):
    argv = (sys.executable, "formal/verify_perf.py", "--receipt", "build/verify-receipts/perf-verify.json")
    plan = verify.build_plan("perf")
    assert plan.repo_root == ROOT
    assert plan.build_dir is None
    assert plan.compiler_hint is None
    assert plan.steps == (verify.StepSpec("perf", argv, str(ROOT)),)

    assert verify.main(["--profile", "perf", "--dry-run"]) == 0
    dry_run = json.loads(capsys.readouterr().out)
    assert dry_run["profile"] == "perf"
    assert dry_run["repo_root"] == str(ROOT)
    assert dry_run["steps"] == [
        {"name": "perf", "argv": list(argv), "cwd": str(ROOT), "env_set": {}, "env_unset": []}
    ]


@pytest.mark.parametrize(("child_code", "cli_code", "status"), [(0, 0, "PASS"), (7, 1, "FAIL")])
def test_perf_cli_propagates_child_result(child_code, cli_code, status, tmp_path, monkeypatch):
    runner = Mock(return_value=subprocess.CompletedProcess([], child_code, stdout="", stderr=""))
    monkeypatch.setattr(verify, "execute_plan", partial(verify.execute_plan, runner=runner))
    summary_path = tmp_path / "profile-summary.json"
    assert verify.main(["--profile", "perf", "--receipt", str(summary_path)]) == cli_code
    step, = verify.build_plan("perf").steps
    runner.assert_called_once()
    assert runner.call_args.args == (list(step.argv),)
    assert runner.call_args.kwargs["cwd"] == str(ROOT)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["compiler_version"] == "n/a"
    assert summary["status"] == status
    assert summary["steps"][0]["exit_code"] == child_code
