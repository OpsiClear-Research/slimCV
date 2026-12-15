"""Deterministic multi-profile verification planner and receipt writer (W01/W02/W03)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Callable, Mapping, Sequence

SUPPORTED_PYTHON_VERSIONS = ("3.10", "3.11", "3.12", "3.13", "3.14")


def repo_root() -> Path:
    """Resolve the SlimCV repository root from this script's location."""
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class StepSpec:
    name: str
    argv: tuple[str, ...]
    cwd: str
    env_set: dict[str, str] = field(default_factory=dict)
    env_unset: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProfilePlan:
    profile: str
    repo_root: Path
    build_dir: Path | None
    generator: str | None
    compiler_hint: str | None
    python_version: str | None
    venv_dir: Path | None
    steps: tuple[StepSpec, ...]


def child_env(
    base: Mapping[str, str] | None = None,
    *,
    env_set: Mapping[str, str] | None = None,
    env_unset: Sequence[str] = (),
) -> dict[str, str]:
    """Return an isolated child environment without mutating base/os.environ."""
    env = dict(os.environ if base is None else base)
    for key in env_unset:
        env.pop(key, None)
    if env_set:
        env.update(env_set)
    return env


def _parse_cmake_cache(cache_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "//")):
            continue
        if "=" not in line or ":" not in line.split("=", 1)[0]:
            continue
        key_type, val = line.split("=", 1)
        key = key_type.split(":", 1)[0]
        values[key] = val
    return values


def validate_cmake_cache(
    cache_path: Path,
    *,
    expected_source: Path,
    expected_generator: str,
    expected_compiler: str | None = None,
) -> None:
    """Reject a stale CMakeCache matching a different source, generator, or compiler."""
    if not cache_path.is_file():
        return
    cache = _parse_cmake_cache(cache_path)
    actual_source = cache.get("CMAKE_HOME_DIRECTORY")
    if actual_source and Path(actual_source).resolve() != expected_source.resolve():
        raise ValueError(
            f"Stale CMake source mismatch in {cache_path}: "
            f"{actual_source!r} != {expected_source.resolve()!r}"
        )
    actual_gen = cache.get("CMAKE_GENERATOR")
    if actual_gen and actual_gen != expected_generator:
        raise ValueError(
            f"CMake generator mismatch in {cache_path}: {actual_gen!r} != {expected_generator!r}"
        )
    actual_cxx = cache.get("CMAKE_CXX_COMPILER")
    if expected_compiler and actual_cxx:
        if expected_compiler.lower() not in Path(actual_cxx).name.lower() and (
            expected_compiler != "MSVC" or cache.get("CMAKE_CXX_COMPILER_ID") != "MSVC"
        ):
            raise ValueError(
                f"CMake compiler mismatch in {cache_path}: {actual_cxx!r} "
                f"(id={cache.get('CMAKE_CXX_COMPILER_ID')!r}) expected {expected_compiler!r}"
            )


def preflight_compiler(profile: str, which: Callable[[str], str | None] = shutil.which, run=subprocess.run) -> str:
    """Verify the expected host compiler for native/wheel profiles."""
    if profile in ("msvc", "python-msvc"):
        cl_path = which("cl")
        if not cl_path:
            raise EnvironmentError(f"Profile {profile!r} requires MSVC 'cl' on PATH (Developer PowerShell)")
        return cl_path
    if profile in ("gcc13", "python-gcc13"):
        gxx = which("g++-13")
        if not gxx:
            raise EnvironmentError(f"Profile {profile!r} requires 'g++-13' on PATH")
        out = run([gxx, "-dumpversion"], capture_output=True, text=True, check=True).stdout.strip()
        major = int(out.split(".")[0]) if out and out.split(".")[0].isdigit() else 0
        if major != 13:
            raise EnvironmentError(f"Expected GCC major version 13, got {out!r}")
        return f"{gxx} ({out})"
    if profile == "asan-ubsan":
        gxx = which("g++")
        if sys.platform != "linux" or not gxx or not which("gcc"):
            raise EnvironmentError("Profile 'asan-ubsan' requires Linux with gcc and g++ on PATH")
        version = run([gxx, "-dumpfullversion"], capture_output=True, text=True, check=True).stdout.strip()
        return f"{gxx} ({version})"
    if profile == "wasm":
        return "em++"
    raise ValueError(f"Unknown verification profile: {profile!r}")


def build_plan(
    profile: str,
    *,
    root: Path | None = None,
    python_version: str = "3.13",
    install_sdk: bool = False,
) -> ProfilePlan:
    """Construct a deterministic command plan scoped cleanly to repository root."""
    root = (root or repo_root()).resolve()
    sdk_flag = "ON" if install_sdk else "OFF"
    if profile == "formal":
        step = StepSpec("formal", (sys.executable, "formal/run_formal.py", "--all", "--require-tools",
                                  "--receipt", "build/verify-receipts/formal-verify.json"), str(root))
        return ProfilePlan(profile, root, None, None, None, None, None, (step,))

    if profile == "perf":
        step = StepSpec(
            "perf",
            (sys.executable, "formal/verify_perf.py", "--receipt", "build/verify-receipts/perf-verify.json"),
            str(root),
        )
        return ProfilePlan(profile, root, None, None, None, None, None, (step,))

    if profile == "asan-ubsan":
        bdir = "build/asan-ubsan"
        suites = (
            "pixel_ops_native", "bezier_curve_native", "graph_algebra_proof",
            "profile_coordinates_native", "fft_native", "resample_native",
            "tv_chambolle_native", "fft_angle_native", "resize_clip_native",
            "image_layout_stats_native", "windowed_resample_native",
            "image_nd_native", "gaussian_raw_native", "pipeline_native", "pipeline_image_native",
            "pipeline_tiles_native", "pipeline_batch_native", "pipeline_ir_native",
        )
        steps = (
            StepSpec("configure", (
                "cmake", "-S", ".", "-B", bdir, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
                "-DSLIMCV_BUILD_PYTHON=OFF", "-DBUILD_TESTING=ON", f"-DSLIMCV_INSTALL_SDK={sdk_flag}",
                "-DCMAKE_CXX_COMPILER=g++", "-DCMAKE_C_COMPILER=gcc",
                "-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer",
            ), str(root)),
            StepSpec("build", ("cmake", "--build", bdir, "--parallel", "--target",
                               *(f"test_{suite}" for suite in suites)), str(root)),
            StepSpec("ctest", ("ctest", "--test-dir", bdir, "--output-on-failure", "--no-tests=error",
                               "-R", "^(" + "|".join(suites) + ")"), str(root),
                     env_set={"ASAN_OPTIONS": "detect_leaks=0", "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"},
                     env_unset=("SLIMCV_DISABLE_SIMD",)),
        )
        return ProfilePlan(profile, root, root / bdir, "Ninja", "g++", None, None, steps)

    if profile == "msvc":
        bdir = root / "build" / "msvc"
        bdir_str = bdir.relative_to(root).as_posix()
        steps = (
            StepSpec("configure", ("cmake", "-S", ".", "-B", bdir_str, "-G", "Ninja",
                                   "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=ON",
                                   f"-DSLIMCV_INSTALL_SDK={sdk_flag}"), str(root)),
            StepSpec("build", ("cmake", "--build", bdir_str, "--parallel"), str(root)),
            StepSpec("ctest-normal", ("ctest", "--test-dir", bdir_str, "--output-on-failure"),
                     str(root), env_unset=("SLIMCV_DISABLE_SIMD",)),
            StepSpec("ctest-scalar", ("ctest", "--test-dir", bdir_str, "--output-on-failure"),
                     str(root), env_set={"SLIMCV_DISABLE_SIMD": "1"}),
        )
        return ProfilePlan(profile, root, bdir, "Ninja", "MSVC", None, None, steps)

    if profile == "gcc13":
        bdir = root / "build" / "gcc13"
        bdir_str = bdir.relative_to(root).as_posix()
        steps = (
            StepSpec("configure", ("cmake", "-S", ".", "-B", bdir_str, "-G", "Ninja",
                                   "-DCMAKE_CXX_COMPILER=g++-13", "-DCMAKE_BUILD_TYPE=Release",
                                   "-DBUILD_TESTING=ON", f"-DSLIMCV_INSTALL_SDK={sdk_flag}"), str(root)),
            StepSpec("build", ("cmake", "--build", bdir_str, "--parallel"), str(root)),
            StepSpec("ctest-normal", ("ctest", "--test-dir", bdir_str, "--output-on-failure"),
                     str(root), env_unset=("SLIMCV_DISABLE_SIMD",)),
            StepSpec("ctest-scalar", ("ctest", "--test-dir", bdir_str, "--output-on-failure"),
                     str(root), env_set={"SLIMCV_DISABLE_SIMD": "1"}),
        )
        return ProfilePlan(profile, root, bdir, "Ninja", "g++-13", None, None, steps)

    if profile in ("python-msvc", "python-gcc13"):
        if python_version not in SUPPORTED_PYTHON_VERSIONS:
            raise ValueError(f"Unsupported python_version {python_version!r}; expected one of {SUPPORTED_PYTHON_VERSIONS}")
        is_gcc = profile == "python-gcc13"
        tag = "gcc13" if is_gcc else "msvc"
        venv_dir = root / "build" / f"venv-{tag}-{python_version}"
        py_bin = (venv_dir / ("bin/python" if is_gcc else "Scripts/python.exe")).as_posix()
        bdir = root / "build" / f"{tag}-wheel" / "{wheel_tag}" if is_gcc else None
        pip_cmd: list[str] = [py_bin, "-m", "pip", "install", "--config-settings",
                              f"cmake.define.SLIMCV_INSTALL_SDK={sdk_flag}"]
        if is_gcc:
            pip_cmd.extend(["--config-settings", "build-dir=build/gcc13-wheel/{wheel_tag}"])
        pip_cmd.append(".[test]")
        env_install = {"CXX": "g++-13"} if is_gcc else {}
        create_cmd = (f"python{python_version}", "-m", "venv", str(venv_dir)) if is_gcc else (
            "py", f"-{python_version}", "-m", "venv", str(venv_dir)
        )
        pytest_cmd = (py_bin, "-m", "pytest")
        pytest_step = "pytest"
        if python_version == "3.10":
            pytest_step = "pytest-standalone"
            pytest_cmd += ("tests/test_slimcv_packaging.py", "tests/test_threshold_mean.py")
        steps = (
            StepSpec("venv", create_cmd, str(root)),
            StepSpec("install", tuple(pip_cmd), str(root), env_set=env_install),
            StepSpec(f"{pytest_step}-normal", pytest_cmd, str(root),
                     env_unset=("SLIMCV_DISABLE_SIMD",)),
            StepSpec(f"{pytest_step}-scalar", pytest_cmd, str(root),
                     env_set={"SLIMCV_DISABLE_SIMD": "1"}),
        )
        return ProfilePlan(profile, root, bdir, "Ninja" if is_gcc else None,
                           "g++-13" if is_gcc else "MSVC", python_version, venv_dir, steps)

    if profile == "wasm":
        bdir = root / "build" / "wasm"
        wasm_dir = root / "wasm"
        steps = (
            StepSpec("npm-ci", ("npm", "ci"), str(wasm_dir)),
            StepSpec("build", ("bash", "scripts/build.sh"), str(wasm_dir),
                     env_set={"SLIMCV_WASM_BUILD_DIR": str(bdir)}),
            StepSpec("test", ("npm", "test"), str(wasm_dir)),
        )
        return ProfilePlan(profile, root, bdir, "Ninja", "em++", None, None, steps)

    raise ValueError(f"Unknown verification profile: {profile!r}")


def _cleanup_archives(artifact_dir: Path) -> list[str]:
    removed: list[str] = []
    for path in sorted(artifact_dir.rglob("*")):
        if path.is_file() and path.suffix in (".whl", ".tgz"):
            removed.append(path.name)
            path.unlink(missing_ok=True)
    return removed


def execute_plan(
    plan: ProfilePlan,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    source_revision: str = "HEAD",
    compiler_version: str = "unknown",
    python_executable_version: str | None = None,
    receipt_path: Path | None = None,
) -> dict:
    """Run all steps in a ProfilePlan, clean verifier-owned archives, and emit a receipt."""
    records: list[dict] = []
    overall_ok = True
    artifact_dir = Path(tempfile.mkdtemp(prefix=f"slimcv-{plan.profile}-artifacts-"))
    try:
        for step in plan.steps:
            cenv = child_env(
                env_set={**step.env_set, "SLIMCV_ARTIFACT_DIR": str(artifact_dir)},
                env_unset=step.env_unset,
            )
            proc = runner(list(step.argv), cwd=step.cwd, env=cenv, capture_output=True, text=True)
            passed = proc.returncode == 0
            records.append({
                "step": step.name,
                "argv": list(step.argv),
                "cwd": step.cwd,
                "env_set": dict(step.env_set),
                "env_unset": list(step.env_unset),
                "exit_code": proc.returncode,
                "passed": passed,
            })
            if not passed:
                print(f"{plan.profile}/{step.name} exited with {proc.returncode}", file=sys.stderr)
                print(proc.stdout or "", proc.stderr or "", sep="\n", file=sys.stderr)
                overall_ok = False
                break
    finally:
        removed_archives = _cleanup_archives(artifact_dir)
        shutil.rmtree(artifact_dir, ignore_errors=True)

    passed_steps = sum(1 for r in records if r["passed"])
    receipt = {
        "profile": plan.profile,
        "source_revision": source_revision,
        "compiler_id": plan.compiler_hint,
        "compiler_version": compiler_version,
        "python_version": python_executable_version or plan.python_version,
        "status": "PASS" if overall_ok else "FAIL",
        "counts": {
            "planned_steps": len(plan.steps),
            "executed_steps": len(records),
            "passed_steps": passed_steps,
            "failed_steps": len(records) - passed_steps,
        },
        "steps": records,
        "archive_retained": False,
        "removed_archives": removed_archives,
    }
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SlimCV verification profile planner")
    parser.add_argument("--profile", required=True,
                        choices=["msvc", "gcc13", "python-msvc", "python-gcc13", "wasm", "formal", "perf", "asan-ubsan"])
    parser.add_argument("--python-version", default="3.13", choices=SUPPORTED_PYTHON_VERSIONS,
                        help="Python profiles: 3.10 runs standalone installed-package checks only; "
                             "3.11 through 3.14 run the full suite with scikit-image 0.26.0 parity.")
    parser.add_argument("--install-sdk", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--receipt", type=Path, default=None)
    args = parser.parse_args(argv)

    plan = build_plan(args.profile, python_version=args.python_version, install_sdk=args.install_sdk)
    if args.dry_run:
        print(json.dumps({
            "profile": plan.profile,
            "repo_root": str(plan.repo_root),
            "build_dir": str(plan.build_dir) if plan.build_dir else None,
            "steps": [{"name": s.name, "argv": list(s.argv), "cwd": s.cwd,
                       "env_set": s.env_set, "env_unset": list(s.env_unset)} for s in plan.steps],
        }, indent=2))
        return 0

    comp_ver = preflight_compiler(args.profile) if plan.compiler_hint else "n/a"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=plan.repo_root, capture_output=True, text=True).stdout.strip() or "unknown"
    receipt = execute_plan(plan, source_revision=rev, compiler_version=comp_ver, receipt_path=args.receipt)
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
