"""Exercise real Clang/Z3 runs, including a changed production cache key."""

import json
import shutil

import pytest

pytest.importorskip("z3")
from formal.smt import llvm_ir, verify_gaussian_equiv as gaussian
from formal.smt.gaussian_checks import GAUSSIAN_CONTROLS, GAUSSIAN_PROOFS

pytestmark = pytest.mark.skipif(not llvm_ir.find_clang(), reason="requires clang++ for AVX2 LLVM IR")


def test_gaussian_kernelverify_evidence(capsys):
    result = gaussian.main(["--kernelverify"])
    payload = json.loads(capsys.readouterr().out)
    assert result == 0 and payload["passed"] is True, payload
    statuses = {check["name"]: check["status"] for check in payload["checks"]}
    assert all(statuses[name] == "proved" for name in GAUSSIAN_PROOFS)
    assert all(statuses[name] == "caught" for name in GAUSSIAN_CONTROLS)


def test_gaussian_gpu_cache_missing_precision_fails_despite_caught_controls(tmp_path, monkeypatch, capsys):
    for name in ("simd_avx2.cpp", "image.cpp", "pipeline_image.cpp", "pipeline_gpu.cpp"):
        shutil.copyfile(gaussian.SRC / name, tmp_path / name)
    gpu = tmp_path / "pipeline_gpu.cpp"
    gpu.write_text(gpu.read_text(encoding="utf-8").replace("a.precision == b.precision &&", ""), encoding="utf-8")
    monkeypatch.setattr(gaussian, "SRC", tmp_path)
    result = gaussian.main(["--json"])
    payload = json.loads(capsys.readouterr().out)
    assert result != 0 and payload["passed"] is False
    statuses = {check["name"]: check["status"] for check in payload["checks"]}
    assert statuses["gaussian.precision"] == "FAILED", payload
    assert all(statuses[name] == "CAUGHT" for name in GAUSSIAN_CONTROLS)
