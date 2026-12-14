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


@pytest.fixture
def gpu(tmp_path, monkeypatch):
    for name in ("simd_avx2.cpp", "image.cpp", "pipeline_image.cpp", "pipeline_gpu.cpp"):
        shutil.copyfile(gaussian.SRC / name, tmp_path / name)
    monkeypatch.setattr(gaussian, "SRC", tmp_path)
    return tmp_path / "pipeline_gpu.cpp"


def test_gaussian_rejects_cache_bypassing_shared_predicate(gpu):
    source = gpu.read_text(encoding="utf-8").replace(
        "path.end(), stored, same", "path.end(), stored, [](auto a, auto b) { return a.op == b.op; }")
    gpu.write_text(source, encoding="utf-8")
    with pytest.raises(llvm_ir.IRError, match="std::equal"):
        gaussian.harness()


def test_gaussian_gpu_cache_missing_precision_fails_despite_caught_controls(gpu, capsys):
    gpu.write_text(gpu.read_text(encoding="utf-8").replace("a.precision == b.precision &&", ""), encoding="utf-8")
    result = gaussian.main(["--json"])
    payload = json.loads(capsys.readouterr().out)
    assert result != 0 and payload["passed"] is False
    statuses = {check["name"]: check["status"] for check in payload["checks"]}
    assert statuses["gaussian.precision"] == "FAILED", payload
    assert all(statuses[name] == "CAUGHT" for name in GAUSSIAN_CONTROLS)
