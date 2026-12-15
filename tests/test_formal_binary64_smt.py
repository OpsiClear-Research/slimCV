"""Real-model proofs must not mask compiled regressions or a surviving mutant."""

import json
import shutil

import pytest

pytest.importorskip("z3")
from formal.smt import binary64, llvm_ir, verify_eikonal_quad as eikonal, verify_lie_small_la as lie
from formal.smt import verify_mot_kalman as mot, verify_polygon_clip as polygon

pytestmark = pytest.mark.skipif(not llvm_ir.find_clang(), reason="requires clang++ for native witnesses")


def _changed_pin(script, path, old, new, tmp_path, monkeypatch, capsys):
    src = tmp_path / "src"
    src.mkdir()
    if script is polygon:
        shutil.copyfile(llvm_ir.SRC / "spatial_geometry.cpp", src / "spatial_geometry.cpp")
    text = (llvm_ir.SRC / path).read_text(encoding="utf-8")
    (src / path).write_text(text.replace(old, new), encoding="utf-8")
    monkeypatch.setattr(script, "ROOT", tmp_path)
    status = script.main(["--json"])
    payload = json.loads(capsys.readouterr().out)
    assert status != 0 and payload["passed"] is False, payload
    return {row["name"]: row["status"] for row in payload["checks"]}


@pytest.mark.parametrize("script,path,old,new,obligation,control", [
    (eikonal, "eikonal.cpp", "const double B = w1 * d;", "const double B = w0 * d;",
     "eikonal.binary64.boundary_updates", "eikonal.mutant.missing_1d_fallback"),
    (lie, "lie.cpp", "R[i] = a * W[i] + b * W2[i];", "R[i] = b * W2[i];",
     "lie.binary64.small_angle_samples", "lie.mutant.missing_small_angle_guard"),
    (mot, "tracking_mot.cpp", "u[i] = sum / L[i][i];", "u[i] = sum * L[i][i];",
     "mot_kalman.binary64.mahalanobis_samples", "mot_kalman.mutant.missing_cholesky_pivot_guard"),
    (polygon, "geom2d_ops.cpp", "out[2 * i + 1] = poly[i].y;", "out[2 * i + 1] = poly[i].x;",
     "polygon_clip.binary64.boundary_samples", "polygon_clip.mutant.missing_collinear_denom_guard"),
])
def test_production_drift_fails_despite_caught_control(
    script, path, old, new, obligation, control, tmp_path, monkeypatch, capsys
):
    results = _changed_pin(script, path, old, new, tmp_path, monkeypatch, capsys)
    assert results.get(obligation) == "FAILED", results
    assert results.get(control) == "CAUGHT", results


def test_redundant_fallback_keeps_mutant_correct_and_fails_control(tmp_path, monkeypatch, capsys):
    results = _changed_pin(
        eikonal, "eikonal.cpp", "const double d = t1 - t0;",
        "if (t1 >= T1) return T1;\n    const double d = t1 - t0;", tmp_path, monkeypatch, capsys,
    )
    assert results.get("eikonal.binary64.boundary_updates") == "PROVED", results
    assert results.get("eikonal.mutant.missing_1d_fallback") == "MISSED", results


def test_invalid_native_output_cannot_stand_in_for_nan():
    with pytest.raises(llvm_ir.IRError, match="invalid binary64 harness output"):
        binary64.run_binary64("", 'std::puts("nan");', count=1)
