import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_SCRIPT = REPO_ROOT / "benchmarks" / "run_slimcv_bench.py"


def _require_skimage():
    if importlib.util.find_spec("skimage") is None:
        pytest.skip("scikit-image required for benchmark CLI tests")


def test_bench_unique_default_output_and_overwrite_guard(tmp_path):
    _require_skimage()
    existing = tmp_path / "receipt.json"
    sentinel = b'{"keep": true}\n'
    existing.write_bytes(sentinel)
    sentinel_hash = hashlib.sha256(sentinel).hexdigest()

    # Refusing to overwrite existing --output without --overwrite
    res_fail = subprocess.run(
        [sys.executable, str(BENCH_SCRIPT), "--output", str(existing)],
        capture_output=True,
        text=True,
    )
    assert res_fail.returncode != 0
    assert hashlib.sha256(existing.read_bytes()).hexdigest() == sentinel_hash

    # --overwrite allows replacing an existing file
    res_ok = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--modules", "transform",
            "--patterns", "transform.order_angles_golden_ratio",
            "--size", "32",
            "--repeats", "1",
            "--target-ms", "1.0",
            "--output", str(existing),
            "--overwrite",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(existing.read_text(encoding="utf-8"))
    assert data["summary"]["measured_count"] == 1
    assert len(data["results"]) == 1
    assert data["results"][0]["api"] == "transform.order_angles_golden_ratio"
    assert data["results"][0]["reference_ms"] > 0
    assert data["results"][0]["cpp_ms"] > 0
    assert data["summary"]["verified_count"] == 1
    assert data["results"][0]["verification"]["status"] == "passed"
    assert data["environment"]["reliability"]["status"] == "caution"
    assert "Full report" in res_ok.stdout


def test_bench_default_outputs_are_distinct(tmp_path):
    _require_skimage()
    # Run inside tmp_path so default build/benchmarks/ is isolated from repo build/
    outputs = []
    for _ in range(2):
        res = subprocess.run(
            [
                sys.executable,
                str(BENCH_SCRIPT),
                "--modules", "transform",
                "--patterns", "transform.order_angles_golden_ratio",
                "--size", "32",
                "--repeats", "1",
                "--target-ms", "1.0",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        last_line = [ln for ln in res.stdout.splitlines() if "Full report with all slower cases written to " in ln][-1]
        out_path = Path(last_line.split("written to ", 1)[1].strip())
        assert out_path.parts[:2] == ("build", "benchmarks")
        assert (tmp_path / out_path).is_file()
        outputs.append(out_path)
    assert outputs[0] != outputs[1]


def test_bench_independent_fixtures_and_scoped_checks(tmp_path):
    _require_skimage()
    apis = (
        "graph.cut_normalized", "measure.ransac", "io.load_sift", "io.load_surf",
        "io.pop", "io.push", "io.imread", "io.imsave", "io.imread_collection",
        "io.imread_collection_wrapper", "future.predict_segmenter", "measure.blur_effect",
        "morphology.mirror_footprint", "util.view_as_windows", "filters.rank.maximum", "filters.gaussian",
        "graph.pixel_graph", "segmentation.relabel_sequential", "util.label_points",
        "measure.moments_central", "measure.moments_coords_central", "measure.mesh_surface_area",
    )
    output = tmp_path / "report.json"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    # Odd row width exercises BMP padding. Multiple batches exercise stack replenishment.
    subprocess.run(
        [sys.executable, str(BENCH_SCRIPT), "--patterns", *apis, "--size", "17",
         "--workers", "1", "--repeats", "2", "--target-ms", "0.5", "--output", str(output)],
        check=True, cwd=tmp_path,
        env={**os.environ, **dict.fromkeys(("TEMP", "TMP", "TMPDIR"), str(scratch))},
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert not report["errors"] and not report["fallbacks"]
    assert report["summary"]["verified_count"] == len(apis)
    checks = {row["api"]: row["verification"] for row in report["results"]}
    assert set(checks) == set(apis)
    assert checks["io.load_sift"]["descriptor_width"] == 128
    assert checks["io.load_surf"]["descriptor_width"] == 64
    assert checks["io.load_sift"]["fields"] != checks["io.load_surf"]["fields"]
    assert checks["io.imread"]["shape"] == checks["io.imsave"]["shape"] == [17, 17, 3]
    assert checks["graph.cut_normalized"]["regions"] == 2
    assert "custom classifier" in checks["future.predict_segmenter"]["scope"]
    blur = checks["measure.blur_effect"]
    assert blur["shape"] == [] and blur["dtype"] == "float64"
    mirror = checks["morphology.mirror_footprint"]
    assert mirror["shape"] == [17, 17] and mirror["dtype"] == "float64"
    assert mirror["strides"] == [-17 * 8, -8] and mirror["writeable"]
    assert checks["util.view_as_windows"]["shape"] == [3, 5, 2, 2]
    assert checks["graph.pixel_graph"]["nodes"] == 17 * 17
    assert checks["graph.pixel_graph"]["edges"] == 4 * 16 * 17
    assert checks["util.label_points"]["shape"] == [17, 17]
    assert 0 < checks["util.label_points"]["points"] <= 17 * 17
    line = checks["measure.ransac"]
    assert 0 < line["inliers"] < line["points"]
    assert not list(scratch.glob("slimcv-bench-*"))
    assert {item.name for item in tmp_path.iterdir()} == {"report.json", "scratch"}


def test_bench_headless_empty_masks_are_exact(tmp_path):
    _require_skimage()
    pytest.importorskip("matplotlib")
    output = tmp_path / "masks.json"
    apis = ("future.manual_polygon_segmentation", "future.manual_lasso_segmentation")
    subprocess.run(
        [sys.executable, str(BENCH_SCRIPT), "--patterns", *apis, "--size", "9",
         "--repeats", "1", "--target-ms", "0.5", "--output", str(output)],
        check=True, cwd=tmp_path,
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["summary"]["verified_count"] == len(apis)
    assert report["summary"]["partial_check_count"] == 0
    for row in report["results"]:
        check = row["verification"]
        assert check["native_dtype"] == check["reference_dtype"] == np.dtype(int).name
        assert check["shape"] == [9, 9]
        assert "not interactive" in check["scope"]


def test_bench_failure_preserves_error_receipt(tmp_path):
    _require_skimage()
    output = tmp_path / "report.json"
    # Outside the range of the public integer worker argument, even without OpenMP.
    result = subprocess.run(
        [sys.executable, str(BENCH_SCRIPT), "--patterns", "io.pop",
         "--workers", str(1 << 80), "--size", "8", "--output", str(output)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode != 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert not report["results"] and not report["fallbacks"]
    assert report["errors"][0]["api"] == "io.pop"
    assert report["errors"][0]["error"] in result.stderr


def test_bench_calibration_amortizes_cooldown_without_exceeding_limits(monkeypatch):
    _require_skimage()
    # The CLI module sets numerical thread limits on import. Isolate those
    # settings from later tests without changing the process environment.
    with monkeypatch.context() as scope:
        scope.setattr(os, "environ", os.environ.copy())
        from benchmarks.run import _calibrate

    # Deterministic cost model: 21 us startup per batch and 160 ns per
    # call. A single-call projection gives only ~0.05 ms instead of 4 ms.
    pilots = []

    def amortized_ms(call_ms, count):
        pilots.append(count)
        return 0.021 / count + call_ms

    loops = _calibrate(amortized_ms, 0.00016, 4, 100_000)
    assert 3.8 <= 0.021 + loops * 0.00016 <= 4.2
    assert len(pilots) <= 3 and max(pilots) <= 100_000

    pilots.clear()
    assert _calibrate(amortized_ms, 0.00016, 4, 4) == 4
    assert max(pilots) <= 4
    pilots.clear()
    assert _calibrate(amortized_ms, 8, 4, 100_000) == 1
    assert pilots == [1]


@pytest.mark.parametrize("library", ["slimcv.io", "skimage.io"])
@pytest.mark.parametrize("operation", ["pop", "push"])
def test_bench_partial_batch_restores_prior_stack(library, operation):
    _require_skimage()
    from _coverage_catalog import stack_batch

    io = importlib.import_module(library)
    prior = np.full((2, 3), 1, np.uint8)
    image = np.full_like(prior, 2)
    io.push(prior)
    try:
        with pytest.raises(RuntimeError, match="interrupted"):
            with stack_batch("io." + operation, io, image, 3):
                if operation == "pop":
                    assert io.pop() is image
                else:
                    io.push(image)
                raise RuntimeError("interrupted")
    finally:
        assert io.pop() is prior


def test_bench_figure_cleanup_preserves_existing_figures():
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt
    from _coverage_catalog import figure_batch

    existing = plt.figure()
    try:
        before = plt.get_fignums()
        with pytest.raises(RuntimeError, match="interrupted"):
            with figure_batch():
                plt.figure()
                raise RuntimeError("interrupted")
        assert plt.get_fignums() == before
    finally:
        plt.close(existing)


def test_bench_partition_comparison_detects_membership_not_label_ids():
    from _coverage_catalog import assert_default_parity

    expected = np.array([[1, 1, 3], [1, 3, 3]], dtype=np.int32)
    actual = 4 - expected
    assert_default_parity("graph.cut_normalized", expected.dtype, actual, expected)
    actual[0, 1] = 1
    with pytest.raises(AssertionError):
        assert_default_parity("graph.cut_normalized", expected.dtype, actual, expected)


def test_bench_line_comparison_accepts_svd_sign_but_checks_inliers_and_slope():
    _require_skimage()
    from _coverage_catalog import assert_default_parity
    from skimage.measure import LineModelND as ReferenceLine
    from slimcv.measure import LineModelND

    mask = np.array([True, True, False])
    expected = (ReferenceLine([1., 2.], [0., 1.]), mask)
    line = LineModelND([1., 2.], [0., -1.])
    assert_default_parity("measure.ransac", np.float64, (line, mask.copy()), expected)
    with pytest.raises(AssertionError):
        assert_default_parity("measure.ransac", np.float64, (line, ~mask), expected)
    with pytest.raises(AssertionError):
        assert_default_parity("measure.ransac", np.float64,
                              (LineModelND([1., 2.], [1., 0.]), mask), expected)
