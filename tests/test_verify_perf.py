"""Replay the SIMD performance gate without running hardware timings."""
import json
import math
import subprocess

import pytest

from formal import verify_perf as perf


_MCA = "Iterations: 100\nIPC:               2.00\nBlock RThroughput: 22.0\n"


def _mca(stdout, code=0):
    return subprocess.CompletedProcess(["llvm-mca"], code, stdout, "")


@pytest.mark.parametrize("proc", [
    None, _mca(_MCA, code=1), _mca(""), _mca("IPC: 3.0\n"), _mca("Block RThroughput: 20\n"),
    _mca(_MCA + "IPC: 4\n"), _mca(_MCA.replace("2.00", "2.00error")),
    _mca(_MCA.replace("22.0", "2.2.0")), _mca(_MCA.replace("22.0", "0")),
    _mca(_MCA.replace("2.00", "NaN")), _mca(_MCA.replace("22.0", "inf")),
])
@pytest.mark.parametrize("limits", [(2.0, None), (None, 22.0)])
def test_mca_gate_requires_complete_successful_measurements(proc, limits):
    result = perf._assess_mca(proc, *limits)
    assert not result["passed"]
    assert result["status"] != "measured"


def test_mca_thresholds_apply_to_the_measured_values():
    proc = _mca(_MCA)
    assert perf._assess_mca(proc, 2.0, 22.0)["passed"]
    assert not perf._assess_mca(proc, 2.01, 22.0)["passed"]
    assert not perf._assess_mca(proc, 2.0, 21.9)["passed"]


# Signed 64x64 fixture; the powers-of-two denominators make all sums exact.
_DIS = [-54 / 8, -77 / 8, 328094 / 64, 2585 / 64, 287105 / 64]


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("arm", [0, 1])
def test_dis_checks_each_actual_statistic(index, arm):
    pair = [_DIS.copy(), _DIS.copy()]
    pair[arm][index] += 1 / 64
    with pytest.raises(ValueError, match="DIS"):
        perf._check_dis(*pair)


@pytest.mark.parametrize("value", [math.inf, math.nan, 2.0**61])
def test_common_dis_corruption_does_not_pass_when_both_arms_agree(value):
    stats = _DIS.copy()
    stats[3] = value
    with pytest.raises(ValueError, match="DIS scalar sxy"):
        perf._check_dis(stats, stats)


def _samples(value):
    return " ".join([str(value)] * perf._SAMPLES)


def _observations():
    rows = [f"{name} {_samples(0.02)} | {_samples(0.01)}" for name in perf._KERNELS]
    stats = " ".join(map(str, _DIS))
    rows.extend([
        f"dis_values {stats} | {stats}",
        f"compute {_samples(1)} | {_samples(2)}",
        f"stream_bool {_samples(4)} | {_samples(5)}",
        f"stream_sgm {_samples(3)} | {_samples(6)}",
    ])
    return perf._parse_observations("\n".join(rows))


def test_streaming_efficiency_uses_measured_matching_traffic_not_hot_ab_times():
    raw = _observations()
    host = perf.calibrate_host_roofline(raw)
    report = perf._assess_empirical(raw, host)
    assert report["passed"]
    for key, size, millis, ratio in [("bool", 9, 4, 0.8), ("sgm", 10, 3, 0.5)]:
        name = perf._KERNELS[key]
        control = host["controls"][name]
        row = report["roofline"][name]
        assert control["dram_bw_gbs"] == pytest.approx(host["stream_items"] * size / millis / 1e6)
        assert row["efficiency"] == pytest.approx(ratio)
        assert row["elapsed_ms"] != report["paired_ab"][name]["candidate_median_ms"]

    # A slower arithmetic probe must change the bound even with identical I/O.
    raw["compute"][1][:] = [8] * perf._SAMPLES
    slower = perf.calibrate_host_roofline(raw)
    name = perf._KERNELS["sgm"]
    ctrl = slower["controls"][name]
    assert ctrl["peak_avx2_gops"] == pytest.approx(host["controls"][name]["peak_avx2_gops"] / 4)
    row = perf._assess_empirical(raw, slower)["roofline"][name]
    assert row["efficiency"] == pytest.approx(row["achieved_gops"] / ctrl["peak_avx2_gops"])


@pytest.mark.parametrize("bound", ["bandwidth", "compute"])
def test_shared_scheduling_drift_compares_like_with_like(bound):
    raw = _observations()
    control, candidate = raw["stream_bool"]
    candidate[:] = [6] + [12] * (perf._SAMPLES - 1)
    if bound == "bandwidth":
        control[:] = [4] + [8] * (perf._SAMPLES - 1)
    else:
        control[:] = [1] * perf._SAMPLES
        # Four FP64 additions per item in the probe vs one comparison per item.
        raw["compute"][0][:] = [16] + [32] * (perf._SAMPLES - 1)
    host = perf.calibrate_host_roofline(raw)
    report = perf._assess_empirical(raw, host)
    row = report["roofline"][perf._KERNELS["bool"]]
    # Comparing the peak control with the median candidate would give 1/3.
    assert report["passed"]
    assert row["elapsed_ms"] == 12 and row["peak"]["elapsed_ms"] == 6
    assert row["efficiency"] == pytest.approx(2 / 3)
    assert row["peak"]["efficiency"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("best,steady,peak_ok", [
    (6, 20, True),   # Only sustained throughput falls below the floor.
    (5, 6, True),    # Sustained throughput exceeds the plausible ceiling.
    (3, 12, False),  # An implausible peak cannot hide behind a good median.
    (9, 12, False),  # A slow peak cannot hide behind a good median.
])
def test_peak_and_sustained_rooflines_are_independent_gates(best, steady, peak_ok):
    raw = _observations()
    control, candidate = raw["stream_bool"]
    control[:] = [4] + [8] * (perf._SAMPLES - 1)
    candidate[:] = [best] + [steady] * (perf._SAMPLES - 1)
    report = perf._assess_empirical(raw, perf.calibrate_host_roofline(raw))
    row = report["roofline"][perf._KERNELS["bool"]]
    assert row["peak"]["passed"] is peak_ok
    assert row["sustained_passed"] is not peak_ok
    assert not row["passed"] and not report["passed"]


@pytest.mark.parametrize("key,elapsed", [("bool", 9), ("sgm", 13), ("bool", 0.01), ("sgm", 0.01)])
def test_slow_or_implausibly_fast_stream_fails_despite_fast_hot_pairs(key, elapsed):
    raw = _observations()
    raw[f"stream_{key}"][1][:] = [elapsed] * perf._SAMPLES
    report = perf._assess_empirical(raw, perf.calibrate_host_roofline(raw))
    name = perf._KERNELS[key]
    assert report["paired_ab"][name]["passed"]
    assert not report["roofline"][name]["passed"]
    assert not report["passed"]


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf"])
def test_corrupt_timing_cannot_hide_in_a_median(bad):
    values = _samples(1).replace("1", bad, 1)
    with pytest.raises(ValueError, match="invalid timing samples"):
        perf._parse_observations(f"compute {_samples(1)} | {values}")


def test_ratio_of_medians_cannot_hide_losses_in_most_pairs():
    result = perf.evaluate_paired_ab([1, 3, 9], [1, 2, 10])
    assert result["speedup"] == 1.5
    assert not result["passed"]


def test_kernelverify_reports_each_measured_speedup_and_calibration():
    raw = _observations()
    raw["dis_stats"][0][:] = [0.03] * perf._SAMPLES
    roof = perf.calibrate_host_roofline(raw)
    empirical = perf._assess_empirical(raw, roof)
    report = dict(passed=empirical["passed"], host_roofline=roof, empirical=empirical)
    assert perf._project_metrics(report) == pytest.approx({
        "bool_speedup": 2, "poly_speedup": 2, "sgm_speedup": 2, "fast9_speedup": 2,
        "orient2d_filter_speedup": 2, "dis_stats_speedup": 3,
        "dram_bw_gbs": roof["stream_items"] * 10 / 3 / 1e6,
        "peak_avx2_gops": roof["controls"][perf._KERNELS["sgm"]]["compute_ops"] / 2 / 1e6,
    })
    report["passed"] = False
    assert perf._project_metrics(report) == {}


@pytest.mark.parametrize("invalid", [None, 0, math.nan, math.inf, True])
def test_kernelverify_cannot_emit_unmeasured_success(invalid):
    raw = _observations()
    roof = perf.calibrate_host_roofline(raw)
    report = dict(passed=True, host_roofline=roof, empirical=perf._assess_empirical(raw, roof))
    roof["dram_bw_gbs"] = invalid
    with pytest.raises(ValueError, match="dram_bw_gbs"):
        perf._project_metrics(report)


def test_kernelverify_missing_tools_replace_stale_evidence_with_failure(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("SLIMCV_FORMAL_CLANG", str(tmp_path / "missing-clang"))
    path = tmp_path / "perf.json"
    path.write_text('{"passed":true}', encoding="utf-8")
    assert perf.main(["--kernelverify", "--receipt", str(path)]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary == {"passed": False, "metrics": {}, "receipt": str(path)}
    receipt = json.loads(path.read_text(encoding="utf-8"))
    assert receipt["passed"] is False
    assert "g++" in receipt["empirical"]["error"]
