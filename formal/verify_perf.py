"""Layer 4 performance verification gate for SlimCV (KernelVerify Basis architecture)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from kernelverify.perf import (
    calibrate_host_roofline,
    evaluate_paired_ab,
    evaluate_roofline,
    verify_codegen_and_mca,
)

ROOT = Path(__file__).resolve().parents[1]

_BENCH_HARNESS_CPP = r"""
#include "simd.hpp"
#include "polygon.hpp"
#include "slimcv/runtime.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

static volatile std::uint64_t g_sink = 0;

int main() {
    using clk = std::chrono::steady_clock;
    slimcv::set_num_threads(1);

    // 1. convert_f64_to_bool_avx2 vs scalar threshold on 256x256 (65536 doubles)
    constexpr std::size_t n_px = 65536;
    std::vector<double> img(n_px);
    for (std::size_t i = 0; i < n_px; ++i) {
        img[i] = static_cast<double>(i % 256) / 255.0;
    }
    std::vector<unsigned char> out_ref(n_px, 0), out_avx(n_px, 0);

    auto run_scalar_bool = [&]() {
        for (std::size_t i = 0; i < n_px; ++i) {
            out_ref[i] = img[i] > 0.5 ? 1 : 0;
        }
        g_sink ^= out_ref[(n_px - 1) & 255];
    };
    auto run_avx_bool = [&]() {
        const std::size_t consumed = slimcv::simd::convert_f64_to_bool_avx2(img.data(), out_avx.data(), n_px);
        for (std::size_t i = consumed; i < n_px; ++i) {
            out_avx[i] = img[i] > 0.5 ? 1 : 0;
        }
        g_sink ^= out_avx[(n_px - 1) & 255];
    };

    run_scalar_bool();
    run_avx_bool();
    for (std::size_t i = 0; i < n_px; ++i) {
        if (out_ref[i] != out_avx[i]) {
            std::cerr << "convert_f64_to_bool mismatch at " << i << "\n";
            return 2;
        }
    }

    constexpr int samples = 7;
    constexpr int bool_reps = 200;
    std::vector<double> bool_ctrl(samples), bool_cand(samples);
    for (int s = 0; s < samples; ++s) {
        auto t0 = clk::now();
        for (int r = 0; r < bool_reps; ++r) run_scalar_bool();
        auto t1 = clk::now();
        for (int r = 0; r < bool_reps; ++r) run_avx_bool();
        auto t2 = clk::now();
        bool_ctrl[s] = std::chrono::duration<double, std::milli>(t1 - t0).count() / bool_reps;
        bool_cand[s] = std::chrono::duration<double, std::milli>(t2 - t1).count() / bool_reps;
    }

    // 2. polygon_points AVX2 vs scalar polygon_label on 4096 points x 8 vertices
    constexpr std::size_t n_pts = 4096;
    const double vx[8] = {10.0, 200.0, 220.0, 180.0, 140.0, 90.0, 40.0, 15.0};
    const double vy[8] = {10.0, 20.0, 110.0, 210.0, 160.0, 220.0, 190.0, 100.0};
    const slimcv::detail::PolygonView poly{vx, vy, 8};
    std::vector<double> px(n_pts), py(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        px[i] = static_cast<double>((i * 37) % 256);
        py[i] = static_cast<double>((i * 73) % 256);
    }
    std::vector<std::uint8_t> poly_ref(n_pts, 0), poly_avx(n_pts, 0);

    auto run_scalar_poly = [&]() {
        for (std::size_t i = 0; i < n_pts; ++i) {
            poly_ref[i] = slimcv::detail::polygon_label(poly, px[i], py[i]);
        }
        g_sink ^= poly_ref[n_pts - 1];
    };
    auto run_avx_poly = [&]() {
        slimcv::simd::polygon_points(poly, px.data(), py.data(), poly_avx.data(), 0, n_pts);
        g_sink ^= poly_avx[n_pts - 1];
    };

    run_scalar_poly();
    run_avx_poly();
    for (std::size_t i = 0; i < n_pts; ++i) {
        if (poly_ref[i] != poly_avx[i]) {
            std::cerr << "polygon_points mismatch at " << i << "\n";
            return 3;
        }
    }

    constexpr int poly_reps = 20;
    std::vector<double> poly_ctrl(samples), poly_cand(samples);
    for (int s = 0; s < samples; ++s) {
        auto t0 = clk::now();
        for (int r = 0; r < poly_reps; ++r) run_scalar_poly();
        auto t1 = clk::now();
        for (int r = 0; r < poly_reps; ++r) run_avx_poly();
        auto t2 = clk::now();
        poly_ctrl[s] = std::chrono::duration<double, std::milli>(t1 - t0).count() / poly_reps;
        poly_cand[s] = std::chrono::duration<double, std::milli>(t2 - t1).count() / poly_reps;
    }

    auto emit = [](const char* name, const std::vector<double>& ctrl, const std::vector<double>& cand) {
        std::cout << name;
        for (double v : ctrl) std::cout << " " << v;
        std::cout << " |";
        for (double v : cand) std::cout << " " << v;
        std::cout << "\n";
    };
    emit("bool", bool_ctrl, bool_cand);
    emit("poly", poly_ctrl, poly_cand);
    return 0;
}
"""


def _run_empirical_benchmarks(roof: dict[str, float]) -> dict[str, Any]:
    cxx = shutil.which("g++")
    if not cxx:
        return {"passed": False, "error": "g++ not found"}

    sources = [
        ROOT / "src" / "simd_avx2.cpp",
        ROOT / "src" / "simd_convert_avx2.cpp",
        ROOT / "src" / "convert.cpp",
        ROOT / "src" / "polygon.cpp",
        ROOT / "src" / "simd_polygon_avx2.cpp",
        ROOT / "src" / "execution.cpp",
        ROOT / "src" / "image.cpp",
    ]
    with tempfile.TemporaryDirectory(prefix="slimcv_perf_") as tmp:
        td = Path(tmp)
        harness = td / "harness.cpp"
        exe = td / "harness.out"
        harness.write_text(_BENCH_HARNESS_CPP, encoding="utf-8", newline="\n")
        cmd = [
            cxx, "-std=c++20", "-O2", "-mavx2", "-DSLIMCV_AVX2", "-ffp-contract=off",
            "-fopenmp", f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}",
            str(harness), *(str(s) for s in sources), "-o", str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            return {"passed": False, "error": (comp.stderr or comp.stdout)[-800:]}
        env = dict(os.environ, OMP_NUM_THREADS="1")
        run = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
        if run.returncode != 0:
            return {"passed": False, "error": (run.stderr or run.stdout)[-800:]}

    parsed: dict[str, tuple[list[float], list[float]]] = {}
    for line in run.stdout.strip().splitlines():
        name_part, rest = line.split(" ", 1)
        ctrl_s, cand_s = rest.split("|", 1)
        parsed[name_part] = (
            [float(tok) for tok in ctrl_s.split()],
            [float(tok) for tok in cand_s.split()],
        )

    bool_ab = evaluate_paired_ab(*parsed["bool"], min_speedup=1.5)
    bool_roof = evaluate_roofline(
        "convert_f64_to_bool_avx2",
        bytes_moved=65536 * 9,
        essential_ops=65536,
        elapsed_ms=bool_ab["candidate_median_ms"],
        peak_bw_gbs=roof["dram_bw_gbs"],
        peak_gops=roof["peak_avx2_gops"],
        min_efficiency=0.50,
    )
    poly_ab = evaluate_paired_ab(*parsed["poly"], min_speedup=1.5)
    passed = bool_ab["passed"] and bool_roof["passed"] and poly_ab["passed"]
    return {
        "passed": passed,
        "paired_ab": {"convert_f64_to_bool_avx2": bool_ab, "polygon_points_avx2": poly_ab},
        "roofline": {"convert_f64_to_bool_avx2": bool_roof},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SlimCV Layer 4 KernelVerify performance gates")
    parser.add_argument("--receipt", type=Path, default=Path("build/verify-receipts/perf-verify.json"))
    args = parser.parse_args(argv)

    roof = calibrate_host_roofline()
    mca_bool = verify_codegen_and_mca(
        (ROOT / "src" / "simd_convert_avx2.cpp").read_text(encoding="utf-8"),
        "_ZN6slimcv4simd24convert_f64_to_bool_avx2EPKdPhm",
        required_patterns=(r"\bvcmp.*pd\b", r"\bvshufps\b", r"\bvpackssdw\b", r"\bvpacksswb\b", r"\bvpshufb\b"),
        forbidden_patterns=(r"\bcallq?\b",),
        include_dirs=(ROOT / "include", ROOT / "src"),
        flags=("-mavx2", "-DSLIMCV_AVX2", "-ffp-contract=off"),
        mcpu="haswell",
        max_rthroughput=22.0,
        min_ipc=2.0,
    )
    mca_poly = verify_codegen_and_mca(
        (ROOT / "src" / "simd_polygon_avx2.cpp").read_text(encoding="utf-8"),
        "_ZN6slimcv4simd14polygon_pointsERKNS_6detail11PolygonViewEPKdS6_Phmm",
        required_patterns=(r"\bvcmp.*pd\b", r"\bvdivpd\b", r"\bvmovmskpd\b"),
        forbidden_patterns=(r"\b_Znwm\b", r"\bmalloc\b"),
        include_dirs=(ROOT / "include", ROOT / "src"),
        flags=("-mavx2", "-DSLIMCV_AVX2", "-ffp-contract=off"),
        mcpu="haswell",
    )
    empirical = _run_empirical_benchmarks(roof)
    overall = bool(mca_bool.get("passed")) and bool(mca_poly.get("passed")) and bool(empirical.get("passed"))

    receipt = {
        "schema_version": 1,
        "passed": overall,
        "host_roofline": roof,
        "codegen_and_mca": {
            "convert_f64_to_bool_avx2": mca_bool,
            "polygon_points_avx2": mca_poly,
        },
        "empirical": empirical,
    }
    receipt_path = args.receipt if args.receipt.is_absolute() else (ROOT / args.receipt)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "passed": overall,
        "host_roofline": roof,
        "mca_bool_ipc": (mca_bool.get("llvm_mca") or {}).get("ipc"),
        "mca_poly_ipc": (mca_poly.get("llvm_mca") or {}).get("ipc"),
        "bool_speedup": ((empirical.get("paired_ab") or {}).get("convert_f64_to_bool_avx2") or {}).get("speedup"),
        "poly_speedup": ((empirical.get("paired_ab") or {}).get("polygon_points_avx2") or {}).get("speedup"),
    }))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
