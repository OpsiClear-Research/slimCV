"""Layer 4 performance verification gate for SlimCV (KernelVerify Basis architecture)."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
_KERNELS = {
    "bool": "convert_f64_to_bool_avx2",
    "poly": "polygon_points_avx2",
    "sgm": "sgm_scanline_horiz_u16_avx2",
    "fast9": "fast9_u8_bitmask_16_avx2",
    "orient2d": "orient2d_fast_filter",
    "dis_stats": "dis_patch_template_stats_avx2",
}
_SAMPLES = 8  # Four AB and four BA pairs.
_STREAM_ITEMS = 1 << 23
_SGM_WIDTH = 256
_SGM_D = 64
_DIS_PATCH = 64
_COMPUTE_ITERS = 1 << 20
_STREAMS = {
    # Useful traffic, not bus counters: no write-allocate or cache-resident scratch.
    "bool": dict(bytes_moved=_STREAM_ITEMS * (8 + 1), essential_ops=_STREAM_ITEMS,
                 traffic="read f64, write u8", arithmetic="fp64_add", lanes=4, min_efficiency=0.50),
    # One aggregate add at x=0. Thereafter eight updates per disparity plus
    # D-1 reduction minima and one P2 addition per pixel.
    "sgm": dict(bytes_moved=_STREAM_ITEMS * (2 + 4 + 4),
                essential_ops=(_STREAM_ITEMS // _SGM_WIDTH) * (1 + 9 * (_SGM_WIDTH - 1)),
                traffic="read u16, read and write u32", arithmetic="u16_add", lanes=16, min_efficiency=0.25),
}


def _ensure_llvm_mca_on_path() -> str | None:
    """Locate llvm-mca on PATH or under /usr/lib/llvm-*/bin and add its directory to PATH."""
    found = shutil.which("llvm-mca")
    if found:
        return found
    candidates = [Path("/usr/lib/llvm-18/bin")]
    llvm_root = Path("/usr/lib")
    if llvm_root.is_dir():
        candidates.extend(sorted(llvm_root.glob("llvm-*/bin"), reverse=True))
    for bin_dir in candidates:
        exe = bin_dir / "llvm-mca"
        if exe.is_file() and os.access(exe, os.X_OK):
            os.environ["PATH"] = f"{os.environ.get('PATH', '')}{os.pathsep}{bin_dir}".strip(os.pathsep)
            return str(exe)
    return None


# Keep one measurement protocol and acceptance policy, independent of which
# optional kernelverify.perf version happens to be installed on the runner.
def evaluate_paired_ab(
    control_ms: list[float],
    candidate_ms: list[float],
    *,
    min_speedup: float = 1.5,
) -> dict[str, Any]:
    ctrl_med = statistics.median(control_ms)
    cand_med = statistics.median(candidate_ms)
    speedup = ctrl_med / cand_med
    paired = statistics.median(a / b for a, b in zip(control_ms, candidate_ms, strict=True))
    return {
        "passed": min(speedup, paired) >= min_speedup,
        "control_ms": control_ms,
        "candidate_ms": candidate_ms,
        "control_median_ms": ctrl_med,
        "candidate_median_ms": cand_med,
        "speedup": speedup,
        "paired_median_speedup": paired,
        "min_speedup": min_speedup,
    }


def evaluate_roofline(
    name: str,
    *,
    bytes_moved: int,
    essential_ops: int,
    elapsed_ms: float,
    peak_bw_gbs: float,
    peak_gops: float,
    min_efficiency: float = 0.50,
) -> dict[str, Any]:
    if not all(math.isfinite(v) and v > 0 for v in
               (bytes_moved, essential_ops, elapsed_ms, peak_bw_gbs, peak_gops)):
        raise ValueError(f"{name}: invalid roofline measurements")
    achieved_gbs = bytes_moved / elapsed_ms / 1e6
    achieved_gops = essential_ops / elapsed_ms / 1e6
    bound_gbs = min(peak_bw_gbs, peak_gops * bytes_moved / essential_ops)
    efficiency = achieved_gbs / bound_gbs
    # These are empirical controls, not architectural maxima. Allow modest
    # variation, but fail an implausible calibration rather than clip the ratio.
    max_efficiency = 1.25
    return {
        "name": name,
        "passed": min_efficiency <= efficiency <= max_efficiency,
        "bytes_moved": bytes_moved,
        "essential_ops": essential_ops,
        "elapsed_ms": elapsed_ms,
        "achieved_gbs": achieved_gbs,
        "achieved_gops": achieved_gops,
        "bound_gbs": bound_gbs,
        "efficiency": efficiency,
        "min_efficiency": min_efficiency,
        "max_efficiency": max_efficiency,
    }


def _assess_mca(
    proc: subprocess.CompletedProcess[str] | None, min_ipc: float | None, max_rthroughput: float | None,
) -> dict[str, Any]:
    gated = min_ipc is not None or max_rthroughput is not None
    result = dict(passed=not gated, status="missing_llvm_mca", ipc=None, rthroughput=None,
                  min_ipc=min_ipc, max_rthroughput=max_rthroughput)
    if proc is None:
        return result
    if proc.returncode:
        result.update(status="failed", error=(proc.stderr or proc.stdout)[-800:])
        return result
    values = []
    for label in ("IPC", "Block RThroughput"):
        fields = re.findall(rf"^[ \t]*{label}:[ \t]*(.*)$", proc.stdout, re.MULTILINE)
        if len(fields) != 1 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", fields[0].strip()):
            result.update(status="malformed", error=f"expected one numeric {label}")
            return result
        value = float(fields[0])
        if not math.isfinite(value) or value <= 0:
            result.update(status="malformed", error=f"invalid {label}")
            return result
        values.append(value)
    ipc, rt = values
    result.update(status="measured", ipc=ipc, rthroughput=rt,
                  passed=(min_ipc is None or ipc >= min_ipc) and
                         (max_rthroughput is None or rt <= max_rthroughput))
    return result


def verify_codegen_and_mca(
    source: str,
    symbol: str,
    *,
    required_patterns: tuple[str, ...] = (),
    forbidden_patterns: tuple[str, ...] = (),
    include_dirs: tuple[Path, ...] = (),
    flags: tuple[str, ...] = (),
    mcpu: str = "haswell",
    max_rthroughput: float | None = None,
    min_ipc: float | None = None,
) -> dict[str, Any]:
    clang = shutil.which(os.environ.get("SLIMCV_FORMAL_CLANG") or "clang++")
    if not clang:
        return {"passed": False, "error": "clang++ not found"}
    with tempfile.TemporaryDirectory(prefix="slimcv_mca_") as tmp:
        td = Path(tmp)
        src_path = td / "kernel.cpp"
        asm_path = td / "kernel.s"
        src_path.write_text(source, encoding="utf-8", newline="\n")
        cmd = [clang, "-std=c++20", "-O2", *flags, f"-march={mcpu}", "-S"]
        for inc in include_dirs:
            cmd.extend(["-I", str(inc)])
        cmd.extend([str(src_path), "-o", str(asm_path)])
        comp = subprocess.run(cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            return {"passed": False, "error": (comp.stderr or comp.stdout)[-800:]}
        asm = asm_path.read_text(encoding="utf-8")
    body: list[str] = []
    for line in asm.splitlines():
        if body or line.startswith(f"{symbol}:"):
            body.append(line)
            if line.strip().startswith(".cfi_endproc"):
                break
    if not body:
        return {"passed": False, "error": f"Symbol {symbol} not found in assembly"}
    fn_asm = "\n".join(body) + "\n"
    missing = [pat for pat in required_patterns if not re.search(pat, fn_asm)]
    forbidden = [pat for pat in forbidden_patterns if re.search(pat, fn_asm)]
    if missing or forbidden:
        return {"passed": False, "missing": missing, "forbidden": forbidden,
                "llvm_mca": {"status": "skipped_codegen_failure"}}

    mca_exe = _ensure_llvm_mca_on_path()
    proc = None
    if mca_exe:
        try:
            proc = subprocess.run([mca_exe, f"-mcpu={mcpu}"], input=fn_asm, capture_output=True, text=True)
        except OSError as exc:
            return {"passed": False, "llvm_mca": {"status": "failed", "error": str(exc)}}
    mca = _assess_mca(proc, min_ipc, max_rthroughput)
    return {"passed": mca["passed"], "missing": missing, "forbidden": forbidden, "llvm_mca": mca}


_BENCH_HARNESS_CPP = f"""
constexpr int samples = {_SAMPLES}, compute_iters = {_COMPUTE_ITERS}, dis_patch = {_DIS_PATCH};
constexpr unsigned stream_items = {_STREAM_ITEMS}, sgm_w = {_SGM_WIDTH}, sgm_d = {_SGM_D};
""" + r"""
#include "simd.hpp"
#include "polygon.hpp"
#include "slimcv/agast.hpp"
#include "slimcv/optical_flow_fast.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/spatial_geometry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <vector>

namespace slimcv::simd {
void sgm_scanline_horiz_u16_avx2(
    const std::uint16_t* cost_row,
    std::uint32_t* agg_row,
    std::uint16_t* slot_a,
    std::uint16_t* slot_b,
    std::size_t width,
    std::size_t d_pad,
    bool forward_x,
    std::uint16_t p1,
    std::uint16_t p2) noexcept;
}  // namespace slimcv::simd

// All outputs escape on every repetition. The memory clobber also prevents
// hoisting an invariant scalar reference out of the timed loop.
template<class T> static inline void observe(const T& value) {
    asm volatile("" : : "m"(value) : "memory");
}

template<class Values>
static void emit(const char* name, const Values& ctrl, const Values& cand) {
    std::cout << name;
    for (double v : ctrl) std::cout << " " << v;
    std::cout << " |";
    for (double v : cand) std::cout << " " << v;
    std::cout << "\n";
}

template<class A, class B, class Setup = decltype([] {})>
static void paired(const char* name, int reps, A control, B candidate, Setup prepare = {}) {
    using clk = std::chrono::steady_clock;
    auto measure = [&](auto fn) {
        prepare();  // Never time setup, page faults or cache eviction.
        auto start = clk::now();
        for (int r = 0; r < reps; ++r) fn();
        return std::chrono::duration<double, std::milli>(clk::now() - start).count() / reps;
    };
    control();
    candidate();
    std::array<double, samples> ctrl, cand;
    for (int s = 0; s < samples; ++s) {
        if (s % 2 == 0) {
            ctrl[s] = measure(control);
            cand[s] = measure(candidate);
        } else {
            cand[s] = measure(candidate);
            ctrl[s] = measure(control);
        }
    }
    emit(name, ctrl, cand);
}

// The compiler barrier keeps eight independent AVX2 addition chains in
// registers, without letting the compiler fold the loop into a multiply.
template<class V, class Add>
static void add_probe(V step, Add add) {
    V a = step, b = step, c = step, d = step, e = step, f = step, g = step, h = step;
    for (int i = 0; i < compute_iters; ++i) {
        a = add(a, step); b = add(b, step); c = add(c, step); d = add(d, step);
        e = add(e, step); f = add(f, step); g = add(g, step); h = add(h, step);
        asm volatile("" : "+x"(a), "+x"(b), "+x"(c), "+x"(d),
                          "+x"(e), "+x"(f), "+x"(g), "+x"(h));
    }
}

// One cold sequential pass per sample, even on hosts with very large LLCs.
// CLFLUSH evicts a whole 64-byte x86 cache line; cover the trailing partial line.
template<class T>
static void evict(const std::vector<T>& data) {
    const auto* p = reinterpret_cast<const char*>(data.data());
    for (std::size_t i = 0; i < data.size() * sizeof(T); i += 64) _mm_clflush(p + i);
    _mm_clflush(&data.back());
}

static void measure_streams() {
    paired("compute", 1,
           [] { add_probe(_mm256_set1_pd(1.0), [](__m256d a, __m256d b) { return _mm256_add_pd(a, b); }); },
           [] { add_probe(_mm256_set1_epi16(1), [](__m256i a, __m256i b) { return _mm256_add_epi16(a, b); }); });

    {
        std::vector<double> img(stream_items);
        std::vector<unsigned char> out(stream_items);
        for (std::size_t i = 0; i < stream_items; ++i) img[i] = double(i % 256) / 255.0;
        paired("stream_bool", 1, [&] {
            // Four independent load pairs feed one 32-byte store (8:1).
            // Alternate XOR and addition so -O2 cannot reassociate the tree
            // into a serial chain. Every input bit contributes to the store.
            const auto pair = [](const double* p) {
                return _mm256_xor_si256(_mm256_castpd_si256(_mm256_loadu_pd(p)),
                                        _mm256_castpd_si256(_mm256_loadu_pd(p + 4)));
            };
            for (std::size_t i = 0; i < stream_items; i += 32) {
                const auto* p = img.data() + i;
                const auto lo = _mm256_add_epi64(pair(p), pair(p + 8));
                const auto hi = _mm256_add_epi64(pair(p + 16), pair(p + 24));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.data() + i), _mm256_xor_si256(lo, hi));
            }
            observe(out.data());
        }, [&] {
            auto n = slimcv::simd::convert_f64_to_bool_avx2(img.data(), out.data(), stream_items);
            observe(n);
            observe(out.data());
        }, [&] { evict(img); evict(out); _mm_mfence(); });
    }
    {
        constexpr std::size_t row = sgm_w * sgm_d;
        static_assert(stream_items % row == 0);
        std::vector<std::uint16_t> cost(stream_items);
        for (std::size_t i = 0; i < stream_items; ++i) cost[i] = (i * 17 + 5) % 120;
        std::vector<std::uint32_t> agg(stream_items);
        std::vector<std::uint16_t> a(sgm_d + 32, 0xFFFFu), b(sgm_d + 32, 0xFFFFu);
        paired("stream_sgm", 1, [&] {
            // Match the read/modify/write aggregate stream, not a memcpy.
            for (std::size_t i = 0; i < stream_items; i += 8) {
                auto c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cost.data() + i));
                auto* p = reinterpret_cast<__m256i*>(agg.data() + i);
                auto sum = _mm256_add_epi32(_mm256_loadu_si256(p), _mm256_cvtepu16_epi32(c));
                _mm256_storeu_si256(p, sum);
            }
            observe(agg.data());
        }, [&] {
            for (std::size_t i = 0; i < stream_items; i += row) {
                slimcv::simd::sgm_scanline_horiz_u16_avx2(
                    cost.data() + i, agg.data() + i, a.data() + 16, b.data() + 16, sgm_w, sgm_d, true, 8, 32);
            }
            observe(agg.data());
        }, [&] { evict(cost); evict(agg); _mm_mfence(); });
    }
}

static inline std::uint16_t sat_add_u16_ref(std::uint16_t a, std::uint16_t b) noexcept {
    const std::uint32_t s = static_cast<std::uint32_t>(a) + static_cast<std::uint32_t>(b);
    return static_cast<std::uint16_t>(s > 65535u ? 65535u : s);
}

static void sgm_scanline_horiz_u16_scalar_ref(
    const std::uint16_t* cost_row,
    std::uint32_t* agg_row,
    std::uint16_t* slot_a,
    std::uint16_t* slot_b,
    std::size_t width,
    std::size_t d_pad,
    std::uint16_t p1,
    std::uint16_t p2) noexcept {
    std::uint16_t* prev = slot_a;
    std::uint16_t* curr = slot_b;
    for (std::size_t k = 0; k < d_pad; ++k) {
        const std::uint16_t c = cost_row[k];
        prev[k] = c;
        agg_row[k] += static_cast<std::uint32_t>(c);
    }
    for (std::size_t x = 1; x < width; ++x) {
        const std::uint16_t* cost = cost_row + x * d_pad;
        std::uint32_t* agg = agg_row + x * d_pad;
        std::uint16_t m_prev = 0xFFFFu;
        for (std::size_t k = 0; k < d_pad; ++k) {
            if (prev[k] < m_prev) m_prev = prev[k];
        }
        const std::uint16_t p2_base = sat_add_u16_ref(m_prev, p2);
        for (std::size_t k = 0; k < d_pad; ++k) {
            const std::uint16_t c0 = prev[k];
            const std::uint16_t c_left = sat_add_u16_ref(prev[static_cast<std::ptrdiff_t>(k) - 1], p1);
            const std::uint16_t c_right = sat_add_u16_ref(prev[k + 1], p1);
            std::uint16_t m_step = std::min(c0, p2_base);
            m_step = std::min(m_step, c_left);
            m_step = std::min(m_step, c_right);
            const std::uint16_t diff = static_cast<std::uint16_t>(m_step - m_prev);
            const std::uint16_t val = sat_add_u16_ref(cost[k], diff);
            curr[k] = val;
            agg[k] += static_cast<std::uint32_t>(val);
        }
        std::swap(prev, curr);
    }
}

static std::uint16_t fast9_u8_bitmask_16_scalar_ref(
    const std::uint8_t* center, std::ptrdiff_t stride, std::uint8_t threshold) noexcept {
    constexpr int kRingDy[16] = {
        0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
    constexpr int kRingDx[16] = {
        3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};
    std::uint16_t mask = 0;
    for (int col = 0; col < 16; ++col) {
        const std::uint8_t* p = center + col;
        const int c = static_cast<int>(*p);
        const int hi = c + static_cast<int>(threshold);
        const int lo = c - static_cast<int>(threshold);
        int run_b = 0, run_d = 0, best_b = 0, best_d = 0;
        for (int k = 0; k < 24; ++k) {
            const int idx = k & 15;
            const int v = static_cast<int>(p[static_cast<std::ptrdiff_t>(kRingDy[idx]) * stride + kRingDx[idx]]);
            if (v > hi) { ++run_b; best_b = std::max(best_b, run_b); } else { run_b = 0; }
            if (v < lo) { ++run_d; best_d = std::max(best_d, run_d); } else { run_d = 0; }
        }
        if (best_b >= 9 || best_d >= 9) {
            mask |= static_cast<std::uint16_t>(1u << col);
        }
    }
    return mask;
}

static double orient2d_two_product_ref(const double* pa, const double* pb, const double* pc) noexcept {
    auto two_prod = [](double a, double b, double& x, double& y) noexcept {
        constexpr double kSplit = 134217729.0;
        x = a * b;
        const double ca = kSplit * a, abig = ca - a, ahi = ca - abig, alo = a - ahi;
        const double cb = kSplit * b, bbig = cb - b, bhi = cb - bbig, blo = b - bhi;
        const double err1 = x - (ahi * bhi);
        const double err2 = err1 - (alo * bhi);
        const double err3 = err2 - (ahi * blo);
        y = (alo * blo) - err3;
    };
    const double acx = pa[0] - pc[0], bcx = pb[0] - pc[0];
    const double acy = pa[1] - pc[1], bcy = pb[1] - pc[1];
    double dl = 0.0, dlt = 0.0, dr = 0.0, drt = 0.0;
    two_prod(acx, bcy, dl, dlt);
    two_prod(acy, bcx, dr, drt);
    return (dl - dr) + (dlt - drt);
}

int main() {
    slimcv::set_num_threads(1);
    std::cout << std::setprecision(17);
    measure_streams();

    // Cache-reused A/B speedups are separate from the cold streaming gates.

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
        observe(out_ref.data());
    };
    auto run_avx_bool = [&]() {
        const std::size_t consumed = slimcv::simd::convert_f64_to_bool_avx2(img.data(), out_avx.data(), n_px);
        for (std::size_t i = consumed; i < n_px; ++i) {
            out_avx[i] = img[i] > 0.5 ? 1 : 0;
        }
        observe(out_avx.data());
    };

    paired("bool", 200, run_scalar_bool, run_avx_bool);
    for (std::size_t i = 0; i < n_px; ++i) {
        if (out_ref[i] != out_avx[i]) {
            std::cerr << "convert_f64_to_bool mismatch at " << i << "\n";
            return 2;
        }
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
        observe(poly_ref.data());
    };
    auto run_avx_poly = [&]() {
        slimcv::simd::polygon_points(poly, px.data(), py.data(), poly_avx.data(), 0, n_pts);
        observe(poly_avx.data());
    };

    paired("poly", 20, run_scalar_poly, run_avx_poly);
    for (std::size_t i = 0; i < n_pts; ++i) {
        if (poly_ref[i] != poly_avx[i]) {
            std::cerr << "polygon_points mismatch at " << i << "\n";
            return 3;
        }
    }

    // 3. SGM: aggregate in place, without timing an unrelated zero-fill.
    std::vector<std::uint16_t> sgm_cost(sgm_w * sgm_d);
    for (std::size_t i = 0; i < sgm_cost.size(); ++i) {
        sgm_cost[i] = static_cast<std::uint16_t>((i * 17 + 5) % 120);
    }
    std::vector<std::uint32_t> sgm_agg_ref(sgm_w * sgm_d, 0), sgm_agg_avx(sgm_w * sgm_d, 0);
    std::vector<std::uint16_t> slot_a(sgm_d + 32, 0xFFFFu), slot_b(sgm_d + 32, 0xFFFFu);

    auto run_scalar_sgm = [&]() {
        sgm_scanline_horiz_u16_scalar_ref(
            sgm_cost.data(), sgm_agg_ref.data(), slot_a.data() + 16, slot_b.data() + 16,
            sgm_w, sgm_d, 8, 32);
        observe(sgm_agg_ref.data());
    };
    auto run_avx_sgm = [&]() {
        slimcv::simd::sgm_scanline_horiz_u16_avx2(
            sgm_cost.data(), sgm_agg_avx.data(), slot_a.data() + 16, slot_b.data() + 16,
            sgm_w, sgm_d, true, 8, 32);
        observe(sgm_agg_avx.data());
    };

    paired("sgm", 100, run_scalar_sgm, run_avx_sgm);
    for (std::size_t i = 0; i < sgm_agg_ref.size(); ++i) {
        if (sgm_agg_ref[i] != sgm_agg_avx[i]) {
            std::cerr << "sgm_scanline mismatch at " << i << "\n";
            return 4;
        }
    }

    // 4. FAST-9 16-pixel bitmasks.
    constexpr std::size_t f_w = 136, f_h = 136;
    std::vector<std::uint8_t> f_img(f_w * f_h, 100);
    for (std::size_t y = 3; y < f_h - 3; ++y) {
        for (std::size_t x = 3; x < f_w - 3; ++x) {
            f_img[y * f_w + x] = static_cast<std::uint8_t>(((x * 29 + y * 53) & 3) == 0 ? 220 : 90);
        }
    }
    std::array<std::uint16_t, (f_h - 6) * ((f_w - 6) / 16)> masks_ref, masks_avx;
    auto scan = [&](auto bitmask, auto& masks) {
        std::size_t i = 0;
        for (std::size_t y = 3; y < f_h - 3; ++y) {
            for (std::size_t x = 3; x + 16 <= f_w - 3; x += 16) {
                masks[i++] = bitmask(&f_img[y * f_w + x], static_cast<std::ptrdiff_t>(f_w), 20);
            }
        }
        observe(masks);
    };
    paired("fast9", 40, [&] { scan(fast9_u8_bitmask_16_scalar_ref, masks_ref); },
                        [&] { scan(slimcv::simd::fast9_u8_bitmask_16_avx2, masks_avx); });
    if (masks_ref != masks_avx) {
        std::cerr << "fast9 bitmask mismatch\n";
        return 5;
    }

    // 5. Cycle 3-4: orient2d fast-filter vs unconditional two_product on 4096 non-collinear triples
    constexpr std::size_t n_tri = 4096;
    std::vector<double> tri_pts(n_tri * 6);
    for (std::size_t i = 0; i < n_tri; ++i) {
        tri_pts[6 * i + 0] = static_cast<double>((i * 13) % 251);
        tri_pts[6 * i + 1] = static_cast<double>((i * 29) % 251);
        tri_pts[6 * i + 2] = static_cast<double>((i * 47 + 11) % 251);
        tri_pts[6 * i + 3] = static_cast<double>((i * 61 + 3) % 251);
        tri_pts[6 * i + 4] = static_cast<double>((i * 83 + 17) % 251);
        tri_pts[6 * i + 5] = static_cast<double>((i * 97 + 7) % 251);
    }
    int sign_ok = 1;
    for (std::size_t i = 0; i < n_tri; ++i) {
        const double* p = &tri_pts[6 * i];
        const double d1 = orient2d_two_product_ref(p, p + 2, p + 4);
        const double d2 = slimcv::spatial::orient2d(p, p + 2, p + 4);
        if (!std::isfinite(d1) || !std::isfinite(d2) ||
            (d1 > 0.0) != (d2 > 0.0) || (d1 < 0.0) != (d2 < 0.0)) {
            sign_ok = 0;
        }
    }
    if (!sign_ok) {
        std::cerr << "orient2d fast-filter sign mismatch\n";
        return 6;
    }

    auto run_exact_orient = [&]() {
        double acc = 0.0;
        for (std::size_t i = 0; i < n_tri; ++i) {
            const double* p = &tri_pts[6 * i];
            acc += orient2d_two_product_ref(p, p + 2, p + 4);
        }
        observe(acc);
    };
    auto run_fast_orient = [&]() {
        double acc = 0.0;
        for (std::size_t i = 0; i < n_tri; ++i) {
            const double* p = &tri_pts[6 * i];
            acc += slimcv::spatial::orient2d(p, p + 2, p + 4);
        }
        observe(acc);
    };

    paired("orient2d", 100, run_exact_orient, run_fast_orient);

    // 6. DIS: both timed arms produce and expose all five statistics.
    constexpr std::size_t dis_n = dis_patch * dis_patch;
    std::vector<float> tpl_dx(dis_n), tpl_dy(dis_n);
    for (int i = 0; i < dis_patch * dis_patch; ++i) {
        tpl_dx[i] = static_cast<float>((i % 31) - 15) * 0.125f;
        tpl_dy[i] = static_cast<float>((i % 29) - 14) * 0.125f;
    }
    std::array<float, 5> ref{}, avx{};
    paired("dis_stats", 400, [&] {
        float ax = 0.0f, ay = 0.0f, axx = 0.0f, axy = 0.0f, ayy = 0.0f;
        for (std::size_t i = 0; i < dis_n; ++i) {
            const float tx = tpl_dx[i], ty = tpl_dy[i];
            ax += tx; ay += ty;
            axx += tx * tx; axy += tx * ty; ayy += ty * ty;
        }
        ref = {ax, ay, axx, axy, ayy};
        observe(ref);
    }, [&] {
        slimcv::simd::dis_patch_template_stats_avx2(
            tpl_dx.data(), tpl_dy.data(), dis_patch, avx[0], avx[1], avx[2], avx[3], avx[4]);
        observe(avx);
    });
    emit("dis_values", ref, avx);
    return 0;
}
"""


_Observations = dict[str, tuple[list[float], list[float]]]


def _check_dis(reference: list[float], candidate: list[float]) -> None:
    # Compute the signed fixture independently, so even a common input error
    # in both arms cannot pass. All partial sums are exact in binary32: the
    # largest scaled sum is bounded by 4096 * 15**2 < 2**24.
    sx = sy = sxx = sxy = syy = 0
    for i in range(_DIS_PATCH**2):
        x, y = i % 31 - 15, i % 29 - 14
        sx += x
        sy += y
        sxx += x * x
        sxy += x * y
        syy += y * y
    expected = (sx / 8, sy / 8, sxx / 64, sxy / 64, syy / 64)
    for arm, values in (("scalar", reference), ("AVX2", candidate)):
        for stat, got, want in zip(("sx", "sy", "sxx", "sxy", "syy"), values, expected, strict=True):
            if not math.isfinite(got) or got != want:
                raise ValueError(f"DIS {arm} {stat}: expected {want}, got {got}")


def _parse_observations(text: str) -> _Observations:
    required = {*_KERNELS, "compute", "stream_bool", "stream_sgm", "dis_values"}
    parsed: _Observations = {}
    for line in text.splitlines():
        name, rest = line.split(maxsplit=1)
        if name not in required or name in parsed:
            raise ValueError(f"unexpected or duplicate measurement: {name}")
        a, b = rest.split("|", 1)
        pair = [float(v) for v in a.split()], [float(v) for v in b.split()]
        if name == "dis_values":
            _check_dis(*pair)
        elif not all(len(arm) == _SAMPLES and all(math.isfinite(t) and t > 0 for t in arm) for arm in pair):
            raise ValueError(f"{name}: invalid timing samples")
        parsed[name] = pair
    if missing := required - parsed.keys():
        raise ValueError(f"missing measurements: {sorted(missing)}")
    return parsed


def _measure() -> _Observations:
    cxx = shutil.which("g++")
    if not cxx:
        raise RuntimeError("g++ not found")

    sources = [
        ROOT / "src" / "simd_avx2.cpp",
        ROOT / "src" / "simd_convert_avx2.cpp",
        ROOT / "src" / "convert.cpp",
        ROOT / "src" / "polygon.cpp",
        ROOT / "src" / "simd_polygon_avx2.cpp",
        ROOT / "src" / "simd_stereo_avx2.cpp",
        ROOT / "src" / "simd_fast_avx2.cpp",
        ROOT / "src" / "simd_optical_flow_avx2.cpp",
        ROOT / "src" / "spatial_geometry.cpp",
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
            raise RuntimeError((comp.stderr or comp.stdout)[-800:])
        env = dict(os.environ, OMP_NUM_THREADS="1")
        run = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"benchmark exited {run.returncode}: {(run.stderr or run.stdout)[-800:]}")
        return _parse_observations(run.stdout)


def calibrate_host_roofline(observations: _Observations | None = None) -> dict[str, Any]:
    """Derive peak and sustained single-thread rates from the same raw samples."""
    if observations is None:
        observations = _measure()
    controls = {}
    for key, compute_ms in zip(("bool", "sgm"), observations["compute"], strict=True):
        stream_ms, _ = observations[f"stream_{key}"]
        spec = _STREAMS[key]
        ops = _COMPUTE_ITERS * 8 * spec["lanes"]
        controls[_KERNELS[key]] = {
            "traffic": spec["traffic"], "bytes_moved": spec["bytes_moved"], "stream_ms": stream_ms,
            "dram_bw_gbs": spec["bytes_moved"] / min(stream_ms) / 1e6,
            "median_bw_gbs": spec["bytes_moved"] / statistics.median(stream_ms) / 1e6,
            "arithmetic": spec["arithmetic"], "compute_ops": ops, "compute_ms": compute_ms,
            "peak_avx2_gops": ops / min(compute_ms) / 1e6,
            "median_avx2_gops": ops / statistics.median(compute_ms) / 1e6,
        }
    return {
        "method": "Single thread; cold single-pass useful bytes and AVX2 register adds. "
                  "Peak uses minimum elapsed times; sustained uses median times for each "
                  "control and candidate. Both must pass independently of cache-reused A/B timings.",
        "stream_items": _STREAM_ITEMS,
        "dram_bw_gbs": max(row["dram_bw_gbs"] for row in controls.values()),
        "peak_avx2_gops": max(row["peak_avx2_gops"] for row in controls.values()),
        "controls": controls,
    }


def _assess_empirical(observations: _Observations, roof: dict[str, Any]) -> dict[str, Any]:
    paired = {name: evaluate_paired_ab(*observations[key]) for key, name in _KERNELS.items()}
    reference, candidate = observations["dis_values"]
    paired[_KERNELS["dis_stats"]].update(control_statistics=reference, candidate_statistics=candidate)
    streaming = {}
    for key, spec in _STREAMS.items():
        name = _KERNELS[key]
        control = roof["controls"][name]
        _, elapsed = observations[f"stream_{key}"]
        work = dict(bytes_moved=spec["bytes_moved"], essential_ops=spec["essential_ops"],
                    min_efficiency=spec["min_efficiency"])
        peak = evaluate_roofline(
            name, **work, elapsed_ms=min(elapsed), peak_bw_gbs=control["dram_bw_gbs"],
            peak_gops=control["peak_avx2_gops"],
        )
        sustained = evaluate_roofline(
            name, **work, elapsed_ms=statistics.median(elapsed), peak_bw_gbs=control["median_bw_gbs"],
            peak_gops=control["median_avx2_gops"],
        )
        # Keep the primary elapsed time and rates on the median sample basis.
        streaming[name] = {
            **sustained, "statistic": "median_vs_median", "stream_ms": elapsed,
            "sustained_passed": sustained["passed"], "peak": {**peak, "statistic": "best_vs_best"},
            "passed": sustained["passed"] and peak["passed"],
        }
    return {
        "passed": all(row["passed"] for row in (*paired.values(), *streaming.values())),
        "paired_ab": paired,
        "roofline": streaming,
    }


def _run_checks() -> dict[str, Any]:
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
    mca_sgm = verify_codegen_and_mca(
        (ROOT / "src" / "simd_stereo_avx2.cpp").read_text(encoding="utf-8"),
        "_ZN6slimcv4simd27sgm_scanline_horiz_u16_avx2EPKtPjPtS4_mmbtt",
        required_patterns=(r"\bvpminuw\b", r"\bvpaddusw\b", r"\bvpsubusw\b"),
        forbidden_patterns=(r"\bcallq?\b", r"\bmalloc\b"),
        include_dirs=(ROOT / "include", ROOT / "src"),
        flags=("-mavx2", "-DSLIMCV_AVX2", "-ffp-contract=off"),
        mcpu="haswell",
    )
    mca_fast9 = verify_codegen_and_mca(
        (ROOT / "src" / "simd_fast_avx2.cpp").read_text(encoding="utf-8"),
        "_ZN6slimcv4simd24fast9_u8_bitmask_16_avx2EPKhlh",
        required_patterns=(r"\bvpaddusb\b", r"\bvpsubusb\b", r"\bvpcmpgtb\b", r"\bvpmovmskb\b"),
        forbidden_patterns=(r"\bcallq?\b", r"\bmalloc\b"),
        include_dirs=(ROOT / "include", ROOT / "src"),
        flags=("-mavx2", "-DSLIMCV_AVX2", "-ffp-contract=off"),
        mcpu="haswell",
    )
    mca_dis_stats = verify_codegen_and_mca(
        (ROOT / "src" / "simd_optical_flow_avx2.cpp").read_text(encoding="utf-8"),
        "_ZN6slimcv4simd29dis_patch_template_stats_avx2EPKfS2_iRfS3_S3_S3_S3_",
        required_patterns=(r"\bvaddps\b", r"\bvmulps\b"),
        forbidden_patterns=(r"\bcallq?\b", r"\bmalloc\b"),
        include_dirs=(ROOT / "include", ROOT / "src"),
        flags=("-mavx2", "-DSLIMCV_AVX2", "-ffp-contract=off"),
        mcpu="haswell",
    )
    roof = {}
    try:
        observations = _measure()
        roof = calibrate_host_roofline(observations)
        empirical = _assess_empirical(observations, roof)
    except (OSError, RuntimeError, ValueError) as exc:
        empirical = {"passed": False, "error": str(exc)}
    overall = (
        bool(mca_bool.get("passed"))
        and bool(mca_poly.get("passed"))
        and bool(mca_sgm.get("passed"))
        and bool(mca_fast9.get("passed"))
        and bool(mca_dis_stats.get("passed"))
        and bool(empirical.get("passed"))
    )

    return {
        "schema_version": 1,
        "passed": overall,
        "host_roofline": roof,
        "codegen_and_mca": {
            "convert_f64_to_bool_avx2": mca_bool,
            "polygon_points_avx2": mca_poly,
            "sgm_scanline_horiz_u16_avx2": mca_sgm,
            "fast9_u8_bitmask_16_avx2": mca_fast9,
            "dis_patch_template_stats_avx2": mca_dis_stats,
        },
        "empirical": empirical,
    }


def _speedups(receipt: dict[str, Any]) -> dict[str, Any]:
    paired = receipt["empirical"].get("paired_ab", {})
    return {
        ("orient2d_filter_speedup" if key == "orient2d" else f"{key}_speedup"): paired.get(name, {}).get("speedup")
        for key, name in _KERNELS.items()
    }


def _project_metrics(receipt: dict[str, Any]) -> dict[str, float]:
    if not receipt["passed"]:
        return {}
    roof = receipt["host_roofline"]
    metrics = {**_speedups(receipt), "dram_bw_gbs": roof.get("dram_bw_gbs"),
               "peak_avx2_gops": roof.get("peak_avx2_gops")}
    for key, value in metrics.items():
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"missing or invalid performance metric: {key}")
    return metrics


def _summary(receipt: dict[str, Any]) -> dict[str, Any]:
    empirical = receipt["empirical"]
    checks = receipt["codegen_and_mca"]
    mca = {key: checks[name].get("llvm_mca", {}) for key, name in _KERNELS.items() if name in checks}
    return {
        "passed": receipt["passed"],
        "host_roofline": receipt["host_roofline"],
        "empirical_error": empirical.get("error"),
        "roofline_efficiency": {k: v["efficiency"] for k, v in empirical.get("roofline", {}).items()},
        "peak_roofline_efficiency": {k: v["peak"]["efficiency"] for k, v in empirical.get("roofline", {}).items()},
        "mca_bool_status": mca["bool"].get("status"),
        **{f"mca_{k}_ipc": row.get("ipc") for k, row in mca.items()},
        **_speedups(receipt),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SlimCV Layer 4 KernelVerify performance gates")
    parser.add_argument("--receipt", type=Path, default=Path("build/verify-receipts/perf-verify.json"))
    parser.add_argument("--kernelverify", action="store_true", help="Emit a KernelVerify performance project result")
    args = parser.parse_args(argv)
    path = args.receipt if args.receipt.is_absolute() else ROOT / args.receipt
    try:
        receipt = _run_checks()
        if args.kernelverify:
            receipt["metrics"] = _project_metrics(receipt)
        evidence = json.dumps(receipt, indent=2, allow_nan=False)
    except (OSError, ValueError, RuntimeError) as exc:
        receipt = {"schema_version": 1, "passed": False, "error": str(exc)}
        evidence = json.dumps(receipt, indent=2)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(evidence + "\n", encoding="utf-8", newline="\n")
    except OSError as exc:
        print(json.dumps({"passed": False, "metrics": {}, "receipt": None, "error": str(exc)}))
        return 1
    if args.kernelverify:
        summary = {"passed": receipt["passed"], "metrics": receipt.get("metrics", {}), "receipt": str(path)}
    else:
        summary = receipt if "error" in receipt else _summary(receipt)
    print(json.dumps(summary, allow_nan=False))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
