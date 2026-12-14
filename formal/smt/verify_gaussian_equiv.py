"""Bounded Gaussian AVX2 window, replay and pipeline rewrite refinements."""

import argparse
import json
import re

import z3

if __package__:
    from .gaussian_checks import valid_gaussian_checks
    from .gaussian_ir import binary, rounded, window
    from .llvm_ir import Checks, Function, IRError, SRC, bv, compile_ir, pack, unpack
else:
    from gaussian_checks import valid_gaussian_checks
    from gaussian_ir import binary, rounded, window
    from llvm_ir import Checks, Function, IRError, SRC, bv, compile_ir, pack, unpack


TAPS = (5, 9, 17)


def _slice(source, start, end):
    if source.count(start) != 1:
        raise IRError(f"expected one Gaussian source marker: {start}")
    first = source.index(start)
    return source[first:source.index(end, first + len(start))]


def _extract(source, pattern):
    matches = re.findall(pattern, source, re.S)
    if len(matches) != 1:
        raise IRError(f"expected one Gaussian source region matching {pattern}")
    return matches[0]


def _mutate(text, before, after):
    if text.count(before) != 1:
        raise IRError(f"Gaussian mutation site changed: {before}")
    return text.replace(before, after)


def _windows(simd, band):
    # Keep the load/add/multiply/store bodies and the fixed index sequences
    # intact. Specialize the bounds, not the arithmetic, in the C++ harness.
    helpers = _slice(simd, "__m256d load4(const double* p)", "template<class Sources, class Output>")
    kernels = _slice(simd, "struct Gaussian8 {", "} // namespace\n\nbool gaussian_band(")
    # The index-pack lambdas must inline before constant-bound loop removal;
    # do not depend on the target's inlining cost threshold for 17 taps.
    kernels = re.sub(r"(\[&?\](?:<std::size_t\.\.\. \w>)?\([^()\n]*\)) \{",
                     r"\1 __attribute__((always_inline)) {", kernels)
    columns = _slice(band, "struct Columns {", "\n    };") + "\n    };"
    folded = _slice(kernels, "template<class Sources, class Output>\nvoid gaussian_folded(", "\nvoid gaussian_vertical_pair(")
    wrong_pair = _mutate(folded, "src[2*r-k]+x", "src[k]+x").replace("gaussian_folded(", "wrong_pair(")
    product = "_mm256_mul_pd(load4(center+x),wc)"
    wrong_zero = _mutate(folded, f"_mm256_add_pd(_mm256_setzero_pd(),{product})", product).replace(
        "gaussian_folded(", "wrong_zero(")
    # Specialize one four-lane half of the paired nine-tap update. The two
    # entering rows are already widened, as at the refill.next -> fold boundary.
    pair = _slice(kernels, "void gaussian_vertical_pair(", "template<class Sources, class Output>")
    fold = _slice(pair, "const auto w0 =", "\n    for (std::size_t x = 0;")
    rows = ",".join(f"row+{4*i}" for i in range(10))
    code = [f"""
{helpers}
{kernels}
{columns}
{wrong_pair}
{wrong_zero}
extern "C" void pair9(double* row, const double* kernel) {{
    GaussianRefill refill{{}};
    double* src[] = {{{rows}}};
    {fold}
    fold(0,load4(src[8]),load4(src[9]));
}}
"""]
    for taps in TAPS:
        r = taps // 2
        code.append(f"""
extern "C" void folded{taps}(const double* row, const double* kernel, float* out) {{
    [[clang::always_inline]] gaussian_folded(Columns{{row}},out,24,kernel,{r});
}}
extern "C" void ordered{taps}(const double* row, const double* kernel, float* out) {{
    [[clang::always_inline]] gaussian_ordered(Columns{{row}},out,0,5,kernel,{taps});
}}
""")
    for mutant in ("wrong_pair", "wrong_zero"):
        code.append(f"""
extern "C" void {mutant}5(const double* row, const double* kernel, float* out) {{
    [[clang::always_inline]] {mutant}(Columns{{row}},out,8,kernel,2);
}}
""")
    return "\n".join(code)


def _geometry(band):
    # Derive the region classifier from the actual call arguments in finish_row.
    # One complete strip has no borrowed seam, so fresh == width, start == 0.
    groups = _extract(band, r"const auto groups = [^\n]+;")
    sizes = _extract(band, r"const auto full = [^\n]+;")
    vbegin, vend = _extract(band, r"if \(full != fresh\) \{\s*gaussian_ordered\(window,row,([^,]+),([^,]+),kernel,taps,&refill\);")
    first, span = _extract(band, r"gaussian_folded\(Columns\{row\},dst\+([^,]+),([^,]+),kernel,r\);")
    left = _extract(band, r"if \(!start\) \{\s*for [^\n]+\n\s*row\[-1-std::ptrdiff_t\(k\)\] = row\[([^\]]+)\];")
    right = _extract(band, r"if \(last\) \{\s*for [^\n]+\n\s*row\[width\+k\] = row\[([^\]]+)\];")
    lend = _extract(band, r"gaussian_ordered\(Columns\{row-r\},dst,0,([^,]+),kernel,taps\);")
    rbegin = _extract(band, r"gaussian_ordered\(Columns\{row-r\},dst,([^,]+),width,kernel,taps\);")
    bad_left = _mutate(left, ": k", ": k+1")
    return f"""
extern "C" unsigned regions(std::size_t width, std::size_t r, std::size_t x) {{
    const auto fresh = width;
    {groups}
    {sizes}
    return (x < full) | ((x >= {vbegin} && x < {vend}) << 1)
        | ((x >= {first} && x < ({first})+({span})) << 2)
        | ((x < {lend}) << 3) | ((x >= {rbegin} && x < width) << 4);
}}
extern "C" std::size_t boundary(std::ptrdiff_t x, std::size_t n, bool nearest) {{
    return slimcv::detail::gaussian_boundary(x,n,nearest ? Border::nearest : Border::reflect);
}}
extern "C" std::size_t halo(std::size_t width, std::size_t k, bool nearest, bool high) {{
    const auto border = nearest ? Border::nearest : Border::reflect;
    return high ? ({right}) : ({left});
}}
extern "C" std::size_t bad_halo(std::size_t k, bool nearest) {{
    const auto border = nearest ? Border::nearest : Border::reflect;
    return {bad_left};
}}
"""


def _replay(simd, band, image):
    refill = _slice(simd, "struct GaussianRefill {", "\n};")
    update = _extract(refill, r"const auto bits = [^;]+;\s*largest = [^;]+;")
    special = _extract(refill, r"const auto special = [^;]+;")
    observe = _extract(refill, r"lowest = _mm_min_epi32\([^;]+;")
    zero = _extract(refill, r"const auto zero = [^;]+;")
    compare = _extract(refill, r"_mm_movemask_ps\(_mm_castsi128_ps\((.+?)\)\) != 0;")
    # The integer reductions below end immediately before the movemask.
    # Require the actual false -> replay -> original loop control edges too.
    _extract(refill, r"if \(_mm256_movemask_ps\(_mm256_castsi256_ps\(special\)\)\) return false;")
    _extract(refill, r"if \(!std::isfinite\(v\)\) return false;")
    _extract(refill, r"if \(!widen\(first\) \|\| \(second.input && !widen\(second\)\)\) return false;")
    _extract(refill, r"observe\(_mm_set_ss\(v\)\);")
    _extract(simd, r"refill->observe\(rounded\);")
    _extract(simd, r"refill->observe\(_mm_set_ss\(rounded\)\);")
    _extract(band, r"if \(refill.negative_zero\(\)\) return false;")
    _extract(refill, r"observe\(lo\);\s*observe\(hi\);")
    _extract(refill, r"if \(negative_zero\(\)\) return false;")
    _extract(band, r"if \(!refill.finish\(full,fresh\)\) return false;")
    _extract(band, r"if \(!refill.finish\(full,fresh\) \|\| !finish_row\(i,window,refill\)\) return false;")
    _extract(band, r"if \(!refill.finish\(full,fresh\) \|\| !finish_row\(i,window,refill\) \|\|\s*!finish_row\(i\+1,window\+1,refill\)\) return false;")
    request = _extract(image, r"if \(!simd::gaussian_band\([^;]+?\)\)\s*replay.store\(true,std::memory_order_relaxed\);")
    request = re.sub(r"simd::gaussian_band\([^)]*\)", "band_ok", request).replace(
        "replay.store(true,std::memory_order_relaxed)", "replay = true")
    accept = _extract(image, r"if \(!replay.load\(std::memory_order_relaxed\)\) return;")
    accept = accept.replace("replay.load(std::memory_order_relaxed)", "replay").replace("return;", "return true;")
    classify = f"""
extern "C" REG_ABI __m256i classify(__m256i a, __m256i b) {{
    auto largest = _mm256_setzero_si256();
    {{const auto v = _mm256_castsi256_ps(a); {update}}}
    {{const auto v = _mm256_castsi256_ps(b); {update}}}
    {special}
    return special;
}}
"""
    bad = _mutate(classify, "0x7f7fffff", "0x7f800000").replace("classify(", "miss_inf(")
    return classify + bad + f"""
extern "C" REG_ABI __m128i negative_zero(__m128i a, __m128i b) {{
    auto lowest = _mm_setzero_si128();
    {{const auto v = _mm_castsi128_ps(a); {observe}}}
    {{const auto v = _mm_castsi128_ps(b); {observe}}}
    {zero}
    return {compare};
}}
extern "C" bool commit_band(bool band_ok, bool replay) {{
    {request}
    {accept}
    return false;
}}
"""


def _rewrites(cpu, gpu):
    same = _slice(cpu, "std::uint64_t bits(double x)", "enum GaussianMode")
    identity = _slice(cpu, "bool identity(const Transform& t,", "\n}") + "\n}"
    cache = _slice(gpu, "struct CachedPlan {", "\n};")
    gpu_same = _slice(cache, "const auto same =", "\n        };") + "\n        };"
    # Give the extracted predicate a stable name, avoiding local-lambda
    # mangling and quoted basic-block identifiers in the register lifter.
    gpu_same = gpu_same.replace("const auto same = []", "bool gpu_same")
    mutant = _mutate(same[same.index("bool same_op("):], " && a.precision == b.precision", "").replace(
        "same_op(", "ignore_precision(")
    code = [f"""
using namespace slimcv::pipeline;
{same}
{identity}
{mutant}
{gpu_same}
extern "C" bool can_copy(bool fast, std::size_t radius) {{
    Transform a{{Op::gaussian}};
    a.precision = fast ? GaussianPrecision::fast : GaussianPrecision::precise;
    return identity(a,DType::f32,2,radius);
}}
"""]
    for name, target in (("cpu_share", "same_op"), ("gpu_cache", "gpu_same"), ("bad_share", "ignore_precision")):
        code.append(f"""
extern "C" bool {name}(bool fast_a, bool fast_b, double sa, double sb, double ta, double tb,
                        bool near_a, bool near_b) {{
    Transform a{{Op::gaussian, sa, near_a ? Border::nearest : Border::reflect, ta,
                fast_a ? GaussianPrecision::fast : GaussianPrecision::precise}};
    Transform b{{Op::gaussian, sb, near_b ? Border::nearest : Border::reflect, tb,
                fast_b ? GaussianPrecision::fast : GaussianPrecision::precise}};
    return {target}(a,b);
}}
""")
    return "\n".join(code)


def harness():
    def source(name):
        return (SRC / name).read_text(encoding="utf-8")

    simd = source("simd_avx2.cpp")
    band = _slice(simd, "bool gaussian_band(const float* image,", "\n}\n\nnamespace {")
    return """
#include <bit>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <type_traits>
#include <utility>
#include "image_gaussian.hpp"
#include "slimcv/pipeline_image.hpp"
#pragma clang fp contract(off)
#if defined(_WIN32) && defined(__x86_64__)
#define REG_ABI __attribute__((sysv_abi))
#else
#define REG_ABI
#endif
using slimcv::Border;
""" + _windows(simd, band) + _geometry(band) + _replay(simd, band, source("image.cpp")) + _rewrites(
        source("pipeline_image.cpp"), source("pipeline_gpu.cpp"))


def _reference(samples, weights, folded):
    """Scalar per-lane contract of convolve_impl's symmetric and ordered paths."""
    total = z3.fpPlusZero(z3.Float64())
    if folded:
        r = len(samples) // 2
        total = binary(z3.fpAdd, total, binary(z3.fpMul, samples[r], weights[r]))
        terms = (binary(z3.fpAdd, samples[k], samples[-1-k]) for k in range(r))
    else:
        terms = samples
    for sample, weight in zip(terms, weights):
        total = binary(z3.fpAdd, total, binary(z3.fpMul, sample, weight))
    return rounded(total, 32)


def _arithmetic(checks, ir):
    row = [z3.FP(f"p{i}", z3.Float64()) for i in range(40)]
    weights = [z3.FP(f"w{i}", z3.Float64()) for i in range(17)]
    for taps in TAPS:
        for mode, count in (("folded", 24), ("ordered", 5)):
            actual = window(ir, f"{mode}{taps}", {"row": row[:count+taps-1], "kernel": weights[:taps]}, "out", count)
            violations = [value != _reference(row[i:i+taps], weights, mode == "folded")
                          for i, value in enumerate(actual)]
            # SMT FP equality (not fp.eq) distinguishes the signs of zero.
            checks.check(f"gaussian.{mode}.{taps}", z3.Or(*violations),
                         detail=f"compiled {count} output lanes, {taps} taps, binary64 RNE -> binary32; "
                                + ("16+8 center then outside-in pairs" if mode == "folded" else "4+1 left-to-right"))
    pair = window(ir, "pair9", {"row": row.copy(), "kernel": weights[:5]}, "row", 8)
    checks.check("gaussian.vertical_pair.9", z3.Or(*(
        result != rounded(_reference(row[i:i+33:4], weights, True), 64) for i, result in enumerate(pair))),
        detail="two adjacent four-lane vertical windows; round to float before re-widening")

    kernel = [z3.FPVal(w/16, z3.Float64()) for w in (1, 4, 6, 4, 1)]
    impulse = [z3.FPVal(int(i == 3), z3.Float64()) for i in range(12)]
    bad = window(ir, "wrong_pair5", {"row": impulse, "kernel": kernel}, "out", 8)
    checks.check("gaussian.mutant.pair", bad[0] != _reference(impulse[:5], kernel, True), negative=True,
                 detail="compiled src[k] instead of its mirror; unit impulse in column 3")
    zeros = {"row": [z3.fpMinusZero(z3.Float64())] * 28, "kernel": kernel}
    good = window(ir, "folded5", zeros, "out", 24)
    bad = window(ir, "wrong_zero5", zeros, "out", 8)
    positive_zero = z3.fpPlusZero(z3.Float32())
    checks.check("gaussian.signed_zero", z3.Or(*(v != positive_zero for v in good)),
                 detail="all -0 inputs and positive weights retain the reference initial +0")
    checks.check("gaussian.mutant.zero", bad[0] != positive_zero, negative=True,
                 detail="compiled removal of initial +0 leaves a negative zero on all -0 inputs")


def _geometry_checks(checks, ir):
    x, w, k = z3.BitVecs("x width offset", 64)
    near, high = z3.BitVecs("nearest high", 1)
    halo = Function(ir, "halo").run(w, k, near, high)
    edge = z3.If(near == 1, bv(0, 64), k)
    mismatch = [z3.And(z3.UGE(w, 64), z3.ULE(w, 136), z3.ULT(k, 8),
                       halo.differs(z3.If(high == 1, w-1-edge, edge)))]
    boundary = Function(ir, "boundary")
    for n in (1, 2, 3, 8, 64, 65):
        # Generate the independent sequence by walking outward, duplicating
        # each endpoint. Include repeated crossings of sub-radius dimensions.
        period = list(range(n)) + list(reversed(range(n)))
        result = boundary.run(x, n, near)
        for i in range(-8, n+8):
            expected = z3.If(near == 1, bv(min(n-1, max(i, 0)), 64), bv(period[i % (2*n)], 64))
            mismatch.append(z3.simplify(z3.substitute(result.differs(expected), (x, bv(i, 64)))))
    checks.check("gaussian.boundary", z3.Or(*mismatch),
                 detail="compiled nearest/reflect, n=1,2,3,8,64,65 ±8; both horizontal halos on strips 64..136")
    bad = Function(ir, "bad_halo").run(0, 0)
    checks.check("gaussian.mutant.border", z3.And(bad.defined, bad.bits != 0), negative=True,
                 detail="compiled k+1 instead of k at first left reflect sample")

    regions = Function(ir, "regions")
    violations = []
    for taps in TAPS:
        r = taps // 2
        actual = regions.run(w, r, x)
        vstop = w - z3.URem(w, 8)
        hstop = w - r - z3.URem(w-2*r, 8)
        vertical = z3.If(x < vstop, bv(1, 32), bv(2, 32))
        horizontal = z3.If(x < r, bv(8, 32), z3.If(x < hstop, bv(4, 32), bv(16, 32)))
        expected = z3.If(x < w, vertical | horizontal, bv(0, 32))
        violations.append(z3.And(w >= 64, w <= 136, x >= 0, x <= w+8, actual.differs(expected)))
    checks.check("gaussian.tails", z3.Or(*violations),
                 detail="all columns of single strips 64..136, radii 2/4/8; only complete eight-lane interiors fold")


def _replay_checks(checks, ir):
    a, b = z3.BitVecs("raw_a raw_b", 256)
    special = Function(ir, "classify").run(a, b)
    zero = Function(ir, "negative_zero").run(z3.Extract(127, 0, a), z3.Extract(127, 0, b))
    lanes = list(zip(unpack(a, 32), unpack(b, 32), strict=True))
    mask = lambda test: z3.If(test, bv(-1, 32), bv(0, 32))
    expected = pack([mask(z3.Or(*(z3.Extract(30, 23, v) == 255 for v in pair))) for pair in lanes])
    zero_mask = pack([mask(z3.Or(*(v == 0x80000000 for v in pair))) for pair in lanes[:4]])
    prior, msvc = z3.BitVecs("prior_replay msvc", 1)
    tail = z3.BitVec("tail_bits", 32)
    value = z3.fpBVToFP(tail, z3.Float32())
    # The source-checked scalar tail uses std::isfinite, then observe on MSVC.
    finite = z3.Not(z3.Or(z3.fpIsNaN(value), z3.fpIsInf(value)))
    band_ok = z3.And(special.bits == 0, finite,
                     z3.Or(msvc == 0, z3.And(zero.bits == 0, tail != 0x80000000)))
    commit = Function(ir, "commit_band").run(z3.If(band_ok, bv(1, 1), bv(0, 1)), prior)
    allowed = z3.And(expected == 0, prior == 0, z3.Extract(30, 23, tail) != 255,
                     z3.Or(msvc == 0, z3.And(zero_mask == 0, tail != 0x80000000)))
    ok = z3.If(allowed, bv(1, 1), bv(0, 1))
    checks.check("gaussian.replay", z3.Or(special.differs(expected), zero.differs(zero_mask), commit.differs(ok)),
                 detail="two arbitrary eight-lane binary32 refills and a scalar tail: ±Inf/NaN force replay; prior replay sticks; "
                        "MSVC signed-min mask detects -0 across two four-lane inputs")
    bad = Function(ir, "miss_inf").run(0, 0x7f800000)
    checks.check("gaussian.mutant.replay", z3.And(bad.defined, bad.bits == 0), negative=True,
                 detail="compiled > +Inf threshold misses +Inf in the second refill")


def _rewrite_checks(checks, ir):
    a, b, left, right = z3.BitVecs("fast_a fast_b near_a near_b", 1)
    s, t, u, v, radius = z3.BitVecs("sigma_a sigma_b truncate_a truncate_b radius", 64)
    equal = z3.And(a == b, left == right, s == t, u == v)
    expected = z3.If(equal, bv(1, 1), bv(0, 1))
    guards = [Function(ir, name).run(a, b, s, t, u, v, left, right).differs(expected)
              for name in ("cpu_share", "gpu_cache")]
    copy = Function(ir, "can_copy").run(a, radius)
    guards.append(copy.differs(z3.If(radius == 0, a, bv(0, 1))))
    checks.check("gaussian.precision", z3.Or(*guards),
                 detail="CPU sharing and GPU cache compare precision, border and parameter bits; "
                        "only fast 2D f32 zero-radius passes can become a copy")
    bad = Function(ir, "bad_share").run(0, 1, s, s, u, u, 1, 1)
    checks.check("gaussian.mutant.precision", z3.And(bad.defined, bad.bits == 1), negative=True,
                 detail="compiled removal of precision equality allows precise/fast CSE with identical parameters")


def verify(checks):
    ir = compile_ir(harness(), avx2=True)
    _arithmetic(checks, ir)
    _geometry_checks(checks, ir)
    _replay_checks(checks, ir)
    _rewrite_checks(checks, ir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a formal-runner JSON object")
    parser.add_argument("--kernelverify", action="store_true", help="emit KernelVerify lowercase statuses")
    args = parser.parse_args(argv)
    checks = Checks()
    try:
        verify(checks)
    except (IRError, OSError, ValueError, KeyError, IndexError, z3.Z3Exception) as exc:
        checks.rows.append(dict(name="gaussian.harness", status="ERROR", kind="setup", detail=str(exc)))
    passed = valid_gaussian_checks(checks.rows)
    if args.kernelverify:
        for row in checks.rows:
            row["status"] = row["status"].lower()
        print(json.dumps(dict(passed=passed, checks=checks.rows)))
    elif args.json:
        print(json.dumps(dict(tool="verify_gaussian_equiv", passed=passed, checks=checks.rows)))
    else:
        for row in checks.rows:
            print(f"{row['status']:7} {row['name']}  {row['detail']}")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
