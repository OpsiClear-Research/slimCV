"""Verify AVX2 FAST-9 circular 9-of-16 bright/dark arc equivalence and wrap-around."""

import z3

if __package__:
    from .c_checks import valid_fast_checks
    from .llvm_ir import Function, IRError, ROOT, bv, compile_ir, pack, run_cli, unpack
else:
    from c_checks import valid_fast_checks
    from llvm_ir import Function, IRError, ROOT, bv, compile_ir, pack, run_cli, unpack


def _slice_fast_pin() -> str:
    source = (ROOT / "src" / "simd_fast_avx2.cpp").read_text(encoding="utf-8")
    start = "// FORMAL_PIN_START:FAST_SIMD"
    end = "// FORMAL_PIN_END:FAST_SIMD"
    if source.count(start) != 1 or source.count(end) != 1:
        raise IRError("missing or ambiguous FAST_SIMD markers in src/simd_fast_avx2.cpp")
    i = source.index(start)
    j = source.index(end, i + len(start))
    return source[i : j + len(end)]


def _extract_between(text: str, start: str, end: str) -> str:
    if text.count(start) != 1 or text.count(end) != 1:
        raise IRError(f"expected single slice between {start!r} and {end!r} in FAST_SIMD pin")
    i = text.index(start)
    j = text.index(end, i + len(start))
    return text[i : j + len(end)]


def _harness() -> str:
    pin = _slice_fast_pin()

    thresh_setup = _extract_between(
        pin,
        "    const __m128i sign128 = _mm_set1_epi8(static_cast<char>(0x80));",
        "    const __m128i lo_s = _mm_xor_si128(_mm_subs_epu8(cp, t128), sign128);",
    ).replace("_mm_loadu_si128(reinterpret_cast<const __m128i*>(center))", "cp_arg")
    if "cp_arg" not in thresh_setup:
        raise IRError("failed to specialize center load in FAST_SIMD threshold setup")

    tap_expr = _extract_between(
        pin,
        "        const __m128i v_s = _mm_xor_si128(",
        "        return _mm256_set_m128i(dark, bright);",
    ).replace("_mm_loadu_si128(reinterpret_cast<const __m128i*>(center + off))", "v_arg")
    if "v_arg" not in tap_expr:
        raise IRError("failed to specialize tap load in FAST_SIMD tap_expr")

    diag_expr = _extract_between(
        pin,
        "    const __m256i diag = _mm256_or_si256(",
        "        _mm256_or_si256(_mm256_and_si256(p[8], p[12]), _mm256_and_si256(p[12], p[0])));",
    )

    doubling_expr = _extract_between(
        pin,
        "    __m256i p2[16];",
        "    for (int k = 0; k < 16; ++k) {\n        any9 = _mm256_or_si256(any9, _mm256_and_si256(p8[k], p[(k + 8) & 15]));\n    }",
    )

    wrong_wrap_expr = doubling_expr.replace(
        "p[(k + 8) & 15]",
        "((k + 8 < 16) ? p[k + 8] : _mm256_setzero_si256())",
    )
    if wrong_wrap_expr == doubling_expr:
        raise IRError("failed to build wrong_arc_wrap mutant from FAST_SIMD")

    p_args = ", ".join(f"__m256i r{k}" for k in range(16))
    p_init = ", ".join(f"r{k}" for k in range(16))

    return f"""
#include <cstdint>
#include <immintrin.h>

#if defined(_WIN32) && defined(__x86_64__)
#define REG_ABI __attribute__((sysv_abi))
#else
#define REG_ABI
#endif

extern "C" REG_ABI __m256i fast9_threshold_masks(
    __m128i cp_arg, __m128i v_arg, std::uint8_t threshold) noexcept {{
{thresh_setup}
    auto eval_tap = [&]() noexcept -> __m256i {{
{tap_expr}
    }};
    return eval_tap();
}}

extern "C" REG_ABI __m256i fast9_compass_diag({p_args}) noexcept {{
    __m256i p[16] = {{{p_init}}};
{diag_expr}
    return diag;
}}

extern "C" REG_ABI __m256i fast9_doubling_any9({p_args}) noexcept {{
    __m256i p[16] = {{{p_init}}};
{doubling_expr}
    return any9;
}}

extern "C" REG_ABI __m256i fast9_wrong_arc_wrap_mutant({p_args}) noexcept {{
    __m256i p[16] = {{{p_init}}};
{wrong_wrap_expr}
    return any9;
}}
"""


def _qfbv_check(checks, name, violation, *, detail, witness=None, negative=False):
    solver = z3.SolverFor("QF_BV")
    solver.set(timeout=30000)
    solver.add(violation)
    answer = solver.check()
    if answer == z3.unknown:
        status = "UNKNOWN"
        detail += f"; {solver.reason_unknown()}"
    elif answer == z3.unsat:
        status = "MISSED" if negative else "PROVED"
        detail += " (UNSAT)"
    else:
        status = "CAUGHT" if negative else "FAILED"
        detail += " (SAT)"
        if witness:
            detail += " " + witness(solver.model())
    checks.rows.append(dict(
        name=name, status=status, kind="negative" if negative else "positive", detail=detail,
    ))


def _sat_add_u8(a, b):
    s = z3.ZeroExt(1, a) + z3.ZeroExt(1, b)
    return z3.If(z3.UGT(s, 255), bv(255, 8), z3.Extract(7, 0, s))


def _sat_sub_u8(a, b):
    return z3.If(z3.UGE(a, b), a - b, bv(0, 8))


def _scalar_any9_bv(rings):
    any9 = bv(0, rings[0].size())
    for s in range(16):
        run = rings[s]
        for j in range(1, 9):
            run = run & rings[(s + j) & 15]
        any9 = any9 | run
    return any9


def verify(checks):
    """Verify compiled FAST-9 AVX2 threshold bias, compass early-out, and 9-of-16 arc doubling."""
    ir = compile_ir(_harness(), avx2=True, optimization="-O3")

    # 1. Signed-XOR-0x80 threshold bias equivalence across 16 uint8_t lanes.
    cp = z3.BitVec("cp", 128)
    v = z3.BitVec("v", 128)
    thresh = z3.BitVec("threshold", 8)
    t_res = Function(ir, "fast9_threshold_masks").run(cp, v, thresh)

    ref_bright = []
    ref_dark = []
    for cl, vl in zip(unpack(cp, 8), unpack(v, 8)):
        hi = _sat_add_u8(cl, thresh)
        lo = _sat_sub_u8(cl, thresh)
        ref_bright.append(z3.If(z3.UGT(vl, hi), bv(0xFF, 8), bv(0x00, 8)))
        ref_dark.append(z3.If(z3.ULT(vl, lo), bv(0xFF, 8), bv(0x00, 8)))
    ref_masks = z3.Concat(pack(ref_dark), pack(ref_bright))
    _qfbv_check(
        checks,
        "fast9.signed_xor_threshold_equiv",
        t_res.differs(ref_masks),
        detail="AVX2 XOR-0x80 signed cmpgt equals exact uint8 bright (v > cp + t) and dark (v < cp - t) across 16 lanes",
    )

    # 2. Compass early-out soundness: if diag == 0 in a lane, no 9-of-16 circular arc exists.
    p_vars = [z3.BitVec(f"p{k}", 256) for k in range(16)]
    diag_res = Function(ir, "fast9_compass_diag").run(*p_vars)
    any9_res = Function(ir, "fast9_doubling_any9").run(*p_vars)
    scalar_any9 = _scalar_any9_bv(p_vars)

    # Every bit of any9 must imply the corresponding bit of diag is 1: (scalar_any9 & ~diag) == 0.
    _qfbv_check(
        checks,
        "fast9.compass_early_out_sound",
        z3.Or(z3.Not(diag_res.defined), (scalar_any9 & ~diag_res.bits) != 0),
        detail="compass diagonal filter {0,4,8,12} never falsely rejects any 9-of-16 circular arc",
    )

    # 3. Doubling network (p2 -> p4 -> p8 -> any9) bit-equivalence to circular 9-of-16 arc check.
    #    Also proves combined bright|dark 16-bit movemask equivalence when each pixel-lane is 0x00/0xFF.
    _qfbv_check(
        checks,
        "fast9.doubling_arc9_equiv_scalar",
        any9_res.differs(scalar_any9),
        detail="compiled AVX2 doubling network p2->p4->p8->any9 equals circular 9-of-16 arc check across 256 parallel bits",
    )

    # 4. Negative control: wrong_arc_wrap omits circular wrap-around at index (k + 8) & 15.
    mut_res = Function(ir, "fast9_wrong_arc_wrap_mutant").run(*p_vars)

    def _witness(model):
        got = model.eval(mut_res.bits, True).as_long()
        want = model.eval(scalar_any9, True).as_long()
        diff = got ^ want
        bit = (diff & -diff).bit_length() - 1
        ring_bits = [(model.eval(pk, True).as_long() >> bit) & 1 for pk in p_vars]
        return f"bit={bit}, ring={''.join(str(b) for b in ring_bits)}, mutant={(got>>bit)&1}, expected={(want>>bit)&1}"

    _qfbv_check(
        checks,
        "fast9.mutant.wrong_arc_wrap",
        z3.And(mut_res.defined, mut_res.bits != scalar_any9),
        negative=True,
        detail="wrong_arc_wrap mutant drops circular modulo-16 wrap and misses wrap-around 9-arcs",
        witness=_witness,
    )


def main(argv=None):
    return run_cli("verify_fast_simd", verify, validator=valid_fast_checks, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
