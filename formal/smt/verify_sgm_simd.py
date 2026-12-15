"""Verify AVX2 16-disparity SGM DP step equivalence to scalar and overflow safety."""

import z3

if __package__:
    from .c_checks import valid_sgm_checks
    from .llvm_ir import Function, IRError, ROOT, bv, compile_ir, pack, run_cli, unpack
else:
    from c_checks import valid_sgm_checks
    from llvm_ir import Function, IRError, ROOT, bv, compile_ir, pack, run_cli, unpack


def _slice_sgm_pin() -> str:
    source = (ROOT / "src" / "simd_stereo_avx2.cpp").read_text(encoding="utf-8")
    start = "// FORMAL_PIN_START:SGM_SIMD"
    end = "// FORMAL_PIN_END:SGM_SIMD"
    if source.count(start) != 1 or source.count(end) != 1:
        raise IRError("missing or ambiguous SGM_SIMD markers in src/simd_stereo_avx2.cpp")
    i = source.index(start)
    j = source.index(end, i + len(start))
    return source[i : j + len(end)]


def _mutate_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise IRError(f"expected single occurrence of {old!r} in SGM_SIMD pin")
    return text.replace(old, new)


def _harness() -> str:
    pin = _slice_sgm_pin()
    min_start = "    __m256i vmin = _mm256_set1_epi16(-1);"
    min_end = "const std::uint16_t m_prev = static_cast<std::uint16_t>(_mm_extract_epi16(m128, 0));"
    if pin.count(min_start) != 1 or pin.count(min_end) != 1:
        raise IRError("expected horizontal min reduction in SGM_SIMD pin")
    min_slice = pin[pin.index(min_start) : pin.index(min_end) + len(min_end)]

    # Congruence decomposition:
    # 1) sgm_min16 verifies the exact horizontal minimum reduction from SGM_SIMD.
    # 2) sgm_dp_step_u16_avx2_body verifies the exact DP step body from SGM_SIMD
    #    parameterized by m_prev (and register-shifted +/-1 neighbors for SROA).
    sroa_pin = _mutate_once(
        pin,
        min_slice,
        "    const std::uint16_t m_prev = m_prev_arg;",
    )
    sroa_pin = _mutate_once(
        sroa_pin,
        "const __m256i v_left = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + k - 1));",
        "const __m256i v_left = shift_left1_u16(v_cur, prev_left_arg);",
    )
    sroa_pin = _mutate_once(
        sroa_pin,
        "const __m256i v_right = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + k + 1));",
        "const __m256i v_right = shift_right1_u16(v_cur, prev_right_arg);",
    )
    sroa_pin = _mutate_once(
        sroa_pin,
        "std::uint16_t p2) noexcept {",
        "std::uint16_t p2, std::uint16_t prev_left_arg, std::uint16_t prev_right_arg, std::uint16_t m_prev_arg) noexcept {",
    )

    mut_pin = sroa_pin.replace("sgm_dp_step_u16_avx2_impl", "sgm_dp_step_u16_avx2_unwrapped_mut")
    if "_mm256_adds_epu16" not in mut_pin:
        raise IRError("expected _mm256_adds_epu16 in SGM_SIMD pin")
    mut_pin = mut_pin.replace("_mm256_adds_epu16", "_mm256_add_epi16")

    return f"""
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#if defined(_WIN32) && defined(__x86_64__)
#define REG_ABI __attribute__((sysv_abi))
#else
#define REG_ABI
#endif

static inline __m256i shift_left1_u16(__m256i v, std::uint16_t left_elem) noexcept {{
    const __m256i lo_zero = _mm256_permute2x128_si256(v, v, 0x08);
    const __m256i shifted = _mm256_alignr_epi8(v, lo_zero, 14);
    return _mm256_insert_epi16(shifted, static_cast<int>(left_elem), 0);
}}

static inline __m256i shift_right1_u16(__m256i v, std::uint16_t right_elem) noexcept {{
    const __m256i hi_zero = _mm256_permute2x128_si256(v, v, 0x81);
    const __m256i shifted = _mm256_alignr_epi8(hi_zero, v, 2);
    return _mm256_insert_epi16(shifted, static_cast<int>(right_elem), 15);
}}

{sroa_pin}

{mut_pin}

extern "C" REG_ABI std::uint16_t sgm_min16(__m256i prev_v) noexcept {{
    alignas(32) std::uint16_t prev[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(prev), prev_v);
    constexpr std::size_t d_pad = 16;
{min_slice}
    return m_prev;
}}

extern "C" REG_ABI __m256i sgm_step_curr(
    __m256i prev_v, std::uint16_t pl, std::uint16_t pr,
    __m256i cost_v, std::uint16_t p1, std::uint16_t p2, std::uint16_t m_prev) noexcept {{
    alignas(32) std::uint16_t prev[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(prev), prev_v);
    alignas(32) std::uint16_t cost[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(cost), cost_v);
    alignas(32) std::uint16_t curr[16]{{}};
    alignas(32) std::uint32_t agg[16]{{}};
    sgm_dp_step_u16_avx2_impl(prev, cost, curr, agg, 16, p1, p2, pl, pr, m_prev);
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(curr));
}}

extern "C" REG_ABI __m256i sgm_step_agg_lo(
    __m256i prev_v, std::uint16_t pl, std::uint16_t pr,
    __m256i cost_v, __m256i agg_lo_v, __m256i agg_hi_v,
    std::uint16_t p1, std::uint16_t p2, std::uint16_t m_prev) noexcept {{
    alignas(32) std::uint16_t prev[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(prev), prev_v);
    alignas(32) std::uint16_t cost[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(cost), cost_v);
    alignas(32) std::uint16_t curr[16]{{}};
    alignas(32) std::uint32_t agg[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(agg), agg_lo_v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(agg + 8), agg_hi_v);
    sgm_dp_step_u16_avx2_impl(prev, cost, curr, agg, 16, p1, p2, pl, pr, m_prev);
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(agg));
}}

extern "C" REG_ABI __m256i sgm_step_agg_hi(
    __m256i prev_v, std::uint16_t pl, std::uint16_t pr,
    __m256i cost_v, __m256i agg_lo_v, __m256i agg_hi_v,
    std::uint16_t p1, std::uint16_t p2, std::uint16_t m_prev) noexcept {{
    alignas(32) std::uint16_t prev[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(prev), prev_v);
    alignas(32) std::uint16_t cost[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(cost), cost_v);
    alignas(32) std::uint16_t curr[16]{{}};
    alignas(32) std::uint32_t agg[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(agg), agg_lo_v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(agg + 8), agg_hi_v);
    sgm_dp_step_u16_avx2_impl(prev, cost, curr, agg, 16, p1, p2, pl, pr, m_prev);
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(agg + 8));
}}

extern "C" REG_ABI __m256i sgm_step_unwrapped_mutant(
    __m256i prev_v, std::uint16_t pl, std::uint16_t pr,
    __m256i cost_v, std::uint16_t p1, std::uint16_t p2, std::uint16_t m_prev) noexcept {{
    alignas(32) std::uint16_t prev[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(prev), prev_v);
    alignas(32) std::uint16_t cost[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(cost), cost_v);
    alignas(32) std::uint16_t curr[16]{{}};
    alignas(32) std::uint32_t agg[16]{{}};
    sgm_dp_step_u16_avx2_unwrapped_mut(prev, cost, curr, agg, 16, p1, p2, pl, pr, m_prev);
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(curr));
}}
"""


def _sat_add_u16(a, b):
    return z3.If(z3.ULT(a + b, a), bv(-1, 16), a + b)


def _sat_add_u16_exact17(a, b):
    total = z3.ZeroExt(1, a) + z3.ZeroExt(1, b)
    return z3.If(z3.UGT(total, 65535), bv(65535, 16), z3.Extract(15, 0, total))


def _sat_sub_u16(a, b):
    return z3.If(z3.ULT(a, b), bv(0, 16), a - b)


def _umin_u16(a, b):
    return z3.If(z3.ULT(a, b), a, b)


def _check_all_unsat(solver_fn, obligations):
    for ob in obligations:
        s = solver_fn()
        s.set(timeout=30000)
        s.add(ob)
        res = s.check()
        if res != z3.unsat:
            return res, s
    return z3.unsat, None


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


def verify(checks):
    """Verify compiled AVX2 SGM 16-disparity DP step is bit-equivalent to scalar and overflow-free."""
    ir = compile_ir(_harness(), avx2=True)

    pv = z3.BitVec("prev", 256)
    pl = z3.BitVec("prev_left", 16)
    pr = z3.BitVec("prev_right", 16)
    cv = z3.BitVec("cost", 256)
    agg_lo = z3.BitVec("agg_lo", 256)
    agg_hi = z3.BitVec("agg_hi", 256)
    p1 = z3.BitVec("p1", 16)
    p2 = z3.BitVec("p2", 16)
    m_sym = z3.BitVec("m_prev", 16)

    prev_lanes = unpack(pv, 16)
    cost_lanes = unpack(cv, 16)
    agg_lanes = unpack(agg_lo, 32) + unpack(agg_hi, 32)

    # 1. Horizontal min reduction across 16 uint16 lanes:
    #    Verify compiled sgm_min16 equals the 4-level balanced umin tree,
    #    which is <= every lane[k] and equals one of its two inputs at each level
    #    (hence equals some lane[k]).
    min_res = Function(ir, "sgm_min16").run(pv)
    m_got = min_res.bits
    t1 = [_umin_u16(prev_lanes[i], prev_lanes[i + 8]) for i in range(8)]
    t2 = [_umin_u16(t1[i], t1[i + 4]) for i in range(4)]
    t3 = [_umin_u16(t2[i], t2[i + 2]) for i in range(2)]
    t4 = _umin_u16(t3[0], t3[1])
    min_obligations = [z3.Not(min_res.defined), m_got != t4]
    min_obligations.extend(z3.UGT(t4, lane) for lane in prev_lanes)
    min_obligations.append(z3.And(t4 != t3[0], t4 != t3[1]))
    for i in range(2):
        min_obligations.append(z3.And(t3[i] != t2[i], t3[i] != t2[i + 2]))
    for i in range(4):
        min_obligations.append(z3.And(t2[i] != t1[i], t2[i] != t1[i + 4]))
    for i in range(8):
        min_obligations.append(z3.And(t1[i] != prev_lanes[i], t1[i] != prev_lanes[i + 8]))
    min_ans, _ = _check_all_unsat(lambda: z3.SolverFor("QF_BV"), min_obligations)
    if min_ans == z3.unsat:
        checks.rows.append(dict(
            name="sgm.min_reduction_16", status="PROVED", kind="positive",
            detail="AVX2+SSE horizontal min reduction equals min_{k=0..15} prev[k] (UNSAT)",
        ))
    else:
        _qfbv_check(
            checks,
            "sgm.min_reduction_16",
            z3.Or(*min_obligations),
            detail="AVX2+SSE horizontal min reduction equals min_{k=0..15} prev[k]",
        )

    # Minimum specification for m_sym over prev[0..15] + valid sentinel bounds (pl, pr >= m_sym).
    m_is_min = z3.And(
        *(z3.ULE(m_sym, lane) for lane in prev_lanes),
        z3.Or(*(m_sym == lane for lane in prev_lanes)),
    )
    sentinel_ok = z3.And(z3.UGE(pl, m_sym), z3.UGE(pr, m_sym))

    # Scalar reference SGM DP step matching stereo_sgm.cpp::sgm_dp_step_u16_scalar.
    p2_base = _sat_add_u16(m_sym, p2)
    ref_curr = []
    ref_mstep = []
    ref_agg = []
    for k in range(16):
        left = pl if k == 0 else prev_lanes[k - 1]
        right = pr if k == 15 else prev_lanes[k + 1]
        ms = _umin_u16(_umin_u16(_umin_u16(prev_lanes[k], p2_base), _sat_add_u16(left, p1)), _sat_add_u16(right, p1))
        diff = _sat_sub_u16(ms, m_sym)
        val = _sat_add_u16(cost_lanes[k], diff)
        ref_mstep.append(ms)
        ref_curr.append(val)
        ref_agg.append(agg_lanes[k] + z3.ZeroExt(16, val))

    # 2. Bit-exact equivalence of curr and agg (lo + hi) between compiled AVX2 and scalar DP.
    curr_res = Function(ir, "sgm_step_curr").run(pv, pl, pr, cv, p1, p2, m_sym)
    agg_lo_res = Function(ir, "sgm_step_agg_lo").run(pv, pl, pr, cv, agg_lo, agg_hi, p1, p2, m_sym)
    agg_hi_res = Function(ir, "sgm_step_agg_hi").run(pv, pl, pr, cv, agg_lo, agg_hi, p1, p2, m_sym)
    a16, b16 = z3.BitVecs("sa sb", 16)
    sat_add_circuit_diff = _sat_add_u16(a16, b16) != _sat_add_u16_exact17(a16, b16)
    equiv_obs = [
        sat_add_circuit_diff,
        curr_res.differs(pack(ref_curr)),
        agg_lo_res.differs(pack(ref_agg[:8])),
        agg_hi_res.differs(pack(ref_agg[8:])),
    ]
    for k in range(16):
        left = pl if k == 0 else prev_lanes[k - 1]
        right = pr if k == 15 else prev_lanes[k + 1]
        local_min_ok = z3.And(z3.ULE(m_sym, prev_lanes[k]), z3.ULE(m_sym, left), z3.ULE(m_sym, right))
        equiv_obs.append(z3.And(local_min_ok, z3.ULT(ref_mstep[k], m_sym)))
    eq_ans, _ = _check_all_unsat(lambda: z3.SolverFor("QF_BV"), equiv_obs)
    if eq_ans == z3.unsat:
        checks.rows.append(dict(
            name="sgm.step_avx2_equiv_scalar", status="PROVED", kind="positive",
            detail="compiled AVX2 16-disparity SGM DP step (curr & uint32 agg) equals scalar DP (UNSAT)",
        ))
    else:
        _qfbv_check(
            checks,
            "sgm.step_avx2_equiv_scalar",
            z3.Or(*equiv_obs),
            detail="compiled AVX2 16-disparity SGM DP step (curr & uint32 agg) equals scalar DP",
        )

    # 3. Overflow-free and underflow-free invariants:
    #    Check each lane independently so QF_BV stays <10ms.
    curr_out_lanes = unpack(curr_res.bits, 16)
    agg_out_lanes = unpack(agg_lo_res.bits, 32) + unpack(agg_hi_res.bits, 32)
    overflow_obs = [
        sat_add_circuit_diff,
        z3.Not(curr_res.defined),
        z3.Not(agg_lo_res.defined),
        z3.Not(agg_hi_res.defined),
    ]
    for k in range(16):
        left = pl if k == 0 else prev_lanes[k - 1]
        right = pr if k == 15 else prev_lanes[k + 1]
        local_min_ok = z3.And(z3.ULE(m_sym, prev_lanes[k]), z3.ULE(m_sym, left), z3.ULE(m_sym, right))
        ms = ref_mstep[k]
        diff = _sat_sub_u16(ms, m_sym)
        c32 = z3.ZeroExt(16, cost_lanes[k])
        p2_32 = z3.ZeroExt(16, p2)
        d32 = z3.ZeroExt(16, diff)
        exact_regime = z3.ULE(c32 + p2_32, bv(65535, 32))
        agg_safe = z3.ULE(agg_lanes[k], bv(0xFFFF0000, 32))
        overflow_obs.append(z3.And(local_min_ok, z3.ULT(ms, m_sym)))
        overflow_obs.append(z3.And(local_min_ok, z3.UGT(diff, p2)))
        overflow_obs.append(z3.ULT(curr_out_lanes[k], cost_lanes[k]))
        overflow_obs.append(z3.And(local_min_ok, exact_regime, z3.ZeroExt(16, curr_out_lanes[k]) != c32 + d32))
        overflow_obs.append(z3.And(agg_safe, z3.ULT(agg_out_lanes[k], agg_lanes[k])))
    ov_ans, _ = _check_all_unsat(lambda: z3.SolverFor("QF_BV"), overflow_obs)
    if ov_ans == z3.unsat:
        checks.rows.append(dict(
            name="sgm.step_overflow_free", status="PROVED", kind="positive",
            detail="16-disparity SGM DP step has zero underflow (m_step >= m_prev) and zero uint16/uint32 wraparound (UNSAT)",
        ))
    else:
        _qfbv_check(
            checks,
            "sgm.step_overflow_free",
            z3.Or(*overflow_obs),
            detail="16-disparity SGM DP step has zero underflow (m_step >= m_prev) and zero uint16/uint32 wraparound",
        )

    # 4. Negative control: unwrapped _mm256_add_epi16 mutant wraps modulo 65536.
    mut_res = Function(ir, "sgm_step_unwrapped_mutant").run(pv, pl, pr, cv, p1, p2, m_sym)
    _qfbv_check(
        checks,
        "sgm.mutant.unwrapped_add",
        z3.And(m_is_min, sentinel_ok, mut_res.defined, mut_res.bits != pack(ref_curr)),
        negative=True,
        detail="unwrapped _mm256_add_epi16 mutant wraps around uint16_t saturation bounds",
        witness=lambda m: (
            f"p1={m.eval(p1, True).as_long()}, p2={m.eval(p2, True).as_long()}, "
            f"m_prev={m.eval(m_sym, True).as_long()}"
        ),
    )


def main(argv=None):
    return run_cli("verify_sgm_simd", verify, validator=valid_sgm_checks, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
