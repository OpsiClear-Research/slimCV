"""Verify CDF 5/3 integer lifting DWT/IDWT exact roundtrip and overflow safety."""

import z3

if __package__:
    from .c_checks import valid_lifting_checks
    from .llvm_ir import Function, IRError, ROOT, compile_ir, run_cli
else:
    from c_checks import valid_lifting_checks
    from llvm_ir import Function, IRError, ROOT, compile_ir, run_cli


def _slice_lifting_pin() -> str:
    source = (ROOT / "src" / "wavelets.cpp").read_text(encoding="utf-8")
    start = "// FORMAL_PIN_START:LIFTING_53"
    end = "// FORMAL_PIN_END:LIFTING_53"
    if source.count(start) != 1 or source.count(end) != 1:
        raise IRError("missing or ambiguous LIFTING_53 markers in src/wavelets.cpp")
    i = source.index(start)
    j = source.index(end, i + len(start))
    return source[i : j + len(end)]


def _harness() -> str:
    pin = _slice_lifting_pin()
    inv_marker = "void cdf53_inverse_int16("
    if pin.count(inv_marker) != 1:
        raise IRError("expected cdf53_inverse_int16 in LIFTING_53 pin")
    inv_start = pin.index(inv_marker)
    fwd_src = pin[:inv_start]
    inv_src = pin[inv_start:]
    bias_expr = "(d_left + d_right + 2) >> 2"
    if inv_src.count(bias_expr) != 1:
        raise IRError("expected rounding bias (d_left + d_right + 2) >> 2 in cdf53_inverse_int16")
    mut_inv_src = inv_src.replace("cdf53_inverse_int16", "cdf53_inverse_int16_wrong_bias_mut").replace(
        bias_expr, "(d_left + d_right + 1) >> 2"
    )

    x_params = ", ".join(f"std::int16_t x{i}" for i in range(8))
    x_args = ", ".join(f"x{i}" for i in range(8))
    lh_params = ", ".join([*(f"std::int32_t l{i}" for i in range(4)), *(f"std::int32_t h{i}" for i in range(4))])
    lh_args = ", ".join([*(f"l{i}" for i in range(4)), *(f"h{i}" for i in range(4))])
    scalar_wrappers = []
    for k in range(4):
        scalar_wrappers.append(
            f'extern "C" std::int32_t fwd_lo_{k}({x_params}) noexcept {{ return fwd_lo_t<{k}>({x_args}); }}\n'
            f'extern "C" std::int32_t fwd_hi_{k}({x_params}) noexcept {{ return fwd_hi_t<{k}>({x_args}); }}'
        )
    for k in range(8):
        scalar_wrappers.append(
            f'extern "C" std::int16_t inv_out_{k}({lh_params}) noexcept {{ return inv_out_t<{k}>({lh_args}); }}'
        )

    return f"""
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#if defined(_WIN32) && defined(__x86_64__)
#define REG_ABI __attribute__((sysv_abi))
#else
#define REG_ABI
#endif

{fwd_src}

{inv_src}

{mut_inv_src}

template<int K>
static inline std::int32_t fwd_lo_t({x_params}) noexcept {{
    std::int16_t in[8]{{{x_args}}};
    std::int32_t lo[4]{{}}, hi[4]{{}};
    cdf53_forward_int16(in, lo, hi, 8);
    return lo[K];
}}

template<int K>
static inline std::int32_t fwd_hi_t({x_params}) noexcept {{
    std::int16_t in[8]{{{x_args}}};
    std::int32_t lo[4]{{}}, hi[4]{{}};
    cdf53_forward_int16(in, lo, hi, 8);
    return hi[K];
}}

template<int K>
static inline std::int16_t inv_out_t({lh_params}) noexcept {{
    std::int32_t lo[4]{{l0, l1, l2, l3}};
    std::int32_t hi[4]{{h0, h1, h2, h3}};
    std::int16_t out[8]{{}};
    cdf53_inverse_int16(lo, hi, out, 8);
    return out[K];
}}

{chr(10).join(scalar_wrappers)}

extern "C" std::uint64_t roundtrip_n4(std::uint64_t x) noexcept {{
    std::int16_t in[4];
    for (int i = 0; i < 4; ++i) {{
        in[i] = static_cast<std::int16_t>((x >> (16 * i)) & 0xFFFFu);
    }}
    std::int32_t lo[2]{{}}, hi[2]{{}};
    std::int16_t out[4]{{}};
    cdf53_forward_int16(in, lo, hi, 4);
    cdf53_inverse_int16(lo, hi, out, 4);
    std::uint64_t r = 0;
    for (int i = 0; i < 4; ++i) {{
        r |= static_cast<std::uint64_t>(static_cast<std::uint16_t>(out[i])) << (16 * i);
    }}
    return r;
}}

extern "C" REG_ABI __m128i roundtrip_n6(__m128i x) noexcept {{
    alignas(16) std::int16_t in[8];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(in), x);
    std::int32_t lo[3]{{}}, hi[3]{{}};
    std::int16_t out[8]{{}};
    cdf53_forward_int16(in, lo, hi, 6);
    cdf53_inverse_int16(lo, hi, out, 6);
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(out));
}}

extern "C" REG_ABI __m128i roundtrip_n8(__m128i x) noexcept {{
    alignas(16) std::int16_t in[8];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(in), x);
    std::int32_t lo[4]{{}}, hi[4]{{}};
    std::int16_t out[8]{{}};
    cdf53_forward_int16(in, lo, hi, 8);
    cdf53_inverse_int16(lo, hi, out, 8);
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(out));
}}

extern "C" std::uint64_t roundtrip_n4_wrong_bias_mutant(std::uint64_t x) noexcept {{
    std::int16_t in[4];
    for (int i = 0; i < 4; ++i) {{
        in[i] = static_cast<std::int16_t>((x >> (16 * i)) & 0xFFFFu);
    }}
    std::int32_t lo[2]{{}}, hi[2]{{}};
    std::int16_t out[4]{{}};
    cdf53_forward_int16(in, lo, hi, 4);
    cdf53_inverse_int16_wrong_bias_mut(lo, hi, out, 4);
    std::uint64_t r = 0;
    for (int i = 0; i < 4; ++i) {{
        r |= static_cast<std::uint64_t>(static_cast<std::uint16_t>(out[i])) << (16 * i);
    }}
    return r;
}}
"""


class _Int32Lifter:
    """Lift BitVec LLVM-IR DAGs with signed nsw/ashr/trunc guards to exact Z3 Ints."""

    def __init__(self, env: dict[z3.BitVecRef, z3.ArithRef]):
        self.env = env
        self.guards: list[z3.BoolRef] = []
        self.cache: dict[tuple[str, int], z3.ExprRef] = {}

    @staticmethod
    def _is_signbit(bit_expr: z3.BitVecRef, inner: z3.BitVecRef) -> bool:
        if bit_expr.decl().kind() != z3.Z3_OP_EXTRACT:
            return False
        hi, lo = bit_expr.params()
        w = inner.size()
        return hi == w - 1 and lo == w - 1 and bit_expr.arg(0).eq(inner)

    @staticmethod
    def _unsigned(signed_val: z3.ArithRef, width: int) -> z3.ArithRef:
        return z3.If(signed_val >= 0, signed_val, signed_val + (1 << width))

    def lift_bv(self, expr: z3.BitVecRef) -> z3.ArithRef:
        key = ("bv", expr.get_id())
        if key in self.cache:
            return self.cache[key]  # type: ignore[return-value]
        w = expr.size()
        if w == 1:
            val: z3.ArithRef = z3.If(self.lift_i1(expr), z3.IntVal(1), z3.IntVal(0))
            self.cache[key] = val
            return val
        if z3.is_bv_value(expr):
            u = expr.as_long()
            s = u - (1 << w) if u >= (1 << (w - 1)) else u
            val = z3.IntVal(s)
            self.cache[key] = val
            return val
        decl = expr.decl()
        kind = decl.kind()
        args = expr.children()
        if kind == z3.Z3_OP_UNINTERPRETED and not args:
            val = self.env[expr]
            self.cache[key] = val
            return val
        if kind in (z3.Z3_OP_BADD, z3.Z3_OP_BSUB, z3.Z3_OP_BMUL):
            val = self.lift_bv(args[0])
            for extra in args[1:]:
                rhs = self.lift_bv(extra)
                if kind == z3.Z3_OP_BADD:
                    val = val + rhs
                elif kind == z3.Z3_OP_BSUB:
                    val = val - rhs
                else:
                    val = val * rhs
            if w == 32:
                lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
                self.guards.append(z3.And(lo <= val, val <= hi))
            elif w == 16:
                # 16-bit arithmetic nodes come from Z3 pushing trunc-to-i16 inward;
                # preserve exact two's-complement 16-bit semantics.
                val = ((val + 32768) % 65536) - 32768
        elif kind == z3.Z3_OP_BSHL:
            if not z3.is_bv_value(args[1]):
                raise IRError(f"non-constant shift in {expr}")
            sh = args[1].as_long()
            val = self.lift_bv(args[0]) * (1 << sh)
            if w == 32:
                lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
                self.guards.append(z3.And(lo <= val, val <= hi))
            elif w == 16:
                # 16-bit arithmetic nodes come from Z3 pushing trunc-to-i16 inward;
                # preserve exact two's-complement 16-bit semantics.
                val = ((val + 32768) % 65536) - 32768
        elif kind == z3.Z3_OP_BASHR:
            if not z3.is_bv_value(args[1]):
                raise IRError(f"non-constant ashr in {expr}")
            sh = args[1].as_long()
            val = self.lift_bv(args[0]) / (1 << sh)
        elif kind == z3.Z3_OP_SIGN_EXT:
            val = self.lift_bv(args[0])
        elif kind == z3.Z3_OP_ZERO_EXT:
            val = self._unsigned(self.lift_bv(args[0]), args[0].size())
        elif kind == z3.Z3_OP_EXTRACT:
            hi, lo = expr.params()
            inner = args[0]
            if hi == inner.size() - 1 and lo == 0:
                val = self.lift_bv(inner)
            elif hi == 15 and lo == 0 and inner.size() == 32:
                val = self.lift_bv(inner)
                self.guards.append(z3.And(-32768 <= val, val <= 32767))
            elif lo > 0 and hi < inner.size():
                inner_val = self.lift_bv(inner)
                self.guards.append(z3.And(-(1 << hi) <= inner_val, inner_val <= (1 << hi) - 1))
                val = inner_val / (1 << lo)
            elif lo == 0 and w == 16 and inner.size() == 17:
                inner_val = self.lift_bv(inner)
                val = ((inner_val + 32768) % 65536) - 32768
            else:
                raise IRError(f"unsupported Extract({hi}, {lo}) in {expr}")
        elif kind == z3.Z3_OP_CONCAT:
            tail = args[-1]
            if all(self._is_signbit(a, tail) for a in args[:-1]):
                val = self.lift_bv(tail)
            elif all(z3.is_bv_value(a) and a.as_long() == 0 for a in args[:-1]):
                val = self._unsigned(self.lift_bv(tail), tail.size())
            elif len(args) == 2 and z3.is_bv_value(args[1]) and args[1].as_long() == 0:
                val = self.lift_bv(args[0]) * (1 << args[1].size())
            else:
                raise IRError(f"unsupported Concat in {expr}")
        else:
            raise IRError(f"unsupported BitVec op {decl} ({kind}) in {expr}")
        self.cache[key] = val
        return val

    def lift_i1(self, expr: z3.BitVecRef) -> z3.BoolRef:
        key = ("i1", expr.get_id())
        if key in self.cache:
            return self.cache[key]  # type: ignore[return-value]
        if z3.is_bv_value(expr):
            val = z3.BoolVal(expr.as_long() == 1)
            self.cache[key] = val
            return val
        raise IRError(f"unsupported i1 op {expr}")

    def lift_bool(self, expr: z3.BoolRef) -> z3.BoolRef:
        key = ("bool", expr.get_id())
        if key in self.cache:
            return self.cache[key]  # type: ignore[return-value]
        if z3.is_true(expr):
            return z3.BoolVal(True)
        if z3.is_false(expr):
            return z3.BoolVal(False)
        decl = expr.decl()
        kind = decl.kind()
        args = expr.children()
        if kind == z3.Z3_OP_AND:
            val = z3.And(*(self.lift_bool(a) for a in args))
        elif kind == z3.Z3_OP_OR:
            val = z3.Or(*(self.lift_bool(a) for a in args))
        elif kind == z3.Z3_OP_NOT:
            val = z3.Not(self.lift_bool(args[0]))
        elif kind == z3.Z3_OP_EQ:
            if z3.is_bv(args[0]):
                val = self.lift_bv(args[0]) == self.lift_bv(args[1])
            else:
                val = self.lift_bool(args[0]) == self.lift_bool(args[1])
        elif kind in (z3.Z3_OP_SLEQ, z3.Z3_OP_SLT, z3.Z3_OP_SGEQ, z3.Z3_OP_SGT):
            a, b = self.lift_bv(args[0]), self.lift_bv(args[1])
            val = {
                z3.Z3_OP_SLEQ: a <= b,
                z3.Z3_OP_SLT: a < b,
                z3.Z3_OP_SGEQ: a >= b,
                z3.Z3_OP_SGT: a > b,
            }[kind]
        else:
            raise IRError(f"unsupported Bool op {decl} ({kind}) in {expr}")
        self.cache[key] = val
        return val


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
    """Verify compiled CDF 5/3 lifting forward+inverse roundtrip and overflow safety."""
    ir = compile_ir(_harness(), avx2=True)

    # 1. Zero signed int32_t overflow (and exact int16_t output bounds) across forward & inverse (n=8)
    #    using exact Z3 Int lifting of the compiled LLVM-IR.
    xs = [z3.BitVec(f"x_{k}", 16) for k in range(8)]
    x_ints = [z3.Int(f"xi_{k}") for k in range(8)]
    env = dict(zip(xs, x_ints))
    in_bounds = z3.And(*(z3.And(-32768 <= xi, xi <= 32767) for xi in x_ints))

    fwd_los = [Function(ir, f"fwd_lo_{k}").run(*xs) for k in range(4)]
    fwd_his = [Function(ir, f"fwd_hi_{k}").run(*xs) for k in range(4)]
    inv_outs = [
        Function(ir, f"inv_out_{k}").run(*(r.bits for r in fwd_los), *(r.bits for r in fwd_his))
        for k in range(8)
    ]

    lifter = _Int32Lifter(env)
    for r in (*fwd_los, *fwd_his):
        lifter.lift_bv(r.bits)
    out_ints = [lifter.lift_bv(r.bits) for r in inv_outs]
    no_ovf = z3.And(*lifter.guards)
    roundtrip_int_ok = z3.And(*(out_ints[k] == x_ints[k] for k in range(8)))
    checks.check(
        "lifting53.no_signed_overflow",
        z3.And(
            in_bounds,
            z3.Or(z3.Not(no_ovf), z3.Not(roundtrip_int_ok)),
        ),
        detail="zero int32_t overflow and exact integer roundtrip across all 2^128 int16_t[8] inputs",
    )

    # 2. Bit-exact QF_BV roundtrip on compiled roundtrip_n4, roundtrip_n6, roundtrip_n8.
    x64 = z3.BitVec("x4", 64)
    rt4 = Function(ir, "roundtrip_n4").run(x64)
    _qfbv_check(
        checks,
        "lifting53.roundtrip_n4",
        rt4.bits != x64,
        detail="compiled idwt53(dwt53(x)) == x for all symbolic int16_t[4] vectors",
    )

    x128 = z3.BitVec("x8", 128)
    rt6 = Function(ir, "roundtrip_n6").run(x128)
    _qfbv_check(
        checks,
        "lifting53.roundtrip_n6",
        z3.Extract(95, 0, rt6.bits) != z3.Extract(95, 0, x128),
        detail="compiled idwt53(dwt53(x)) == x for all symbolic int16_t[6] vectors",
    )

    rt8 = Function(ir, "roundtrip_n8").run(x128)
    _qfbv_check(
        checks,
        "lifting53.roundtrip_n8",
        rt8.bits != x128,
        detail="compiled idwt53(dwt53(x)) == x for all symbolic int16_t[8] vectors",
    )

    # 3. Negative control: wrong_rounding_bias mutant (+1 instead of +2 in inverse update).
    mut4 = Function(ir, "roundtrip_n4_wrong_bias_mutant").run(x64)

    def _witness(model):
        got = model.eval(mut4.bits, True).as_long()
        src = model.eval(x64, True).as_long()
        to_i16 = lambda w: [((w >> (16 * k)) & 0xFFFF) - (0x10000 if ((w >> (16 * k)) & 0x8000) else 0) for k in range(4)]
        return f"in={to_i16(src)}, mutant_out={to_i16(got)}"

    _qfbv_check(
        checks,
        "lifting53.mutant.wrong_rounding_bias",
        mut4.bits != x64,
        negative=True,
        detail="wrong_rounding_bias mutant (+1 instead of +2) breaks lossless CDF 5/3 roundtrip",
        witness=_witness,
    )


def main(argv=None):
    return run_cli("verify_lifting_53", verify, validator=valid_lifting_checks, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
