"""Verify fft_angle_nearest on bounded full calls and symbolic rounding states."""

from fractions import Fraction
import re
import struct

import z3

if __package__:
    from .llvm_ir import Function, IRError, SRC, bv, compile_ir, run_cli
else:
    from llvm_ir import Function, IRError, SRC, bv, compile_ir, run_cli


M = 0xC90FDAA22168C235
QUARTER_PI = 0x3FE921FB54442D18


def harness():
    header = (SRC / "fft_angle.hpp").read_text(encoding="utf-8")
    # Take the two straight-line regions directly from the production header.
    # A changed boundary must be reviewed before reusing these local lemmas.
    m = re.search(r"^\s*(constexpr std::uint64_t m = [^;]+;)", header, re.M)
    halves = re.search(r"(const auto high = [^;]+;\s*const auto low = [^;]+;)", header)
    numerator = re.search(r"const auto numerator = ([^;]+);", header)
    tail = re.search(r"(    if \(remainder >.*?return result;)\s*\n}", header, re.S)
    if not all((m, halves, numerator, tail)) or tail[1].count("1022-shift") != 1:
        raise IRError("fft_angle.hpp normalization/rounding boundaries changed")
    signature = "(std::uint64_t n, unsigned shift, std::uint64_t quotient, std::uint64_t remainder)"
    return f"""
#include <cstdint>
#include <cstring>
// Select the portable division used by Linux even when Clang targets Win64.
// Standard headers have already seen the platform's normal configuration.
#pragma push_macro("_M_X64")
#undef _M_X64
#include "fft_angle.hpp"
#pragma pop_macro("_M_X64")

extern "C" double full_angle(std::uint64_t n) {{
    [[clang::always_inline]] return slimcv::detail::fft_angle_nearest(n);
}}
extern "C" std::uint64_t scaled_numerator_high(unsigned shift) {{
    {m[1]}
    {halves[1]}
    return static_cast<std::uint64_t>(({numerator[1]}) >> 64);
}}
extern "C" std::uint64_t scaled_numerator_low(unsigned shift) {{
    {m[1]}
    {halves[1]}
    return static_cast<std::uint64_t>({numerator[1]});
}}
extern "C" double rounded_angle{signature} {{
{tail[1]}
}}
extern "C" double wrong_exponent{signature} {{
{tail[1].replace("1022-shift", "1023-shift")}
}}
"""


def reference(n):
    """First round the normalized rational to 64 bits, then to binary64."""
    shift = n.bit_length() - 1
    if M << shift < n << 63:
        shift += 1
    extended = round(Fraction(M << shift, n))
    number = float(Fraction(extended, 1 << (64 + shift)))
    return int.from_bytes(struct.pack(">d", number), "big")


def verify(checks):
    """Check the portable quarter-pi/n reconstruction, whose domain is n > 0."""
    ir = compile_ir(harness())
    full = Function(ir, "full_angle")

    def call(n):
        # At most 63 initial shifts and two quotient trials in this domain.
        return full.run(n, max_blocks=512)

    checks.check("fft_angle_nearest.zero_domain", call(0).defined,
                 detail="n=0 reaches undefined division in the portable header")
    for n, expected in ((1, QUARTER_PI), (2, QUARTER_PI - (1 << 52))):
        checks.check(f"fft_angle_nearest.n{n}", call(n).differs(expected),
                     detail=f"n={n}, expected binary64 bits 0x{expected:016x}")
    powers = [call(1 << k).differs(QUARTER_PI - (k << 52)) for k in range(64)]
    checks.check("fft_angle_nearest.powers_of_two", z3.Or(*powers),
                 detail="complete compiled calls for every denominator 2^k, k=0..63")
    boundaries = (3, 5, 7, (1 << 32) - 1, (1 << 63) - 1, (1 << 63) + 1,
                  M - 1, M, M + 1, (1 << 64) - 1)
    checks.check("fft_angle_nearest.nonpowers",
                 z3.Or(*(call(n).differs(reference(n)) for n in boundaries)),
                 detail="ten complete non-power calls against exact rational two-stage rounding")

    n, q, r = z3.BitVecs("denominator quotient remainder", 64)
    shift = z3.BitVec("shift", 32)
    scaled_hi = Function(ir, "scaled_numerator_high").run(shift)
    scaled_lo = Function(ir, "scaled_numerator_low").run(shift)
    exact = bv(M, 128) << z3.ZeroExt(96, shift)
    checks.check("fft_angle_nearest.scaled_numerator",
                 z3.And(z3.ULE(shift, 64),
                        z3.Or(scaled_hi.differs(z3.Extract(127, 64, exact)),
                              scaled_lo.differs(z3.Extract(63, 0, exact)))),
                 detail="compiled high/low halves equal M*2^shift for every shift 0..64")

    # n >> shift == 1 characterizes floor(log2(n)) for every positive n.
    # For nonzero n, these inequalities are exactly the bounds on floor(N/n).
    initial = z3.And(z3.ULE(shift, 63), z3.LShR(n, z3.ZeroExt(32, shift)) == 1)
    low = z3.ZeroExt(64, n) << 63
    high = z3.ZeroExt(64, n) << 64
    normalized = z3.If(z3.ULT(exact, low), exact << 1, exact)
    checks.check("fft_angle_nearest.normalization",
                 z3.And(initial, z3.Or(z3.ULT(normalized, low), z3.UGE(normalized, high))),
                 detail="for every positive n, the first or second trial has a 64-bit normalized quotient")

    rounded = Function(ir, "rounded_angle").run(n, shift, q, r)
    domain = z3.And(z3.ULE(shift, 64), z3.UGE(q, 1 << 63), z3.ULT(r, n))
    # Widen before doubling the remainder or incrementing UINT64_MAX.
    twice = z3.ZeroExt(1, r) << 1
    divisor = z3.ZeroExt(1, n)
    up = z3.Or(z3.UGT(twice, divisor), z3.And(twice == divisor, (q & 1) == 1))
    extended = z3.ZeroExt(1, q) + z3.If(up, bv(1, 65), bv(0, 65))
    # Bias of half an ulp minus one plus retained parity implements RNE.
    retained = z3.LShR(extended + 1023 + (z3.LShR(extended, 11) & 1), 11)
    # Addition of the explicit leading bit handles carry into the exponent.
    expected = ((1021 - z3.ZeroExt(32, shift)) << 52) + z3.Extract(63, 0, retained)
    checks.check("fft_angle_nearest.nearest_even", z3.And(domain, rounded.differs(expected)),
                 detail="all normalized quotients, legal remainders and shifts 0..64; both ties and carries")
    exponent = z3.Extract(62, 52, rounded.bits)
    normal = z3.And(z3.Extract(63, 63, rounded.bits) == 0, exponent != 0, exponent != 2047)
    checks.check("fft_angle_nearest.positive_normal",
                 z3.And(domain, z3.Not(z3.And(rounded.defined, normal))),
                 detail="the compiled rounding stage always returns positive finite normal binary64")

    mutant = Function(ir, "wrong_exponent").run(1, 0, M, 0)
    checks.check("fft_angle_nearest.exponent_mutant",
                 z3.And(mutant.defined, mutant.bits != QUARTER_PI), negative=True,
                 detail="compiled 1023-shift at the reachable n=1 rounding state",
                 witness=lambda model: f"n=1, mutant=0x{model.eval(mutant.bits).as_long():016x}, "
                                       f"expected=0x{QUARTER_PI:016x}")


if __name__ == "__main__":
    raise SystemExit(run_cli("verify_fft_angle", verify))
