"""Check the three resize conversions on arbitrary binary64 encodings."""

import os
import subprocess
import tempfile
from pathlib import Path
import struct

import z3

if __package__:
    from .llvm_ir import Function, SRC, bv, compile_ir, find_clang, fp, run_cli
else:
    from llvm_ir import Function, SRC, bv, compile_ir, find_clang, fp, run_cli


HARNESS = """
#include "resize_cast.hpp"
using namespace slimcv::detail;
extern "C" std::int32_t to_i32(double x) { return resize_truncate_i32(x); }
extern "C" std::int64_t to_i64(double x) { return resize_truncate_i64(x); }
extern "C" std::uint64_t to_u64(double x) { return resize_raw_cast<std::uint64_t>(x); }
extern "C" std::uint64_t missing_xor(double x) {
    return static_cast<std::uint64_t>(resize_truncate_i64(x >= 0x1p63 ? x - 0x1p63 : x));
}
"""


def verify(checks):
    """Verify the compiled resize casts, including definedness and both infinities."""
    ir = compile_ir(HARNESS)
    bits = z3.BitVec("double_bits", 64)
    d = fp(bits)

    def const(n):
        return z3.FPVal(n, z3.Float64())

    def show_input(model):
        raw = model.eval(bits, model_completion=True).as_long()
        value = struct.unpack(">d", raw.to_bytes(8, "big"))[0]
        return f"d={value.hex()} (bits=0x{raw:016x})"

    for width in (32, 64):
        limit = 1 << (width - 1)
        valid = z3.And(z3.fpGEQ(d, const(-limit)), z3.fpLT(d, const(limit)))
        trunc = z3.fpToSBV(z3.RTZ(), d, z3.BitVecSort(width))
        expected = z3.If(valid, trunc, bv(limit, width))
        result = Function(ir, f"to_i{width}").run(bits)
        checks.check(f"resize_truncate_i{width}", result.differs(expected),
                     detail=f"all binary64 encodings, defined RTZ or INT{width}_MIN",
                     witness=show_input)

    result = Function(ir, "to_u64").run(bits)
    u64 = z3.BitVecSort(64)
    unsigned = z3.fpToUBV(z3.RTZ(), d, u64)
    signed = z3.fpToSBV(z3.RTZ(), d, u64)
    zero, half, end = const(0), const(1 << 63), const(1 << 64)
    in_upper = z3.And(z3.fpGEQ(d, half), z3.fpLT(d, end))
    cases = [
        ("lower_half", z3.And(z3.fpGEQ(d, zero), z3.fpLT(d, half)), unsigned,
         "both zeros and [0, 2^63) truncate directly to uint64"),
        ("upper_half", in_upper, unsigned, "[2^63, 2^64) truncate directly to uint64"),
        ("negative", z3.And(z3.fpGEQ(d, const(-(1 << 63))), z3.fpLT(d, zero)), signed,
         "[-2^63, 0) preserves signed RTZ bits"),
        ("high_overflow", z3.fpGEQ(d, end), bv(0, 64), "[2^64, +infinity] returns zero"),
        ("nan_or_low_overflow", z3.Or(z3.fpIsNaN(d), z3.fpLT(d, const(-(1 << 63)))),
         bv(1 << 63, 64), "all NaNs and [-infinity, -2^63) return 0x8000000000000000"),
    ]
    for name, domain, expected, detail in cases:
        checks.check(f"resize_raw_cast_u64.{name}", z3.And(domain, result.differs(expected)),
                     detail=detail, witness=show_input)
    checks.check("resize_raw_cast_u64.domain_coverage", z3.Not(z3.Or(*(c[1] for c in cases))),
                 detail="the five cases cover all 2^64 encodings")

    mutant = Function(ir, "missing_xor").run(bits)

    def witness(model):
        got = model.eval(mutant.bits).as_long()
        correct = model.eval(unsigned).as_long()
        return f"{show_input(model)}, missing XOR=0x{got:016x}, expected=0x{correct:016x}"

    checks.check("resize_u64_missing_xor", z3.And(in_upper, mutant.defined, mutant.bits != unsigned),
                 negative=True, detail="compiled high-half conversion without the XOR", witness=witness)

    # Hardening #2: Differential native binary execution check vs Z3-evaluated LLVM IR
    test_bits = [
        0x0000000000000000,  # +0.0
        0x8000000000000000,  # -0.0
        0x7FF8000000000000,  # qNaN
        0x43E0000000000000,  # +2^63
        0xC3E0000000000000,  # -2^63
        0x43F0000000000000,  # +2^64
        0xC045600000000000,  # -42.75
        0x43E908648CEDFDD8,  # negative mutant witness in [2^63, 2^64)
    ]
    z3_expected = []
    for tb in test_bits:
        ev = z3.simplify(z3.substitute(result.bits, (bits, bv(tb, 64))))
        z3_expected.append(ev.as_long())
    driver = r"""
#include "resize_cast.hpp"
#include <cstdint>
#include <cstring>
#include <iostream>
int main() {
    const uint64_t cases[] = {
        0x0000000000000000ULL, 0x8000000000000000ULL, 0x7FF8000000000000ULL, 0x43E0000000000000ULL,
        0xC3E0000000000000ULL, 0x43F0000000000000ULL, 0xC045600000000000ULL, 0x43E908648CEDFDD8ULL
    };
    for (uint64_t b : cases) {
        double d;
        std::memcpy(&d, &b, 8);
        std::cout << slimcv::detail::resize_raw_cast<std::uint64_t>(d) << "\n";
    }
    return 0;
}
"""
    clang = find_clang()
    native_vals = []
    with tempfile.TemporaryDirectory(prefix="slimcv_diff_") as td:
        tp = Path(td)
        (tp / "diff.cpp").write_text(driver, encoding="utf-8")
        subprocess.run([clang, "-std=c++20", "-O2", "-I", str(SRC), str(tp / "diff.cpp"), "-o", str(tp / "diff.out")],
                       check=True, capture_output=True, text=True)
        out = subprocess.check_output([str(tp / "diff.out")], text=True)
        native_vals = [int(ln.strip()) for ln in out.splitlines() if ln.strip()]
    mismatch = z3.BoolVal(native_vals != z3_expected)
    checks.check("resize_raw_cast_u64.differential_native", mismatch,
                 detail=f"native binary agrees bit-exact with Z3 LLVM-IR across {len(test_bits)} edge vectors")


if __name__ == "__main__":
    raise SystemExit(run_cli("verify_resize_cast", verify))
