"""Compare compiled AVX2 register operations with independent scalar lanes."""

import z3

if __package__:
    from .llvm_ir import Function, bv, compile_ir, pack, run_cli, unpack
else:
    from llvm_ir import Function, bv, compile_ir, pack, run_cli, unpack


EXTREMA = (("minimum", "uint8", 8), ("minimum", "int16", 16),
           ("minimum", "uint32", 32), ("minimum", "int64", 64),
           ("minimum", "uint64", 64), ("maximum", "uint8", 8),
           ("maximum", "int64", 64), ("maximum", "uint64", 64))
CHANNELS = ("add_sat", "sub_sat", "absdiff", "darker", "lighter", "bit_xor")


def harness():
    # The fixed count lets Clang inline the actual load/kernel/store loop
    # and promote its three buffers to registers. No AVX2 code is executed.
    wrappers = ["""
#define SLIMCV_AVX2 1
#include "simd_integer_avx2.hpp"
#include "pixel_ops_detail.hpp"
#include "simd_pixel_ops_avx2.cpp"
#include "pixel_ops.cpp"
#if defined(_WIN32) && defined(__x86_64__)
#define REG_ABI __attribute__((sysv_abi))
#else
#define REG_ABI
#endif
extern "C" REG_ABI __m256i missing_bias(__m256i a, __m256i b) {
    return _mm256_blendv_epi8(a, b, _mm256_cmpgt_epi64(a, b));
}
"""]
    for op, ty, _ in EXTREMA:
        wrappers.append(f"""
extern "C" REG_ABI __m256i {op}_{ty}(__m256i a, __m256i b) {{
    return slimcv::simd::integer::{op}<std::{ty}_t>(a, b);
}}""")
    for op in CHANNELS:
        wrappers.append(f"""
extern "C" REG_ABI __m256i avx2_{op}(__m256i a, __m256i b) {{
    __m256i out;
    [[clang::always_inline]] slimcv::detail::apply_u8<slimcv::ChannelOp::{op}>(
        reinterpret_cast<const std::uint8_t*>(&a), reinterpret_cast<const std::uint8_t*>(&b),
        reinterpret_cast<std::uint8_t*>(&out), 32);
    return out;
}}
extern "C" std::uint8_t scalar_{op}(std::uint8_t a, std::uint8_t b) {{
    return slimcv::channel_value<slimcv::ChannelOp::{op}>(a, b, 1.0, 0.0);
}}""")
    return "\n".join(wrappers)


def channel(op, a, b):
    if op == "add_sat":
        total = z3.ZeroExt(1, a) + z3.ZeroExt(1, b)
        return z3.If(z3.UGT(total, 255), bv(255, 8), z3.Extract(7, 0, total))
    if op == "sub_sat":
        return z3.If(z3.UGE(a, b), a - b, bv(0, 8))
    if op == "absdiff":
        return z3.If(z3.UGE(a, b), a - b, b - a)
    if op == "darker":
        return z3.If(z3.ULE(a, b), a, b)
    if op == "lighter":
        return z3.If(z3.UGE(a, b), a, b)
    if op == "bit_xor":
        return a ^ b
    raise ValueError(op)


def verify(checks):
    """Verify AVX2 min/max and six single-chunk uint8 channel operations."""
    ir = compile_ir(harness(), avx2=True)
    a, b = z3.BitVecs("vector_a vector_b", 256)
    for op, ty, width in EXTREMA:
        result = Function(ir, f"{op}_{ty}").run(a, b)
        reference = []
        for x, y in zip(unpack(a, width), unpack(b, width)):
            less = x < y if ty.startswith("int") else z3.ULT(x, y)
            reference.append(z3.If(less, x, y) if op == "minimum" else z3.If(less, y, x))
        checks.check(f"{op}<{ty}_t>", result.differs(pack(reference)),
                     detail=f"all {256 // width} {ty}_t lanes of two arbitrary 256-bit inputs")

    x, y = z3.BitVecs("scalar_a scalar_b", 8)
    for op in CHANNELS:
        # Two equivalences to the same lane function also establish equivalence
        # to 32 calls to the compiled scalar kernel, without replicating FP circuits.
        scalar = Function(ir, f"scalar_{op}").run(x, y)
        checks.check(f"channel_value_u8.{op}", scalar.differs(channel(op, x, y)),
                     detail="compiled scalar channel, all byte pairs, scale=1 and offset=0")
        result = Function(ir, f"avx2_{op}").run(a, b)
        reference = pack([channel(op, lhs, rhs) for lhs, rhs in zip(unpack(a, 8), unpack(b, 8))])
        checks.check(f"apply_u8.{op}", result.differs(reference),
                     detail="compiled 32-byte AVX2 iteration equals 32 scalar lanes")

    bad = Function(ir, "missing_bias").run(a, b)
    expected_lanes = [z3.If(z3.ULE(x, y), x, y) for x, y in zip(unpack(a, 64), unpack(b, 64))]
    expected = pack(expected_lanes)

    def witness(model):
        for i, (lhs, rhs, got, want) in enumerate(zip(unpack(a, 64), unpack(b, 64),
                                                     unpack(bad.bits, 64), expected_lanes)):
            lhs, rhs, got, want = (model.eval(v, model_completion=True).as_long()
                                   for v in (lhs, rhs, got, want))
            if got != want:
                return (f"uint64_t lane {i}: a=0x{lhs:016x}, b=0x{rhs:016x}, "
                        f"mutant=0x{got:016x}, expected=0x{want:016x}")
        raise AssertionError("model has no differing uint64_t lane")

    checks.check("minimum<uint64_t>.missing_bias", z3.And(bad.defined, bad.bits != expected),
                 detail="compiled signed comparison without the INT64_MIN XOR bias",
                 negative=True, witness=witness)


if __name__ == "__main__":
    raise SystemExit(run_cli("verify_simd_equiv", verify))
