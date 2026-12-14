"""Bounded LLVM refinements of byte predicates and CUDA mask production.

Lift the NVRTC source's pure steps and address calculations as C++, not PTX.
The CUDA ballot contract (lane k contributes bit k), synchronization and the
launch itself are assumptions here; verify_masks.py exercises them on device.
"""

import re

import z3

if __package__:
    from .checks import valid_mask_checks
    from .llvm_ir import ROOT, Function, IRError, bv, compile_ir, fp, pack, run_cli, truth_bit, unpack
else:
    from checks import valid_mask_checks
    from llvm_ir import ROOT, Function, IRError, bv, compile_ir, fp, pack, run_cli, truth_bit, unpack


def _one(source, pattern):
    matches = re.findall(pattern, source, re.S)
    if len(matches) != 1:
        raise IRError(f"expected one mask source region matching {pattern}")
    return matches[0]


def _mutate(source, old, new):
    if source.count(old) != 1:
        raise IRError(f"mask mutation site changed: {old}")
    return source.replace(old, new)


def _native(dense, avx):
    # Specialize the nonconstant branch of bytes() to a single register. Keep
    # the constructor, orientation dispatch and vector lambda from production.
    mask = _one(dense, r"struct ByteMask \{.*?\n};")
    wrong = _mutate(mask, "254 - t", "255 - t").replace("ByteMask", "WrongMask")
    kernel = _one(avx, r"template<bool Less>\nvoid mask_bytes\(.*?\n}")
    limit = _one(kernel, r"const auto limit = [^;]+;")
    vector = _one(kernel, r"byte_stream\(src, dst, n, mask, (\[=\]\(__m256i x\) \{.*?\n    })\);")
    swapped = _mutate(vector, "_mm256_subs_epu8(limit, x)", "_mm256_subs_epu8(x, limit)")
    dispatch = _one(avx, r"if \(mask\.less\) return mask_bytes<\w+>\(src, dst, n, mask\);\s+"
                         r"return mask_bytes<\w+>\(src, dst, n, mask\);")
    dispatch = dispatch.replace("(src, dst, n, mask)", "(src, mask)")
    return f"""
#define SLIMCV_AVX2 1
#include "slimcv/pipeline_vector.hpp"
#include <immintrin.h>
#include <cstdint>
#if defined(_WIN32) && defined(__x86_64__)
#define REG_ABI __attribute__((sysv_abi))
#else
#define REG_ABI
#endif
using slimcv::pipeline::backend::vector_detail::Chain;
using slimcv::pipeline::Transform;
using slimcv::pipeline::Op;
using Byte = std::uint8_t;
{mask}
{wrong}

template<class Mask>
Mask predicate(Byte t, bool invert, bool negate) {{
    const Transform prefix{{Op::invert}};
    return Mask(Chain{{std::span<const Transform>(&prefix, std::size_t(invert)),
                      double(t), true, negate, !negate}});
}}
extern "C" bool scalar(Byte x, Byte t, bool invert, bool negate) {{
    return predicate<ByteMask>(t, invert, negate)(x);
}}
extern "C" bool wrong_fold(Byte x, Byte t) {{
    return predicate<WrongMask>(t, true, false)(x);
}}
template<bool Less>
__m256i mask_bytes(__m256i src, ByteMask mask) {{
    {limit}
    return ({vector})(src);
}}
extern "C" REG_ABI __m256i packed(__m256i src, Byte t, bool invert, bool negate) {{
    const auto mask = predicate<ByteMask>(t, invert, negate);
    {dispatch}
}}
extern "C" REG_ABI __m256i wrong_vector(__m256i src) {{
    constexpr bool Less = true;
    const auto mask = predicate<ByteMask>(127, true, false);
    {limit}
    return ({swapped})(src);
}}
"""


def _steps(gpu):
    abi = _one(gpu, r"#define SLIMCV_KERNEL_ABI .*?\nSLIMCV_KERNEL_ABI\n")
    load = _one(gpu, r"__device__ double load\(.*?\n}")
    steps = _one(gpu, r"__device__ double steps\(.*?\n}")
    inclusive = _mutate(steps, "x > s.parameter", "x >= s.parameter").replace("double steps(", "double inclusive(")
    return f"""
{abi}
#define __device__ __attribute__((always_inline))
{load}
{steps}
{inclusive}
extern "C" double greater(double x, double threshold) {{
    Pixel type = Pixel::f64;
    Params p{{}};
    p.steps[0] = {{threshold, Code::greater, Pixel::boolean}};
    return steps(x, type, p, 0, 1);
}}
extern "C" bool wrong_greater(double x, double threshold) {{
    Pixel type = Pixel::f64;
    Params p{{}};
    p.steps[0] = {{threshold, Code::greater, Pixel::boolean}};
    return inclusive(x, type, p, 0, 1) != 0;
}}
extern "C" double clipped(double x) {{
    Pixel type = Pixel::f64;
    Params p{{}};
    p.steps[0] = {{0, Code::clamp, Pixel::f64}};
    return steps(x, type, p, 0, 1);
}}
extern "C" double inverse(Byte x) {{
    Pixel type = Pixel::boolean;
    Params p{{}};
    p.steps[0] = {{0, Code::invert, Pixel::boolean}};
    return steps(load(&x, type, 0), type, p, 0, 1);
}}
"""


def _host(host):
    # Specialize Plan::lower to a final host/branch mask. Keep both assignments
    # in the boolean arm: the byte count alone cannot distinguish a tie.
    size = _one(host, r"size_t size\(Pixel type\) \{.*?\n}")
    stride = _one(host, r"size_t packed_row_bytes\(size_t width\) \{.*?\n}")
    last = _one(host, r"struct Pass \{.*?\n};")
    output = _one(host, r"\n        (output_bytes = [^;]+;)")
    _one(host, r"floating = kind != Kind::prefix && \(type == Pixel::f32 \|\| type == Pixel::f64\);")
    lower = _one(host, r"if \(kind == Kind::host \|\| kind == Kind::branch\) \{\s*"
                       r"(staging_bytes = [^;]+;\s*if \(type == Pixel::boolean\) \{.*?\n            })"
                       r" else if \(floating && !unified\)")
    publish = _one(host, r"void publish\(const void\* staging, void\* output, int& workers\).*?\n    }")
    raw = _one(publish, r"if \(([^\n]*passes\.back\(\)\.params\.pack[^\n]*)\) \{")
    _one(publish, r"if \(floating && [^\n]+\) \{.*?} else \{\s*"
                  r"std::memcpy\(output, staging, output_bytes\);\s*}\s*return;\s*}")
    rows = _one(publish, r"const size_t width = [^;]+;\s*const auto stride = [^;]+;")
    # The lift models a single row and a single lookup. Require the bulk
    # and tail copies to consume that lookup and advance by that row stride.
    _one(publish, r"for \(size_t start = 0; start < output_bytes; start \+= width, host \+= stride\) \{\s*"
                  r"size_t i = 0;\s*for \(; i\+8 <= width; i \+= 8\) "
                  r"std::memcpy\(dst\+start\+i, lanes\[host\[i/8\]\]\.data\(\), 8\);\s*"
                  r"if \(i < width\) std::memcpy\(dst\+start\+i, lanes\[host\[i/8\]\]\.data\(\), width-i\);\s*}")
    lane = _one(publish, r"for \(unsigned bits = 0; bits < 256; \+\+bits\)\s*"
                         r"for \(unsigned i = 0; i < 8; \+\+i\) table\[bits\]\[i\] = ([^;]+);")
    reverse = _mutate(lane, "bits >> i", "bits >> (7-i)")
    # Layout already carries pixels. Lift lower and publish at their actual
    # interface so the row proofs need neither a product nor a pack decision.
    setup = f"""
    const Pixel type = Pixel::boolean;
    Layout layout{{n, 2, {{h, w}}}};
    std::array<Pass, 1> passes{{}};
    auto* last = &passes.back();
    last->shared_bytes = shared;
    size_t output_bytes;
    {output}
"""
    return f"""
#include <array>
using std::size_t;
{size}
{stride}
{last}
struct MaskPlan {{ size_t bytes; int pack; }};
static __attribute__((always_inline)) MaskPlan plan(int n, int w, int h, unsigned shared) {{
    {setup}
    size_t staging_bytes = 0;
    {lower}
    return {{staging_bytes, last->params.pack}};
}}
struct MaskRows {{ size_t width, stride; }};
static __attribute__((always_inline)) MaskRows publication(int n, int w, int h, unsigned shared, int pack) {{
    {setup}
    last->params.pack = pack;
    if ({raw}) return {{0, 0}};
    {rows}
    return {{width, stride}};
}}
extern "C" size_t capacity(int n, int w, int h, unsigned s) {{ return plan(n,w,h,s).bytes; }}
extern "C" int pack_mode(int n, int w, int h, unsigned s) {{ return plan(n,w,h,s).pack; }}
extern "C" size_t row_width(int n, int w, int h, unsigned s, int p) {{ return publication(n,w,h,s,p).width; }}
extern "C" size_t row_stride(int n, int w, int h, unsigned s, int p) {{ return publication(n,w,h,s,p).stride; }}
extern "C" size_t pitch(int width) {{ return packed_row_bytes(width); }}
extern "C" Byte expand(unsigned bits, unsigned i) {{ return {lane}; }}
extern "C" Byte reversed_lane(unsigned bits, unsigned i) {{ return {reverse}; }}
"""


def _geometry(gpu, host):
    transform = _one(gpu, r'extern "C" __global__ void transform\(.*?\n}')
    stencil = _one(gpu, r'extern "C" __global__ void stencil\(.*?\n}')
    store = _one(gpu, r"__device__ void store\(.*?\n}")
    skip, offset, byte = _one(store, r"if \(([^\n]+)\) return;\s*if \(type == Pixel::f32\) [^;]+;\s*"
                                     r"else if \(type == Pixel::f64\) [^;]+;\s*"
                                     r"else static_cast<unsigned char\*>\(dst\)\[([^\]]+)\] = ([^;]+);\s*}$")
    raw = r"store\(dst, i, layout\.pixels, type, x, nan_result\);\s*}$"
    stream = _one(transform, r"if \(p\.pack\) \{([^{}]*)return;\s*}\s*" + raw)
    tiled = _one(stencil, r"if \(p\.pack\) \{([^{}]*)} else " + raw)
    ballot = r"const unsigned bits = __ballot_sync\(0xffffffffu, ([^\n]+)\);"
    warps = _one(stream, r"(constexpr int warps = [^;]+;)\s*__shared__ unsigned words\[warps\];")
    leader, slot = _one(stream, r"if \(([^\n]+)\) words\[([^\]]+)\] = bits;")
    writer, word, read = _one(stream, r"if \(([^\n]+)\) static_cast<unsigned\*>\(dst\)\[([^\]]+)\] = words\[([^\]]+)\];")
    # Substitute a canonical predicate for the live steps result, not for
    # the ballot operand: the padding, vote and raw byte cast are observable.
    _one(gpu, r"return steps\(x, type, p, 0, p\.count\);")
    live, padding = _one(transform, r"const double x = ([^?\n]+) \? "
                                    r"evaluate\(src, layout, p, i, weights, unsafe, strip, type\) : ([^;]+);")
    coords = f"""
    Layout layout{{n}};
    struct {{ unsigned x; }} blockIdx{{block}}, threadIdx{{lane}}, blockDim{{block_width}};
    {_one(transform, r"const int i = [^;]+;")}
"""
    # Model each phase separately so that an extra publisher, even one which
    # never staged a ballot, is a violation. ~0u and ~1u are outside the grid.
    linear = f"""
extern "C" unsigned staged(unsigned lane) {{
    struct {{ unsigned x; }} threadIdx{{lane}};
    {warps}
    return ({leader}) ? ({slot}) : ~0u;
}}
"""
    collision = _mutate(linear, "threadIdx.x/32", "threadIdx.x/64").replace("unsigned staged(", "unsigned collision(")
    columns = _one(stencil, r"const int columns = [^;]+;")
    shape = _one(stencil, r"const int left = .*?const int height = [^;]+;")
    valid = _one(stencil, r"const int tx = .*?const bool valid = [^;]+;")
    index = _one(stencil, r"const int i = [^;]+;")
    initial = _one(stencil, r"\n    (double x = [^;]+;)")
    # Each of the three stencil computations leaves padding at its initial
    # value. Only the live, post-suffix result is abstracted by predicate.
    _one(stencil, r"if \(valid\) x = weighted_fast\(")
    _one(stencil, r"if \(valid\) \{\s*const bool fold = [^;]+;\s*const double\* center = [^;]+;\s*x = weighted\(")
    _one(stencil, r"else if \(valid\) \{\s*const double\* center = [^;]+;\s*x = type == Pixel::f32 \? gradient_2d")
    suffix = _one(stencil, r"if \(([^\n]+)\) x = steps\(x, type, p, p\.prefix, p\.count\);")
    store, address = _one(tiled, r"if \(([^\n]+)\) static_cast<unsigned\*>\(dst\)\[([^\]]+)\] = bits;")
    # Supply tile coordinates directly: the proof starts at (bx,by), not
    # at the division of the linear grid ID by the number of tile columns.
    tile = f"""
    const int bx = x / tile_width, by = y / tile_height;
    struct {{ unsigned x; }} threadIdx{{y%tile_height*tile_width + x%tile_width}};
    {shape}
    {valid}
"""
    truncated = _mutate(columns, "(w+tile_width-1)/tile_width", "w/tile_width")
    return _host(host) + f"""
{linear}
{collision}
extern "C" unsigned raw_index(int i, int n) {{
    if ({skip}) return ~0u;
    return {offset};
}}
extern "C" Byte raw_byte(bool predicate) {{
    const double x = predicate;
    return {byte};
}}
extern "C" unsigned linear_raw(int n, unsigned block, unsigned lane) {{
    {coords}
    return i;
}}
extern "C" bool linear_vote(int n, unsigned block, unsigned lane, bool predicate) {{
    {coords}
    const double x = ({live}) ? predicate : ({padding});
    return {_one(stream, ballot)};
}}
extern "C" unsigned published(unsigned block, unsigned lane) {{
    struct {{ unsigned x; }} blockIdx{{block}}, threadIdx{{lane}};
    {warps}
    if (!({writer})) return ~0u;
    if (({read}) != lane) return ~1u;
    return {word};
}}
extern "C" unsigned stencil_raw(int n, int w, int h, unsigned x, unsigned y) {{
    Layout layout{{n}};
    {tile}
    {index}
    return i;
}}
extern "C" bool stencil_vote(bool valid, bool predicate) {{
    {initial}
    if ({suffix}) x = predicate;
    return {_one(tiled, ballot)};
}}
extern "C" bool active(int w, int h, unsigned x, unsigned y) {{
    {tile}
    return valid;
}}
extern "C" int tile_columns(int w) {{
    {columns}
    return columns;
}}
extern "C" unsigned ballot(int w, int h, unsigned x, unsigned y, int columns) {{
    {tile}
    if ({store}) return {address};
    return ~0u;
}}
extern "C" unsigned wrong_pitch(int w, int h, unsigned x, unsigned y) {{
    {truncated}
    {tile}
    if ({store}) return {address};
    return ~0u;
}}
"""


def harness():
    def source(name):
        return (ROOT / name).read_text(encoding="utf-8")

    gpu = source("gpu/pipeline_cuda.hpp")
    return (_native(source("src/pipeline_dense.hpp"), source("src/pipeline_avx2.cpp")) +
            _steps(gpu) + _geometry(gpu, source("src/pipeline_gpu.cpp")))


def _negative(checks, name, execution, expected, detail):
    # A poison result or unreachable path is not a counterexample.
    checks.check(f"mask.mutant.{name}", z3.And(execution.defined, execution.bits != expected),
                 negative=True, detail=detail)


def _predicates(checks, ir):
    x, t = z3.BitVecs("byte threshold", 8)
    invert, negate = z3.BitVecs("invert negate", 1)
    pixels = z3.BitVec("pixels", 256)

    def expected(value):
        numeric = z3.If(invert == 1, ~value, value)
        return truth_bit(z3.Xor(z3.UGT(numeric, t), negate == 1))

    domain = z3.ULT(t, 255)
    scalar = Function(ir, "scalar").run(x, t, invert, negate)
    checks.check("mask.native.fold", z3.And(domain, scalar.differs(expected(x))),
                 detail="ByteMask: every byte, integral threshold 0..254, both prefix and suffix polarities")
    packed = Function(ir, "packed").run(pixels, t, invert, negate)
    reference = pack([z3.ZeroExt(7, expected(v)) for v in unpack(pixels, 8)])
    checks.check("mask.native.avx2", z3.And(domain, packed.differs(reference)),
                 detail="all 32 arbitrary AVX2 bytes yield canonical 0/1 for the same four predicate orientations")
    _negative(checks, "fold", Function(ir, "wrong_fold").run(128, 127), 0,
              "255-t instead of 254-t admits equality at inverted byte 128, threshold 127")
    _negative(checks, "avx2", Function(ir, "wrong_vector").run(0), int.from_bytes(b"\x01" * 32, "little"),
              "swapped saturating subtraction on zero lanes below the inverted threshold")

    value, threshold = z3.BitVecs("value limit", 64)
    compare = Function(ir, "greater").run(value, threshold)
    zero, one = bv(0, 64), bv(0x3ff0000000000000, 64)
    checks.check("mask.cuda.greater", compare.differs(z3.If(z3.fpGT(fp(value), fp(threshold)), one, zero)),
                 detail="CUDA greater step: canonical 0/1 for ordered strict comparison of all binary64 encodings, including NaNs")
    clamp = z3.If(z3.fpLT(fp(value), fp(zero)), zero, z3.If(z3.fpGT(fp(value), fp(one)), one, value))
    checks.check("mask.cuda.clamp", Function(ir, "clipped").run(value).differs(clamp),
                 detail="binary64 CUDA clamp selection preserves signed zero and the unordered input before comparison")
    inverse = Function(ir, "inverse").run(x)
    predicate = z3.BitVec("predicate", 1)
    byte = Function(ir, "raw_byte").run(predicate)
    # Factor the common store guard from the two callers' index proofs. This
    # also checks i == n when n is an exact multiple of the block size.
    i, n = z3.BitVecs("raw_index raw_count", 32)
    raw = Function(ir, "raw_index").run(i, n)
    bad_store = z3.And(i >= 0, n > 0, raw.differs(z3.If(i < n, i, bv(-1, 32))))
    checks.check("mask.cuda.boolean", z3.Or(inverse.differs(z3.If(x == 0, one, zero)),
                 byte.differs(z3.ZeroExt(7, predicate)), bad_store),
                 detail="all 256 CUDA boolean loads and inversions; guarded stores of canonical predicate bytes")
    _negative(checks, "greater", Function(ir, "wrong_greater").run(0, 1 << 63), 0,
              "inclusive CUDA predicate incorrectly accepts +0 > -0")


def _plan_errors(ir, n, w, h, padded, *, tiled):
    shared = z3.BitVec("stencil_shared_bytes", 32) if tiled else 0
    domain = shared != 0 if tiled else True
    args = n, w, h, shared
    capacity = Function(ir, "capacity").run(*args)
    mode = Function(ir, "pack_mode").run(*args)
    size = capacity.bits.size()
    output = z3.ZeroExt(size - 32, n)
    padded = z3.ZeroExt(size - padded.size(), padded)
    use = z3.ULT(padded, output)
    plan = z3.Or(capacity.differs(z3.If(use, padded, output)),
                 mode.differs(z3.ZeroExt(31, truth_bit(use))))

    # Check publication for both modes independently; the plan obligation
    # proves that these are the only two values lower can supply.
    flag = z3.BitVec("publish_pack", 1)
    pack_arg = z3.ZeroExt(31, flag)
    width = z3.If((w & 31) != 0, z3.ZeroExt(size - 32, w), output) if tiled else output
    width = z3.If(flag == 1, width, bv(0, size))
    stride = z3.LShR(width + 31, 5) * 4
    rows = z3.Or(Function(ir, "row_width").run(*args, pack_arg).differs(width),
                 Function(ir, "row_stride").run(*args, pack_arg).differs(stride))
    return z3.And(domain, plan), z3.And(domain, rows)


def _packing(checks, ir):
    n, i = z3.BitVecs("pixels_count thread", 32)
    predicate = z3.BitVec("predicate", 1)
    blocks = z3.LShR(n + 255, 8)
    # Quantify the layout's pixel count independently of the stencil extents.
    # This includes every n = w*h (1..4096**2), without comparing two products.
    pixel_domain = z3.And(z3.UGT(n, 0), z3.ULE(n, (2**31-1)//3))
    linear_plan, linear_rows = _plan_errors(ir, n, n, 1, blocks * 32, tiled=False)
    block, lane = z3.LShR(i, 8), i & 255
    staged = Function(ir, "staged").run(lane)
    published = Function(ir, "published").run(block, lane)
    slot = z3.If((lane & 31) == 0, z3.LShR(lane, 5), bv(-1, 32))
    word = z3.If(z3.ULT(lane, 8), block * 8 + lane, bv(-1, 32))
    raw = Function(ir, "linear_raw").run(n, block, lane)
    vote = Function(ir, "linear_vote").run(n, block, lane, predicate)
    live = z3.ULT(i, n)
    wrong_thread = z3.Or(staged.differs(slot), published.differs(word),
                         raw.differs(i),
                         vote.differs(z3.If(live, predicate, bv(0, 1))))
    checks.check("mask.cuda.linear", z3.And(pixel_domain,
                 z3.Or(linear_plan, z3.And(z3.ULT(i, blocks * 256), wrong_thread))),
                 detail="up to INT_MAX/3 pixels: raw stores or smaller padded staging; zero tail votes and one publisher per ballot")
    _negative(checks, "linear", Function(ir, "collision").run(32), 1,
              "dividing the leader index by 64 aliases the first two ballots")

    # Add one in 13 bits before extending, preserving 4096 and exposing
    # the known zero high bits to LLVM's signed overflow checks.
    w, h = (z3.ZeroExt(19, z3.ZeroExt(1, v) + 1) for v in z3.BitVecs("width height", 12))
    x, y = (z3.ZeroExt(20, v) for v in z3.BitVecs("col row", 12))
    live = z3.And(z3.ULT(x, w), z3.ULT(y, h))
    active = Function(ir, "active").run(w, h, x, y)
    raw = Function(ir, "stencil_raw").run(n, w, h, x, y)
    valid = z3.BitVec("stencil_valid", 1)
    vote = Function(ir, "stencil_vote").run(valid, predicate)

    # Prove the compiled device count and host byte pitch *before* using
    # them in addresses and sizes. Every count fits the arbitrary 8-bit
    # operand of the address lemma (ceil(4096/32) = 128).
    columns = z3.LShR(w + 31, 5)
    count = Function(ir, "tile_columns").run(w)
    words = z3.ZeroExt(24, z3.BitVec("row_words", 8))
    ballot = Function(ir, "ballot").run(w, h, x, y, words)
    index = z3.If(z3.And(live, (x & 31) == 0), y * words + z3.LShR(x, 5), bv(-1, 32))
    pitch = Function(ir, "pitch").run(w)
    extra = pitch.bits.size() - 32
    padded = z3.ZeroExt(extra, h) * pitch.bits
    tile_plan, tile_rows = _plan_errors(ir, n, w, h, padded, tiled=True)
    checks.check("mask.cuda.stencil", z3.Or(active.differs(truth_bit(live)),
                 vote.differs(z3.If(valid == 1, predicate, bv(0, 1))),
                 count.differs(columns), z3.UGT(columns, 128), ballot.differs(index),
                 pitch.differs(z3.ZeroExt(extra, columns * 4)),
                 z3.And(pixel_domain, z3.Or(tile_plan, raw.differs(z3.If(live, y*w+x, n))))),
                 detail="all 1..4096 by 1..4096 shapes: raw stores or smaller row-padded staging, valid votes and leader word indices")
    _negative(checks, "stencil", Function(ir, "wrong_pitch").run(33, 2, 32, 1), 3,
              "truncated row pitch misplaces the last ballot of a 2x33 stencil")

    byte = z3.BitVec("ballot_byte", 8)
    expand = Function(ir, "expand")
    bad = [expand.run(z3.ZeroExt(24, byte), lane).differs(z3.ZeroExt(7, z3.Extract(lane, lane, byte)))
           for lane in range(8)]
    checks.check("mask.host.unpack", z3.Or(z3.And(pixel_domain, z3.Or(linear_rows, tile_rows)), *bad),
                 detail="raw copy or correctly pitched packed rows; all lookup entries expand low bit first to canonical bytes")
    _negative(checks, "unpack", Function(ir, "reversed_lane").run(1, 0), 1,
              "reversed publication loses lane zero of ballot byte 0x01")


def verify(checks):
    """Prove native and CUDA mask refinements and catch compiled mutations."""
    ir = compile_ir(harness(), avx2=True)
    _predicates(checks, ir)
    _packing(checks, ir)


def main(argv=None):
    return run_cli("verify_mask_equiv", verify, validator=valid_mask_checks, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
