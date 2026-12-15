"""Verify Vulkan 1D dispatch ceil-div overflow freedom, pixel cover, and packed mask capacity."""

import z3

if __package__:
    from .cycle5_checks import valid_vulkan_dispatch_checks
    from .llvm_ir import Function, IRError, ROOT, bv, compile_ir, run_cli
else:
    from cycle5_checks import valid_vulkan_dispatch_checks
    from llvm_ir import Function, IRError, ROOT, bv, compile_ir, run_cli


def _slice_vulkan_pin() -> str:
    """Slice VULKAN_DISPATCH_BOUNDS pinned helpers from src/pipeline_vulkan.cpp."""
    source = (ROOT / "src" / "pipeline_vulkan.cpp").read_text(encoding="utf-8")
    start = "// FORMAL_PIN_START:VULKAN_DISPATCH_BOUNDS"
    end = "// FORMAL_PIN_END:VULKAN_DISPATCH_BOUNDS"
    if source.count(start) != 1 or source.count(end) != 1:
        raise IRError("missing or ambiguous VULKAN_DISPATCH_BOUNDS markers in src/pipeline_vulkan.cpp")
    i = source.index(start)
    j = source.index(end, i + len(start))
    return source[i : j + len(end)]


def _compile_vulkan_harness() -> str:
    pin_src = _slice_vulkan_pin()
    if "vulkan_dispatch_groups_1d" not in pin_src or "vulkan_packed_mask_bytes" not in pin_src:
        raise IRError("expected vulkan_dispatch_groups_1d and vulkan_packed_mask_bytes in VULKAN_DISPATCH_BOUNDS pin")
    if "(pixels + 255u) / 256u" not in pin_src:
        raise IRError("expected (pixels + 255u) / 256u in VULKAN_DISPATCH_BOUNDS pin")
    harness = f"""
#include <cstddef>
#include <cstdint>

{pin_src}

extern "C" std::uint64_t vk_groups_1d(std::uint64_t pixels) noexcept {{
    return static_cast<std::uint64_t>(vulkan_dispatch_groups_1d(static_cast<std::size_t>(pixels)));
}}

extern "C" std::uint64_t vk_packed_bytes(std::uint64_t pixels) noexcept {{
    return static_cast<std::uint64_t>(vulkan_packed_mask_bytes(static_cast<std::size_t>(pixels)));
}}

extern "C" std::uint64_t vk_groups_1d_floor_mutant(std::uint64_t pixels) noexcept {{
    const std::size_t groups_1d = pixels / 256u;
    return static_cast<std::uint64_t>(groups_1d);
}}
"""
    return compile_ir(harness, avx2=False)


def verify(checks):
    """Verify compiled 64-bit Vulkan 1D dispatch ceil-div, pixel cover, and packed bitmask capacity."""
    ir = _compile_vulkan_harness()
    pixels = z3.BitVec("pixels", 64)
    p = z3.BitVec("pixel", 64)

    groups_res = Function(ir, "vk_groups_1d").run(pixels)
    bytes_res = Function(ir, "vk_packed_bytes").run(pixels)
    mut_res = Function(ir, "vk_groups_1d_floor_mutant").run(pixels)

    # Valid pixel count domain: any image with width, height <= UINT32_MAX has
    # pixels <= (2^32 - 1)^2 < 2^64 - 256, and packed_bytes = groups * 32 fits in u64.
    max_pixels_u64 = (1 << 64) - 256
    domain = z3.ULE(pixels, bv(max_pixels_u64, 64))

    g = groups_res.bits
    exact_ceil = z3.If(pixels == 0, bv(0, 64), z3.UDiv(pixels - 1, bv(256, 64)) + 1)

    # 1. Overflow-free ceil-div: (pixels + 255) / 256 never wraps for pixels <= 2^64 - 256,
    #    matches exact ceil(pixels / 256), and g * 256 does not wrap u64.
    checks.check(
        "vulkan.ceil_div_256_overflow_free",
        z3.And(
            domain,
            z3.Or(
                z3.Not(groups_res.defined),
                z3.ULT(pixels + 255, pixels),
                g != exact_ceil,
                z3.ULT(g * 256, pixels),
                z3.UDiv(g * 256, bv(256, 64)) != g,
            ),
        ),
        detail="64-bit (pixels + 255) / 256 is overflow-free and equals ceil(pixels / 256) for pixels <= 2^64 - 256",
    )

    # 2. Every pixel p < pixels maps to valid workgroup wgid = p / 256 < groups_1d,
    #    local id lid = p % 256 < 256, and global id p < groups_1d * 256.
    wgid = z3.UDiv(p, bv(256, 64))
    lid = z3.URem(p, bv(256, 64))
    checks.check(
        "vulkan.dispatch_covers_all_pixels",
        z3.And(
            domain,
            z3.ULT(p, pixels),
            z3.Or(
                z3.Not(groups_res.defined),
                z3.UGE(p, g * 256),
                z3.UGE(wgid, g),
                z3.UGE(lid, bv(256, 64)),
                wgid * 256 + lid != p,
            ),
        ),
        detail="every p < pixels is covered by valid workgroup p / 256 < groups_1d and p < groups_1d * 256",
    )

    # 3. Packed bitmask capacity: packed_bytes = groups_1d * 8 * 4 satisfies
    #    bits = packed_bytes * 8 == groups_1d * 256 >= pixels, and word index (p >> 5) < groups_1d * 8.
    #    For pixels <= 2^61 - 1, packed_bytes * 8 does not wrap u64.
    packed_domain = z3.ULE(pixels, bv((1 << 61) - 1, 64))
    pb = bytes_res.bits
    words_count = g * 8
    word_idx = z3.LShR(p, 5)
    checks.check(
        "vulkan.packed_mask_capacity_sufficient",
        z3.And(
            packed_domain,
            z3.Or(
                z3.Not(bytes_res.defined),
                pb != g * 32,
                pb * 8 != g * 256,
                z3.ULT(pb * 8, pixels),
                z3.And(z3.ULT(p, pixels), z3.UGE(word_idx, words_count)),
            ),
        ),
        detail="packed_mask_bytes = groups_1d * 8 * 4 provides >= 256*groups >= pixels bits and safe (p >> 5) indexing",
    )

    # 4. Negative control: floor-div mutant (pixels / 256) drops tail pixels.
    mut_g = mut_res.bits
    checks.check(
        "vulkan.mutant.floor_div_tail_truncation",
        z3.And(
            domain,
            z3.ULT(p, pixels),
            mut_res.defined,
            z3.UGE(p, mut_g * 256),
        ),
        negative=True,
        detail="floor-div mutant pixels / 256 drops tail pixels p >= (pixels / 256) * 256",
        witness=lambda m: (
            f"pixels={m.eval(pixels).as_long()}, p={m.eval(p).as_long()}, "
            f"mut_groups={m.eval(mut_g).as_long()}"
        ),
    )


def main(argv=None):
    return run_cli("verify_vulkan_dispatch", verify, validator=valid_vulkan_dispatch_checks, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
