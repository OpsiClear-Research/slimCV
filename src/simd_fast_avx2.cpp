#include <cstddef>
#include <cstdint>

#ifdef SLIMCV_AVX2
#include <immintrin.h>

namespace slimcv::simd {
namespace {

inline __m256i load_ring_mask_pair(
    const std::uint8_t* center, std::ptrdiff_t offset,
    __m128i hi_s, __m128i lo_s, __m128i sign128) noexcept {
    const __m128i v_s = _mm_xor_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(center + offset)), sign128);
    const __m128i bright = _mm_cmpgt_epi8(v_s, hi_s);
    const __m128i dark = _mm_cmpgt_epi8(lo_s, v_s);
    return _mm256_set_m128i(dark, bright);
}

}  // namespace

// FORMAL_PIN_START:FAST_SIMD
std::uint16_t fast9_u8_bitmask_16_avx2(
    const std::uint8_t* center, std::ptrdiff_t stride, std::uint8_t threshold) noexcept {
    constexpr int kRingDy[16] = {
        0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
    constexpr int kRingDx[16] = {
        3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};

    const __m128i sign128 = _mm_set1_epi8(static_cast<char>(0x80));
    const __m128i cp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(center));
    const __m128i t128 = _mm_set1_epi8(static_cast<char>(threshold));
    const __m128i hi_s = _mm_xor_si128(_mm_adds_epu8(cp, t128), sign128);
    const __m128i lo_s = _mm_xor_si128(_mm_subs_epu8(cp, t128), sign128);

    auto test_tap = [&](int k) noexcept -> __m256i {
        const std::ptrdiff_t off =
            static_cast<std::ptrdiff_t>(kRingDy[k]) * stride + kRingDx[k];
        const __m128i v_s = _mm_xor_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(center + off)), sign128);
        const __m128i bright = _mm_cmpgt_epi8(v_s, hi_s);
        const __m128i dark = _mm_cmpgt_epi8(lo_s, v_s);
        return _mm256_set_m128i(dark, bright);
    };

    __m256i p[16];
    p[0] = test_tap(0);
    p[4] = test_tap(4);
    p[8] = test_tap(8);
    p[12] = test_tap(12);

    // Any 9-arc on Z/16Z contains at least one adjacent compass pair in {0,4,8,12}.
    const __m256i diag = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(p[0], p[4]), _mm256_and_si256(p[4], p[8])),
        _mm256_or_si256(_mm256_and_si256(p[8], p[12]), _mm256_and_si256(p[12], p[0])));
    if (_mm256_testz_si256(diag, diag)) {
        return 0;
    }

    for (int k = 0; k < 16; ++k) {
        if ((k & 3) != 0) {
            p[k] = test_tap(k);
        }
    }

    __m256i p2[16];
    __m256i p4[16];
    __m256i p8[16];
    for (int k = 0; k < 16; ++k) {
        p2[k] = _mm256_and_si256(p[k], p[(k + 1) & 15]);
    }
    for (int k = 0; k < 16; ++k) {
        p4[k] = _mm256_and_si256(p2[k], p2[(k + 2) & 15]);
    }
    for (int k = 0; k < 16; ++k) {
        p8[k] = _mm256_and_si256(p4[k], p4[(k + 4) & 15]);
    }

    __m256i any9 = _mm256_setzero_si256();
    for (int k = 0; k < 16; ++k) {
        any9 = _mm256_or_si256(any9, _mm256_and_si256(p8[k], p[(k + 8) & 15]));
    }

    const std::uint32_t mask = static_cast<std::uint32_t>(_mm256_movemask_epi8(any9));
    return static_cast<std::uint16_t>((mask & 0xFFFFu) | (mask >> 16));
}
// FORMAL_PIN_END:FAST_SIMD

std::uint16_t fast_u8_bitmask_16_avx2(
    const std::uint8_t* center, std::ptrdiff_t stride, std::uint8_t threshold, int n) noexcept {
    if (n == 9) {
        return fast9_u8_bitmask_16_avx2(center, stride, threshold);
    }

    constexpr int kRingDy[16] = {
        0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
    constexpr int kRingDx[16] = {
        3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};

    const __m128i sign128 = _mm_set1_epi8(static_cast<char>(0x80));
    const __m128i cp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(center));
    const __m128i t128 = _mm_set1_epi8(static_cast<char>(threshold));
    const __m128i hi_s = _mm_xor_si128(_mm_adds_epu8(cp, t128), sign128);
    const __m128i lo_s = _mm_xor_si128(_mm_subs_epu8(cp, t128), sign128);

    auto tap = [&](int k) noexcept {
        return load_ring_mask_pair(
            center, static_cast<std::ptrdiff_t>(kRingDy[k]) * stride + kRingDx[k],
            hi_s, lo_s, sign128);
    };

    __m256i p[16];
    if (n >= 12) {
        p[0] = tap(0);
        p[4] = tap(4);
        p[8] = tap(8);
        p[12] = tap(12);
        const __m256i p04 = _mm256_and_si256(p[0], p[4]);
        const __m256i p812 = _mm256_and_si256(p[8], p[12]);
        const __m256i triple = _mm256_or_si256(
            _mm256_or_si256(_mm256_and_si256(p04, p[8]), _mm256_and_si256(p04, p[12])),
            _mm256_or_si256(_mm256_and_si256(p812, p[0]), _mm256_and_si256(p812, p[4])));
        if (_mm256_testz_si256(triple, triple)) {
            return 0;
        }
        for (int k = 0; k < 16; ++k) {
            if ((k & 3) != 0) {
                p[k] = tap(k);
            }
        }
    } else {
        for (int k = 0; k < 16; ++k) {
            p[k] = tap(k);
        }
    }

    __m256i any_n = _mm256_setzero_si256();
    if (n == 12) {
        __m256i p2[16];
        __m256i p4[16];
        __m256i p8[16];
        for (int k = 0; k < 16; ++k) {
            p2[k] = _mm256_and_si256(p[k], p[(k + 1) & 15]);
        }
        for (int k = 0; k < 16; ++k) {
            p4[k] = _mm256_and_si256(p2[k], p2[(k + 2) & 15]);
        }
        for (int k = 0; k < 16; ++k) {
            p8[k] = _mm256_and_si256(p4[k], p4[(k + 4) & 15]);
        }
        for (int k = 0; k < 16; ++k) {
            any_n = _mm256_or_si256(any_n, _mm256_and_si256(p8[k], p4[(k + 8) & 15]));
        }
    } else {
        for (int s = 0; s < 16; ++s) {
            __m256i run = p[s];
            for (int j = 1; j < n; ++j) {
                run = _mm256_and_si256(run, p[(s + j) & 15]);
            }
            any_n = _mm256_or_si256(any_n, run);
        }
    }

    const std::uint32_t mask = static_cast<std::uint32_t>(_mm256_movemask_epi8(any_n));
    return static_cast<std::uint16_t>((mask & 0xFFFFu) | (mask >> 16));
}

}  // namespace slimcv::simd

#endif  // SLIMCV_AVX2
