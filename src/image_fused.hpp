#pragma once
#include "slimcv/image.hpp"

namespace slimcv::detail {

// Read the full h*w tile (including real halo rows), writing rows [first,last)
// contiguously at dst. The caller supplies valid bounds and disjoint storage.
template<class T>
void gradient_greater_into(const T* src, std::uint8_t* dst, std::size_t h, std::size_t w,
                           std::size_t first, std::size_t last, EdgeFilter filter, double threshold);

struct GradientMask {
    std::uint8_t* dst;
    EdgeFilter filter;
    double threshold;
};

// Disjoint frame-stride outputs at the start of row first. Only write the
// requested rectangle; neighborhoods still use the full input's borders.
template<class T>
void gradient_masks_into(const T* src, std::size_t h, std::size_t w, std::size_t first, std::size_t last,
                         std::size_t left, std::size_t right, GradientMask a, GradientMask b);

// A supplied kernel is the SDK's normalized, unscaled sequence of 2*r+1 taps.
// Only skip the double-input folding guard with a whole-image safety proof.
// For a nonzero radius a planned team bypasses the pixel cutoff, not the
// worker limit. Report the actual number of row owners in the same integer.
template<class T>
void gaussian_rows_into(const T* src, T* dst, std::size_t h, std::size_t w,
                        std::size_t first, std::size_t last, double sigma, Border border,
                        double truncate, bool fold_proven, const double* kernel = nullptr, int* team = nullptr);
void gaussian_rows_into(const std::uint8_t* src, double* dst, std::size_t h, std::size_t w,
                        std::size_t first, std::size_t last, double sigma, Border border,
                        double truncate, bool fold_proven, const double* kernel = nullptr, int* team = nullptr);

} // namespace slimcv::detail
