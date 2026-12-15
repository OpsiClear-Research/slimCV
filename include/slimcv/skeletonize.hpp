#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv {

enum class SkeletonizeInput { boolean, uint8 };

// Zhang thinning with a zero border and simultaneous deletions per phase.
// Both extents are within [1, 512]. Input is contiguous row-major storage.
// Boolean bytes must be 0 or 1. UInt8 treats every nonzero byte as foreground.
// Success replaces output with one row-major byte per pixel. False preserves it.
bool skeletonize_zhang(
    const std::uint8_t* image, std::size_t rows, std::size_t columns,
    SkeletonizeInput kind, std::vector<std::uint8_t>& output);

// Lee's 2D/3D thinning (use planes = 1 for 2D).
// Input and output are contiguous row-major (planes, rows, columns) byte buffers.
// Boolean bytes must be 0 or 1; UInt8 treats every nonzero byte as foreground.
// Output receives canonical 0/1 bytes. Empty dimensions are a no-op.
void skeletonize_lee_into(
    const std::uint8_t* image, std::size_t planes, std::size_t rows, std::size_t columns,
    SkeletonizeInput kind, std::uint8_t* output);

}  // namespace slimcv
