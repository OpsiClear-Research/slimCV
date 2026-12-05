#pragma once
#include "slimcv/convert.hpp"
#include <cstddef>
#include <vector>
namespace slimcv::detail {
std::vector<std::ptrdiff_t> shannon_sorted_counts(
    const void* data,std::size_t size,PixelType type,int workers);
// Positive unique counts in sorted-symbol order; empty is allowed.
// The sum of counts is the number of addressable input elements.
double shannon_entropy_counts(const std::ptrdiff_t* counts,std::size_t size,int workers);
}
