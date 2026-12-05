#pragma once
#include "slimcv/unique_rows.hpp"

namespace slimcv::simd {
int unique_rows_compare(const unsigned char* first,const unsigned char* second,
                        std::size_t count);
}
