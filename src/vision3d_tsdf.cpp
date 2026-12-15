#include "slimcv/vision3d_tsdf.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_heavy_kernels.hpp"

#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace slimcv::vision3d {
namespace {

constexpr std::int8_t kCasesClassic[256][16] = {
    {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1},
    {3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1},
    {3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1},
    {3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1},
    {9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
    {2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1},
    {8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
    {4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1},
    {3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1},
    {1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1},
    {4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1},
    {4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
    {5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1},
    {2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1},
    {9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
    {0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
    {2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1},
    {10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1},
    {5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1},
    {5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1},
    {9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1},
    {1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1},
    {10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1},
    {8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1},
    {2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1},
    {7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1},
    {2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1},
    {11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1},
    {5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1},
    {11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1},
    {11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1},
    {9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1},
    {2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1},
    {6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1},
    {3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1},
    {6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
    {10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1},
    {6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1},
    {8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1},
    {7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1},
    {3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1},
    {0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1},
    {9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1},
    {8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1},
    {5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1},
    {0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1},
    {6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1},
    {10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1},
    {10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1},
    {8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1},
    {1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1},
    {0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1},
    {10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1},
    {3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1},
    {6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1},
    {9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1},
    {8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1},
    {3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1},
    {6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1},
    {0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1},
    {10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1},
    {10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1},
    {2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1},
    {7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1},
    {7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1},
    {2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1},
    {1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1},
    {11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1},
    {8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1},
    {0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1},
    {7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1},
    {10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
    {2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
    {6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1},
    {7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1},
    {2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1},
    {10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1},
    {10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1},
    {0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1},
    {7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1},
    {6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1},
    {8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1},
    {9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1},
    {6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1},
    {4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1},
    {10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1},
    {8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1},
    {0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1},
    {1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1},
    {8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1},
    {10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1},
    {4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1},
    {10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 4, 9, 5, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
    {11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1},
    {9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
    {6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1},
    {7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1},
    {3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1},
    {7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1},
    {3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1},
    {6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1},
    {9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1},
    {1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1},
    {4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1},
    {7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1},
    {6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1},
    {3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1},
    {0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1},
    {6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1},
    {0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1},
    {11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1},
    {6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1},
    {5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1},
    {9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1},
    {1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1},
    {1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1},
    {10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1},
    {0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1},
    {5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1},
    {10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1},
    {11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1},
    {9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1},
    {7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1},
    {2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1},
    {8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1},
    {9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1},
    {9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1},
    {1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1},
    {9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1},
    {5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1},
    {0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1},
    {10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1},
    {2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1},
    {0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1},
    {0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1},
    {9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1},
    {5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1},
    {3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1},
    {5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1},
    {8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1},
    {0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1},
    {9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1},
    {1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1},
    {3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1},
    {4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1},
    {9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1},
    {11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1},
    {11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1},
    {2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1},
    {9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1},
    {3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1},
    {1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1},
    {4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1},
    {3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1},
    {0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1},
    {1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
};

constexpr int kMcCorners[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
};

// Orient each edge along +axis so all incident cubes interpolate it identically.
struct McEdge {
    int lo, hi;
    std::uint8_t axis;
};

constexpr McEdge kMcEdges[12] = {
    {0, 1, 0}, {1, 2, 1}, {3, 2, 0}, {0, 3, 1},
    {4, 5, 0}, {5, 6, 1}, {7, 6, 0}, {4, 7, 1},
    {0, 4, 2}, {1, 5, 2}, {2, 6, 2}, {3, 7, 2},
};

struct BlockCoord {
    std::int32_t x = 0;
    std::int32_t y = 0;
    std::int32_t z = 0;

    bool operator==(const BlockCoord& o) const noexcept {
        return x == o.x && y == o.y && z == o.z;
    }
    bool operator<(const BlockCoord& o) const noexcept {
        if (z != o.z) return z < o.z;
        if (y != o.y) return y < o.y;
        return x < o.x;
    }
};

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct BlockCoordHash {
    std::size_t operator()(const BlockCoord& c) const noexcept {
        std::uint64_t h = splitmix64(static_cast<std::uint64_t>(static_cast<std::int64_t>(c.x)));
        h = splitmix64(h ^ static_cast<std::uint64_t>(static_cast<std::int64_t>(c.y)));
        h = splitmix64(h ^ static_cast<std::uint64_t>(static_cast<std::int64_t>(c.z)));
        return static_cast<std::size_t>(h);
    }
};

struct EdgeKey {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;
    std::uint8_t axis = 0;

    bool operator==(const EdgeKey& o) const noexcept {
        return x == o.x && y == o.y && z == o.z && axis == o.axis;
    }
};

struct EdgeKeyHash {
    std::size_t operator()(const EdgeKey& k) const noexcept {
        std::uint64_t h = splitmix64(static_cast<std::uint64_t>(k.x));
        h = splitmix64(h ^ static_cast<std::uint64_t>(k.y));
        h = splitmix64(h ^ static_cast<std::uint64_t>(k.z));
        h = splitmix64(h ^ static_cast<std::uint64_t>(k.axis));
        return static_cast<std::size_t>(h);
    }
};

using Voxel = gpu_heavy::TsdfVoxel;

// Four neighboring samples in a YZ plane, shared by consecutive cubes along X.
struct McColumn {
    const Voxel *y0z0, *y1z0, *y0z1, *y1z1;

    bool complete() const noexcept { return y0z0 && y1z0 && y0z1 && y1z1; }

    unsigned mask() const noexcept {
        if (y0z0->depth_weight <= 0.0f || y1z0->depth_weight <= 0.0f ||
            y0z1->depth_weight <= 0.0f || y1z1->depth_weight <= 0.0f) {
            return 0x100u;  // Unobserved, invalidates either adjacent cube.
        }
        // Duplicate each sign into the left and right corner bits of its X edge.
        return (y0z0->tsdf > 0.0f ? 0x03u : 0u) | (y1z0->tsdf > 0.0f ? 0x0cu : 0u) |
               (y0z1->tsdf > 0.0f ? 0x30u : 0u) | (y1z1->tsdf > 0.0f ? 0xc0u : 0u);
    }
};

struct VoxelBlock {
    std::vector<Voxel> voxels;
    explicit VoxelBlock(int bs)
        : voxels(static_cast<std::size_t>(bs) * static_cast<std::size_t>(bs) * static_cast<std::size_t>(bs)) {}
};

inline std::int32_t floor_div_i64(std::int64_t a, std::int64_t b) noexcept {
    std::int64_t q = a / b;
    std::int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) {
        --q;
    }
    return static_cast<std::int32_t>(q);
}

bool invert_4x4(const double m[16], double inv[16]) noexcept {
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(m[i])) return false;
    }
    double aug[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            aug[r][c] = m[r * 4 + c];
            aug[r][4 + c] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        double best = std::abs(aug[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            const double v = std::abs(aug[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (!(best > 1e-14)) return false;
        if (piv != col) {
            for (int c = 0; c < 8; ++c) {
                std::swap(aug[col][c], aug[piv][c]);
            }
        }
        const double inv_diag = 1.0 / aug[col][col];
        for (int c = 0; c < 8; ++c) {
            aug[col][c] *= inv_diag;
        }
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double factor = aug[r][col];
            if (factor == 0.0) continue;
            for (int c = 0; c < 8; ++c) {
                aug[r][c] -= factor * aug[col][c];
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            inv[r * 4 + c] = aug[r][4 + c];
            if (!std::isfinite(inv[r * 4 + c])) return false;
        }
    }
    return true;
}

}  // namespace

struct TSDFVolume::Impl {
    double voxel_size = 0.02;
    double sdf_trunc = 0.06;
    int block_size = 8;
    bool has_color = false;
    std::unordered_map<BlockCoord, VoxelBlock, BlockCoordHash> blocks;

    Impl(double vs, double trunc, int bs)
        : voxel_size(vs), sdf_trunc(trunc), block_size(bs) {}

    // FORMAL_PIN_START:TSDF_VOXEL_INDEX
    BlockCoord world_to_block(double wx, double wy, double wz) const noexcept {
        const double inv_v = 1.0 / voxel_size;
        const auto vx = static_cast<std::int64_t>(std::floor(wx * inv_v));
        const auto vy = static_cast<std::int64_t>(std::floor(wy * inv_v));
        const auto vz = static_cast<std::int64_t>(std::floor(wz * inv_v));
        return {
            floor_div_i64(vx, block_size),
            floor_div_i64(vy, block_size),
            floor_div_i64(vz, block_size),
        };
    }

    const Voxel* find_voxel(std::int64_t vx, std::int64_t vy, std::int64_t vz) const noexcept {
        const std::int32_t bx = floor_div_i64(vx, block_size);
        const std::int32_t by = floor_div_i64(vy, block_size);
        const std::int32_t bz = floor_div_i64(vz, block_size);
        auto it = blocks.find({bx, by, bz});
        if (it == blocks.end()) return nullptr;
        const int lx = static_cast<int>(vx - static_cast<std::int64_t>(bx) * block_size);
        const int ly = static_cast<int>(vy - static_cast<std::int64_t>(by) * block_size);
        const int lz = static_cast<int>(vz - static_cast<std::int64_t>(bz) * block_size);
        const std::size_t idx =
            (static_cast<std::size_t>(lz) * static_cast<std::size_t>(block_size) +
             static_cast<std::size_t>(ly)) * static_cast<std::size_t>(block_size) +
            static_cast<std::size_t>(lx);
        return &it->second.voxels[idx];
    }
    // FORMAL_PIN_END:TSDF_VOXEL_INDEX
};

TSDFVolume::TSDFVolume(double voxel_size, double sdf_trunc, int block_size) {
    if (!std::isfinite(voxel_size) || voxel_size <= 0.0) {
        throw std::invalid_argument("voxel_size must be positive and finite");
    }
    if (!std::isfinite(sdf_trunc) || sdf_trunc <= 0.0) {
        throw std::invalid_argument("sdf_trunc must be positive and finite");
    }
    if (block_size < 1 || block_size > 128) {
        throw std::invalid_argument("block_size must be in [1, 128]");
    }
    impl_ = std::make_unique<Impl>(voxel_size, sdf_trunc, block_size);
}

TSDFVolume::~TSDFVolume() = default;
TSDFVolume::TSDFVolume(TSDFVolume&&) noexcept = default;
TSDFVolume& TSDFVolume::operator=(TSDFVolume&&) noexcept = default;

std::size_t TSDFVolume::num_blocks() const noexcept { return impl_->blocks.size(); }
double TSDFVolume::voxel_size() const noexcept { return impl_->voxel_size; }
double TSDFVolume::sdf_trunc() const noexcept { return impl_->sdf_trunc; }
int TSDFVolume::block_size() const noexcept { return impl_->block_size; }
bool TSDFVolume::has_color() const noexcept { return impl_->has_color; }

void TSDFVolume::integrate(
    const double* depth,
    std::size_t height,
    std::size_t width,
    const double K[9],
    const double pose[16],
    const double* rgb,
    double depth_scale,
    double depth_trunc) {
    if (!depth && height * width > 0) {
        throw std::invalid_argument("depth pointer must not be null");
    }
    if (!K || !pose) {
        throw std::invalid_argument("K and pose pointers must not be null");
    }
    if (!std::isfinite(depth_scale) || depth_scale <= 0.0) {
        throw std::invalid_argument("depth_scale must be positive and finite");
    }
    if (!std::isfinite(depth_trunc) || depth_trunc <= 0.0) {
        throw std::invalid_argument("depth_trunc must be positive and finite");
    }
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(K[i])) {
            throw std::invalid_argument("K must contain finite values");
        }
    }
    const double fx = K[0];
    const double skew = K[1];
    const double cx = K[2];
    const double fy = K[4];
    const double cy = K[5];
    if (std::abs(fx) < 1e-12 || std::abs(fy) < 1e-12) {
        throw std::invalid_argument("K focal lengths fx and fy must be non-zero");
    }

    double inv_pose[16]{};
    if (!invert_4x4(pose, inv_pose)) {
        throw std::invalid_argument("pose must be an invertible finite 4x4 matrix");
    }
    if (height == 0 || width == 0) {
        return;
    }

    if (rgb != nullptr) {
        impl_->has_color = true;
    }

    const double vs = impl_->voxel_size;
    const double trunc = impl_->sdf_trunc;
    const int bs = impl_->block_size;
    const double block_world = static_cast<double>(bs) * vs;
    const double inv_scale = 1.0 / depth_scale;
    const double step_t = std::max(vs * 0.5, std::min(trunc, block_world * 0.5));

    const double r_wc[9] = {
        pose[0], pose[1], pose[2],
        pose[4], pose[5], pose[6],
        pose[8], pose[9], pose[10],
    };
    const double t_wc[3] = {pose[3], pose[7], pose[11]};

    // Pass 1: allocate all blocks intersecting the truncation band along valid depth rays.
    // Neighboring rays often revisit the same two blocks on either side of a face.
    // Unordered-map element pointers remain valid across rehashes.
    const BlockCoord* last_block = nullptr;
    const BlockCoord* previous_block = nullptr;
    double max_measured_z = 0.0;
    for (std::size_t v = 0; v < height; ++v) {
        const double ry = (static_cast<double>(v) - cy) / fy;
        const double* row_d = depth + v * width;
        for (std::size_t u = 0; u < width; ++u) {
            const double raw_d = row_d[u];
            const double z = raw_d * inv_scale;
            if (!std::isfinite(z) || z <= 0.0 || z > depth_trunc) {
                continue;
            }
            max_measured_z = std::max(max_measured_z, z);
            const double rx = (static_cast<double>(u) - cx - skew * ry) / fx;
            const double t_min = std::max(1e-4, z - trunc);
            const double t_max = z + trunc;

            const int steps = std::max(1, static_cast<int>(std::ceil((t_max - t_min) / step_t)));
            for (int s = 0; s <= steps; ++s) {
                const double t = (s == steps) ? t_max : (t_min + static_cast<double>(s) * (t_max - t_min) / static_cast<double>(steps));
                const double pcx = rx * t;
                const double pcy = ry * t;
                const double pcz = t;
                const double pwx = r_wc[0] * pcx + r_wc[1] * pcy + r_wc[2] * pcz + t_wc[0];
                const double pwy = r_wc[3] * pcx + r_wc[4] * pcy + r_wc[5] * pcz + t_wc[1];
                const double pwz = r_wc[6] * pcx + r_wc[7] * pcy + r_wc[8] * pcz + t_wc[2];
                const BlockCoord bc = impl_->world_to_block(pwx, pwy, pwz);
                if (last_block && bc == *last_block) continue;
                if (previous_block && bc == *previous_block) {
                    std::swap(last_block, previous_block);
                } else {
                    previous_block = last_block;
                    last_block = &impl_->blocks.try_emplace(bc, bs).first->first;
                }
            }
        }
    }

    if (impl_->blocks.empty()) {
        return;
    }

    // Collect block entries for OpenMP-parallel projective integration.
    struct BlockEntry {
        BlockCoord coord;
        VoxelBlock* block = nullptr;
    };
    std::vector<BlockEntry> entries;
    entries.reserve(impl_->blocks.size());
    for (auto& kv : impl_->blocks) {
        entries.push_back({kv.first, &kv.second});
    }

    const double r_cw[9] = {
        inv_pose[0], inv_pose[1], inv_pose[2],
        inv_pose[4], inv_pose[5], inv_pose[6],
        inv_pose[8], inv_pose[9], inv_pose[10],
    };
    const double t_cw[3] = {inv_pose[3], inv_pose[7], inv_pose[11]};
    const double inv_trunc = 1.0 / trunc;
    const double max_z_bound = depth_trunc + trunc;
    const bool integrate_rgb = (rgb != nullptr);
    const std::size_t n_blocks = entries.size();
    const std::size_t bs_u = static_cast<std::size_t>(bs);
    const std::size_t vox_per_block = bs_u * bs_u * bs_u;

    const auto gpu_backend = slimcv::gpu::select_gpu_backend(n_blocks * vox_per_block, 262144);
    if (gpu_backend != slimcv::gpu::GpuBackend::cpu) {
        std::vector<std::size_t> visible_idx;
        visible_idx.reserve(n_blocks);
        const double block_rad = 0.8660254037844386 * block_world + vs;
        for (std::size_t bi = 0; bi < n_blocks; ++bi) {
            const BlockCoord bc = entries[bi].coord;
            const double cx_w = (static_cast<double>(static_cast<std::int64_t>(bc.x) * bs) + 0.5 * static_cast<double>(bs)) * vs;
            const double cy_w = (static_cast<double>(static_cast<std::int64_t>(bc.y) * bs) + 0.5 * static_cast<double>(bs)) * vs;
            const double cz_w = (static_cast<double>(static_cast<std::int64_t>(bc.z) * bs) + 0.5 * static_cast<double>(bs)) * vs;
            const double cz_c = r_cw[6] * cx_w + r_cw[7] * cy_w + r_cw[8] * cz_w + t_cw[2];
            if (cz_c + block_rad > 0.0 && cz_c - block_rad <= max_z_bound) {
                visible_idx.push_back(bi);
            }
        }
        if (visible_idx.empty()) {
            return;
        }
        const std::size_t n_vis = visible_idx.size();
        std::vector<std::int32_t> blk_coords(n_vis * 3);
        std::vector<Voxel> blk_voxels;
        blk_voxels.reserve(n_vis * vox_per_block);
        for (std::size_t i = 0; i < n_vis; ++i) {
            const auto& e = entries[visible_idx[i]];
            blk_coords[i * 3 + 0] = e.coord.x;
            blk_coords[i * 3 + 1] = e.coord.y;
            blk_coords[i * 3 + 2] = e.coord.z;
            const auto& voxels = e.block->voxels;
            blk_voxels.insert(blk_voxels.end(), voxels.begin(), voxels.end());
        }
        if (slimcv::gpu_heavy::gpu_tsdf_integrate_blocks(
                blk_coords.data(), blk_voxels, n_vis, bs, vs, trunc,
                depth, rgb, height, width, K, inv_pose, depth_scale, depth_trunc, gpu_backend)) {
            for (std::size_t i = 0; i < n_vis; ++i) {
                std::copy_n(blk_voxels.data() + i * vox_per_block, vox_per_block,
                            entries[visible_idx[i]].block->voxels.data());
            }
            return;
        }
    }

    const int workers = slimcv::detail::active_workers(n_blocks * vox_per_block);

    slimcv::detail::partition(n_blocks, workers, [&](std::size_t b0, std::size_t b1, std::size_t) {
        for (std::size_t bi = b0; bi < b1; ++bi) {
            const BlockCoord bc = entries[bi].coord;
            Voxel* vox = entries[bi].block->voxels.data();
            const std::int64_t vx_base = static_cast<std::int64_t>(bc.x) * bs;
            const std::int64_t vy_base = static_cast<std::int64_t>(bc.y) * bs;
            const std::int64_t vz_base = static_cast<std::int64_t>(bc.z) * bs;

            // Quick block-center bounding sphere frustum cull.
            const double cx_w = (static_cast<double>(vx_base) + 0.5 * static_cast<double>(bs)) * vs;
            const double cy_w = (static_cast<double>(vy_base) + 0.5 * static_cast<double>(bs)) * vs;
            const double cz_w = (static_cast<double>(vz_base) + 0.5 * static_cast<double>(bs)) * vs;
            const double cz_c = r_cw[6] * cx_w + r_cw[7] * cy_w + r_cw[8] * cz_w + t_cw[2];
            const double block_rad = 0.8660254037844386 * block_world + vs;
            if (cz_c + block_rad <= 0.0 || cz_c - block_rad > max_z_bound) {
                continue;
            }

            for (int lz = 0; lz < bs; ++lz) {
                const double wz = (static_cast<double>(vz_base + lz) + 0.5) * vs;
                for (int ly = 0; ly < bs; ++ly) {
                    const double wy = (static_cast<double>(vy_base + ly) + 0.5) * vs;
                    const double bx_c = r_cw[1] * wy + r_cw[2] * wz + t_cw[0];
                    const double by_c = r_cw[4] * wy + r_cw[5] * wz + t_cw[1];
                    const double bz_c = r_cw[7] * wy + r_cw[8] * wz + t_cw[2];
                    Voxel* row = vox + (lz * bs + ly) * bs;
                    for (int lx = 0; lx < bs; ++lx) {
                        const double wx = (static_cast<double>(vx_base + lx) + 0.5) * vs;
                        const double pz = r_cw[6] * wx + bz_c;
                        if (pz <= 0.0) continue;
                        // Same subtraction as the SDF test below. With nondecreasing
                        // camera depth no later voxel in this row can contribute either.
                        if (pz > max_z_bound || max_measured_z - pz < -trunc) {
                            if (r_cw[6] >= 0.0) break;
                            continue;
                        }
                        const double px = r_cw[0] * wx + bx_c;
                        const double py = r_cw[3] * wx + by_c;
                        const double uf = (fx * px + skew * py) / pz + cx + 0.5;
                        const double vf = (fy * py) / pz + cy + 0.5;
                        // Truncation is floor after excluding negative projections.
                        if (!(uf >= 0.0 && uf < static_cast<double>(width) &&
                              vf >= 0.0 && vf < static_cast<double>(height))) {
                            continue;
                        }
                        const auto u = static_cast<std::ptrdiff_t>(uf);
                        const auto v = static_cast<std::ptrdiff_t>(vf);
                        const std::size_t pix = static_cast<std::size_t>(v) * width + static_cast<std::size_t>(u);
                        const double z_meas = depth[pix] * inv_scale;
                        if (!std::isfinite(z_meas) || z_meas <= 0.0 || z_meas > depth_trunc) {
                            continue;
                        }
                        const double sdf = z_meas - pz;
                        if (sdf < -trunc) {
                            continue;
                        }
                        const float tsdf_new = static_cast<float>(std::min(1.0, sdf * inv_trunc));
                        Voxel& cell = row[lx];
                        const float w_old = cell.depth_weight;
                        const float w_new = w_old + 1.0f;
                        const float sum = cell.tsdf * w_old + tsdf_new;
                        cell.tsdf = w_old == 0.0f ? sum : sum / w_new;
                        if (integrate_rgb) {
                            const double* c_ptr = rgb + pix * 3;
                            const float r_in = static_cast<float>(c_ptr[0]);
                            const float g_in = static_cast<float>(c_ptr[1]);
                            const float b_in = static_cast<float>(c_ptr[2]);
                            if (std::isfinite(r_in) && std::isfinite(g_in) && std::isfinite(b_in)) {
                                const float cw_old = cell.color_weight;
                                const float cw_new = cw_old + 1.0f;
                                const float r = cell.r * cw_old + r_in;
                                const float g = cell.g * cw_old + g_in;
                                const float b = cell.b * cw_old + b_in;
                                cell.r = cw_old == 0.0f ? r : r / cw_new;
                                cell.g = cw_old == 0.0f ? g : g / cw_new;
                                cell.b = cw_old == 0.0f ? b : b / cw_new;
                                cell.color_weight = cw_new;
                            }
                        }
                        cell.depth_weight = w_new;
                    }
                }
            }
        }
    });
}

TsdfMesh TSDFVolume::extract_mesh() const {
    TsdfMesh mesh;
    mesh.has_color = impl_->has_color;
    if (impl_->blocks.empty()) {
        return mesh;
    }

    std::vector<BlockCoord> sorted_coords;
    sorted_coords.reserve(impl_->blocks.size());
    for (const auto& kv : impl_->blocks) {
        sorted_coords.push_back(kv.first);
    }
    std::sort(sorted_coords.begin(), sorted_coords.end());

    const double vs = impl_->voxel_size;
    const int bs = impl_->block_size;

    // An edge can be reused in this Z slice or the next. Only edges lying
    // on block faces can also be visited from a different block.
    const int pitch = bs + 1;
    const int layer_size = 3 * pitch * pitch;
    std::vector<std::int64_t> edge_slots(2 * layer_size);
    std::unordered_map<EdgeKey, std::int64_t, EdgeKeyHash> shared_edges;

    auto append_edge_vertex = [&](
        std::int64_t ex, std::int64_t ey, std::int64_t ez,
        std::uint8_t axis, const Voxel* v0, const Voxel* v1) {
        const double s0 = static_cast<double>(v0->tsdf);
        const double s1 = static_cast<double>(v1->tsdf);
        const double denom = s1 - s0;
        double t = (std::abs(denom) > 1e-12) ? (-s0 / denom) : 0.5;
        t = std::clamp(t, 0.0, 1.0);

        const double p0x = (static_cast<double>(ex) + 0.5) * vs;
        const double p0y = (static_cast<double>(ey) + 0.5) * vs;
        const double p0z = (static_cast<double>(ez) + 0.5) * vs;

        const double px = p0x + (axis == 0 ? t * vs : 0.0);
        const double py = p0y + (axis == 1 ? t * vs : 0.0);
        const double pz = p0z + (axis == 2 ? t * vs : 0.0);

        mesh.vertices.push_back(px);
        mesh.vertices.push_back(py);
        mesh.vertices.push_back(pz);
        mesh.normals.push_back(0.0);
        mesh.normals.push_back(0.0);
        mesh.normals.push_back(0.0);
        if (mesh.has_color) {
            // An uncolored endpoint is missing data, not a black observation.
            const double w1 = v0->color_weight == 0.0f ? 1.0 : (v1->color_weight == 0.0f ? 0.0 : t);
            const double w0 = 1.0 - w1;
            mesh.colors.push_back(w0 * static_cast<double>(v0->r) + w1 * static_cast<double>(v1->r));
            mesh.colors.push_back(w0 * static_cast<double>(v0->g) + w1 * static_cast<double>(v1->g));
            mesh.colors.push_back(w0 * static_cast<double>(v0->b) + w1 * static_cast<double>(v1->b));
        }
    };

    for (const BlockCoord& bc : sorted_coords) {
        // Cache the 2x2x2 neighbor blocks once per block.
        const VoxelBlock* nb[2][2][2]{};
        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    auto it = impl_->blocks.find({bc.x + dx, bc.y + dy, bc.z + dz});
                    nb[dz][dy][dx] = (it != impl_->blocks.end()) ? &it->second : nullptr;
                }
            }
        }
        const std::int64_t vx_base = static_cast<std::int64_t>(bc.x) * bs;
        const std::int64_t vy_base = static_cast<std::int64_t>(bc.y) * bs;
        const std::int64_t vz_base = static_cast<std::int64_t>(bc.z) * bs;

        std::fill_n(edge_slots.data(), layer_size, -1);
        for (int lz = 0; lz < bs; ++lz) {
            std::fill_n(edge_slots.data() + ((lz + 1) & 1) * layer_size, layer_size, -1);
            for (int ly = 0; ly < bs; ++ly) {
                // Resolve the four row starts only at X block boundaries.
                auto first_column = [&](int dx) {
                    auto row = [&](int y, int z) -> const Voxel* {
                        const VoxelBlock* block = nb[z == bs][y == bs][dx];
                        if (!block) return nullptr;
                        const int iy = y == bs ? 0 : y;
                        const int iz = z == bs ? 0 : z;
                        return block->voxels.data() + (iz * bs + iy) * bs;
                    };
                    return McColumn{row(ly, lz), row(ly + 1, lz),
                                    row(ly, lz + 1), row(ly + 1, lz + 1)};
                };
                McColumn right = first_column(0);
                if (!right.complete()) continue;
                unsigned right_mask = right.mask();
                for (int lx = 0; lx < bs; ++lx) {
                    const McColumn left = right;
                    const unsigned left_mask = right_mask;
                    if (lx + 1 == bs) {
                        right = first_column(1);
                        if (!right.complete()) break;
                    } else {
                        ++right.y0z0;
                        ++right.y1z0;
                        ++right.y0z1;
                        ++right.y1z1;
                    }
                    right_mask = right.mask();
                    // Select corners 0,3,4,7 from the left and 1,2,5,6 from
                    // the right, retaining the missing-sample bit from either.
                    const unsigned inside_mask = (left_mask & 0x199u) | (right_mask & 0x166u);
                    if (inside_mask == 0 || inside_mask >= 255) continue;

                    const Voxel* cv[8] = {
                        left.y0z0, right.y0z0, right.y1z0, left.y1z0,
                        left.y0z1, right.y0z1, right.y1z1, left.y1z1,
                    };
                    auto vertex = [&](int edge_id) {
                        const McEdge& edge = kMcEdges[edge_id];
                        const int* offset = kMcCorners[edge.lo];
                        const int x = lx + offset[0], y = ly + offset[1], z = lz + offset[2];
                        auto& slot = edge_slots[(z & 1) * layer_size + 3 * (y * pitch + x) + edge.axis];
                        if (slot >= 0) return slot;

                        const auto ex = vx_base + x, ey = vy_base + y, ez = vz_base + z;
                        const auto idx = static_cast<std::int64_t>(mesh.vertices.size() / 3);
                        if ((edge.axis != 0 && (x == 0 || x == bs)) ||
                            (edge.axis != 1 && (y == 0 || y == bs)) ||
                            (edge.axis != 2 && (z == 0 || z == bs))) {
                            const auto [it, inserted] = shared_edges.try_emplace(EdgeKey{ex, ey, ez, edge.axis}, idx);
                            if (!inserted) {
                                slot = it->second;
                                return slot;
                            }
                        }
                        append_edge_vertex(ex, ey, ez, edge.axis, cv[edge.lo], cv[edge.hi]);
                        slot = idx;
                        return slot;
                    };
                    const std::int8_t* tri_edges = kCasesClassic[inside_mask];
                    for (int t = 0; t < 16 && tri_edges[t] >= 0; t += 3) {
                        const std::int64_t i0 = vertex(tri_edges[t + 0]);
                        const std::int64_t i1 = vertex(tri_edges[t + 1]);
                        const std::int64_t i2 = vertex(tri_edges[t + 2]);
                        if (i0 == i1 || i1 == i2 || i2 == i0) {
                            continue;
                        }
                        mesh.faces.push_back(i0);
                        mesh.faces.push_back(i1);
                        mesh.faces.push_back(i2);

                        const double* p0 = mesh.vertices.data() + static_cast<std::size_t>(i0) * 3;
                        const double* p1 = mesh.vertices.data() + static_cast<std::size_t>(i1) * 3;
                        const double* p2 = mesh.vertices.data() + static_cast<std::size_t>(i2) * 3;
                        const double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
                        const double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
                        const double fnx = e1y * e2z - e1z * e2y;
                        const double fny = e1z * e2x - e1x * e2z;
                        const double fnz = e1x * e2y - e1y * e2x;

                        const std::int64_t idx3[3] = {i0, i1, i2};
                        for (int k = 0; k < 3; ++k) {
                            double* dst = mesh.normals.data() + static_cast<std::size_t>(idx3[k]) * 3;
                            dst[0] += fnx;
                            dst[1] += fny;
                            dst[2] += fnz;
                        }
                    }
                }
            }
        }
    }

    for (std::size_t i = 0; i < mesh.normals.size(); i += 3) {
        double* n = mesh.normals.data() + i;
        const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (len > 0.0) {
            const double inv_len = 1.0 / len;
            n[0] *= inv_len;
            n[1] *= inv_len;
            n[2] *= inv_len;
        } else {
            n[0] = n[1] = n[2] = 0.0;
        }
    }
    return mesh;
}

std::vector<double> TSDFVolume::extract_point_cloud() const {
    TsdfMesh mesh = extract_mesh();
    return std::move(mesh.vertices);
}

}  // namespace slimcv::vision3d
