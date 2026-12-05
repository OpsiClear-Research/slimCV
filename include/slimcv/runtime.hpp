#pragma once

namespace slimcv {
// Process-wide worker limit, shared by all algorithms and calling threads.
// Default: 1 (serial). Set >1 to opt into parallel execution, or 1 to disable it.
// Each call snapshots the limit. Small images still run serially. SIMD is independent.
void set_num_threads(int count);
int get_num_threads();
bool has_avx2();
}
