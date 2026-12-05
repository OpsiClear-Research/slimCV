#pragma once

#ifdef __cplusplus
extern "C" {
#endif

inline int omp_get_thread_num(void) { return 0; }
inline int omp_get_num_threads(void) { return 1; }
inline int omp_get_max_threads(void) { return 4; }
inline int omp_get_dynamic(void) { return 0; }
inline int omp_in_parallel(void) { return 0; }
inline void omp_set_num_threads(int) {}

#ifdef __cplusplus
}
#endif
