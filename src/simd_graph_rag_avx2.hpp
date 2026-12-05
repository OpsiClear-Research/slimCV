#pragma once

#include "graph_rag_boundary.hpp"
#include "graph_rag_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv::graph_rag {

struct alignas(64) Word512 {
    std::uint64_t w[8];
};

struct BoundaryCsrStrips {
    BoundaryCsrLayout layout;
    std::vector<BoundaryCsrSamples> strips;
    std::vector<std::vector<std::size_t>> lo_cursors;
    std::vector<std::vector<std::size_t>> hi_cursors;
    bool exceeds_bound = false;
};

template<class LabelT>
BoundaryCsrStrips extract_boundary_csr_strips(const LabelT* labels,
                                              const std::vector<std::size_t>& shape,
                                              int connectivity, std::size_t slots_hint);

void scatter_boundary_csr_strips(BoundaryCsrStrips& strips, const void* values,
                                 std::size_t elem_size, bool wide,
                                 void* indptr_out, void* indices_out, void* data_out);

#ifdef SLIMCV_AVX2
void central_msbfs_batches_avx2(
    std::size_t nodes,
    const std::uint32_t* offsets,
    const std::uint16_t* neighbors,
    const std::size_t* batch_offsets,
    const std::uint16_t* batch_sources,
    std::size_t batch_begin,
    std::size_t batch_end,
    std::uint64_t* local_totals);

double dot_avx2(std::size_t n, const double* a, const double* b);
void axpy_avx2(std::size_t n, double alpha, const double* x, double* y);
void cgs_dot4_avx2(std::size_t n, const double* w, const double* const* vecs,
                   std::size_t count, double* dots);
double cgs_axpy4_avx2(std::size_t n, double* w, const double* const* vecs,
                      const double* coeffs, std::size_t count);

template<class LabelT>
void minmax_avx2(const LabelT* data, std::size_t n, LabelT& low, LabelT& high);

template<class LabelT>
void adjacency_scan_row_avx2(const LabelT* row, const LabelT* below,
                             std::size_t width, bool diagonal, EdgeSet& edge_set);

template<class LabelT>
bool boundary_csr_interior_row_avx2(const LabelT* above, const LabelT* current,
                                    const LabelT* below, std::size_t width,
                                    std::size_t row_offset, bool diagonal,
                                    BoundaryCsrSamples& state);
#endif

} // namespace slimcv::graph_rag
