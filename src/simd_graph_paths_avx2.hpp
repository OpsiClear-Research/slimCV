#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv::detail {

struct GraphPathsBestChild {
    double value;
    std::uint32_t offset;
};

#ifdef SLIMCV_AVX2
GraphPathsBestChild best_child_8_avx2(const double* values);

struct GraphPaths2DParams {
    int cost_mode; // 0 = destination, 1 = geometric, 2 = difference
    bool path_only;
    bool all_ends;
    bool use_ends;
    bool include_start_cost;
    bool reject_nan;
    bool track_pending;
    int end_axis;
    std::ptrdiff_t max_visits;
    double step_cost;
    std::int32_t grid_size;
    std::int32_t shape[2];
    std::int32_t deltas[8];
    double half_lengths[8];
    std::size_t move_count;
    unsigned minor_axis;
    unsigned major_axis;
    std::int32_t major_stride;
    std::uint32_t major_recip;
    unsigned major_shift;
    std::int32_t lo_major;
    std::int32_t hi_major;
    std::int32_t lo_minor;
    std::int32_t hi_minor;
    const std::uint64_t* moves_0;
    const std::uint64_t* moves_1;
    const double* costs;
    const std::int32_t* starts;
    std::size_t start_count;
    const std::int32_t* ends;
    std::size_t end_count;
    double* tentative;
    std::int16_t* pred_buf;
    std::uint32_t* slot_buf;
    std::uint64_t* settled_words;
    std::vector<std::int32_t>* pending;
    std::int32_t* last_end;
    bool* stopped_early;
    std::vector<std::int32_t>* bidir_path;
    double* bidir_cost;
};

int search_lazy_2d_avx2(const GraphPaths2DParams& params);
bool search_hookless_2d_avx2(const GraphPaths2DParams& params);

void pixel_fill_interior_4_f32_avx2(
    std::int32_t node, std::int32_t span, const std::int32_t* deltas,
    const double* lengths, const float* image, std::int64_t output,
    std::ptrdiff_t* nodes, void* indices, bool i64_indices, double* data);
void pixel_fill_interior_4_f64_avx2(
    std::int32_t node, std::int32_t span, const std::int32_t* deltas,
    const double* lengths, const double* image, std::int64_t output,
    std::ptrdiff_t* nodes, void* indices, bool i64_indices, double* data);
void pixel_fill_interior_8_f32_avx2(
    std::int32_t node, std::int32_t span, const std::int32_t* deltas,
    const double* lengths, const float* image, std::int64_t output,
    std::ptrdiff_t* nodes, void* indices, bool i64_indices, double* data);
void pixel_fill_interior_8_f64_avx2(
    std::int32_t node, std::int32_t span, const std::int32_t* deltas,
    const double* lengths, const double* image, std::int64_t output,
    std::ptrdiff_t* nodes, void* indices, bool i64_indices, double* data);

void count_pixel_edges_unmasked_interior_avx2(
    std::int32_t node, std::int32_t width, std::size_t move_count,
    bool store_prefix, std::int32_t* indptr, std::int32_t& edges,
    std::int32_t& first_id, std::int32_t& last_id);
void count_pixel_edges_unmasked_interior_avx2(
    std::int32_t node, std::int32_t width, std::size_t move_count,
    bool store_prefix, std::int64_t* indptr, std::int64_t& edges,
    std::int32_t& first_id, std::int32_t& last_id);

void count_pixel_edges_masked_2d_avx2(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    const std::int32_t* ids, bool store_prefix,
    std::int32_t* indptr, std::int32_t& edges,
    std::int32_t& first_id, std::int32_t& last_id);
void count_pixel_edges_masked_2d_avx2(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    const std::int32_t* ids, bool store_prefix,
    std::int64_t* indptr, std::int64_t& edges,
    std::int32_t& first_id, std::int32_t& last_id);

void build_masked_len_lut_8_avx2(const double* lengths, double (*len_lut)[8]);

void fill_pixel_edges_masked_8_avx2(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    bool canonical_3x3, const std::int32_t* deltas,
    const double* lengths, const double (*len_lut)[8],
    const std::int32_t* ids, const void* indptr, bool i64_indices,
    std::int64_t chunk_end, void* nodes, bool ptrdiff_nodes,
    void* indices, double* data);
void fill_pixel_edges_masked_8_f32_avx2(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    bool canonical_3x3, const std::int32_t* deltas,
    const double* lengths, const double (*len_lut)[8],
    const std::int32_t* ids, const void* indptr, bool i64_indices,
    std::int64_t chunk_end, void* nodes, bool ptrdiff_nodes,
    void* indices, double* data, const float* image);
void fill_pixel_edges_masked_8_f64_avx2(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    bool canonical_3x3, const std::int32_t* deltas,
    const double* lengths, const double (*len_lut)[8],
    const std::int32_t* ids, const void* indptr, bool i64_indices,
    std::int64_t chunk_end, void* nodes, bool ptrdiff_nodes,
    void* indices, double* data, const double* image);

bool shortest_path_viterbi_avx2(
    const double* costs, std::int32_t L, std::int32_t M, std::size_t rank,
    std::size_t axis_stride, const std::int32_t* s, const std::int32_t* st,
    const std::int64_t* slice_st, const std::int64_t* lower, const std::int64_t* upper,
    std::size_t move_count, const std::uint16_t* valid_moves, std::size_t valid_move_count,
    const std::int64_t* slice_deltas, const std::int32_t* non_axis_move_offsets,
    bool reject_nan, int workers,
    double* dp_prev, double* dp_curr, std::uint16_t* pred_tied);
#endif

} // namespace slimcv::detail
