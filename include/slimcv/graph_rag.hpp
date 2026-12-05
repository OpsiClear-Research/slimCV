#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <variant>
#include <vector>

namespace slimcv::graph_rag {

using Label = std::int64_t;

struct Edge {
    Label first;
    Label second;
};

struct RegionColor {
    Label label;
    std::size_t count = 0;
    std::array<double, 3> total{};
};

struct BoundaryEdge {
    Edge edge;
    std::size_t count = 0;
    double total = 0.0;
};

struct BoundarySample {
    Edge edge;
    std::size_t pixel;
};

enum class LabelKind { u8, i16, u16, i32, i64 };
using SparseIndices = std::variant<std::span<const std::int32_t>, std::span<const std::int64_t>>;
using BoundaryValues = std::variant<std::span<const float>, std::span<const double>>;

// Collapse sorted duplicate columns within each row, preserving the input
// precision and order of accumulation. BoundaryEdge::total holds the mean.
std::vector<BoundaryEdge> collapse_boundary_csr(const SparseIndices& offsets,
    const SparseIndices& columns, const BoundaryValues& values);

// Gather fixed-width elements as bytes so the mapping's byte order is preserved.
void gather_labels(LabelKind kind, std::span<const std::byte> labels,
    std::span<const std::byte> mapping, std::span<std::byte> output, std::size_t element_size);

// An empty output span skips writing the mapped image. Omit label zero and
// absent labels from the returned centers, in ascending label order.
std::vector<std::array<Label, 2>> mapped_centroids(LabelKind kind,
    std::span<const std::byte> labels, std::span<const Label> mapping,
    std::size_t height, std::size_t width, std::size_t slots, std::span<Label> output = {});

bool fits_integer_dtype(Label value, bool is_unsigned, std::size_t width);
// Write the native integer representation of a value already checked to fit.
void scatter_ncut(std::span<std::byte> output, std::size_t width,
    std::span<const std::size_t> indices, Label value);

// Build the transposed induced CSC in the requested node order. Return
// whether the result contains a nonzero off-diagonal entry. Input spans
// must be disjoint from the output vectors.
bool extract_induced_csc(std::span<const std::int32_t> offsets,
    std::span<const std::int32_t> rows, std::span<const double> values,
    std::span<const std::int32_t> order, std::vector<std::int32_t>& out_offsets,
    std::vector<std::int32_t>& out_rows, std::vector<double>& out_values);

double sequential_dot3(double d0, double d1, double d2);

// Images are contiguous in row-major order. Shapes have one to three axes.
// The first encounter determines the ordering and orientation of each edge.
std::vector<Edge> adjacency(const Label* labels, const std::vector<std::size_t>& shape,
                            int connectivity);
template<class LabelT>
std::vector<Edge> adjacency(const LabelT* labels, const std::vector<std::size_t>& shape,
                            int connectivity);
std::vector<RegionColor> region_colors(const Label* labels, const double* rgb,
                                       std::size_t size, std::size_t label_count);
template<class LabelT, class PixelT>
std::vector<RegionColor> region_colors(const LabelT* labels, const PixelT* rgb,
                                       std::size_t size, std::size_t label_count);
std::vector<BoundaryEdge> boundary(const Label* labels, const double* values,
                                  const std::vector<std::size_t>& shape,
                                  int connectivity, bool single_precision);
std::vector<BoundarySample> boundary_samples(const Label* labels,
                                            const std::vector<std::size_t>& shape,
                                            int connectivity);
std::vector<std::array<Label, 2>> centroids(const Label* labels, std::size_t height,
                                           std::size_t width, std::size_t label_count);

// Edges use positions in graph node order. Components are numbered by their
// first node, independently of union order.
std::vector<Label> components(std::size_t node_count, const std::vector<Edge>& edges);

// Exact totals for a connected, undirected interpretation of square CSR with
// positive integral weights representable within the distance-sum bound.
// Returns an empty vector for a disconnected or unsupported graph.
std::vector<double> central_distances(std::size_t nodes, const std::int32_t* rows,
                                      const std::int32_t* columns,
                                      const double* weights, std::size_t entries);

bool central_distances_into(std::size_t nodes, const std::int32_t* rows,
                            const std::int32_t* columns, const double* weights,
                            std::size_t entries, double* totals);

template<class LabelT, class EdgeT>
bool boundary_exact(const LabelT* labels, const EdgeT* values,
                    const std::vector<std::size_t>& shape, int connectivity,
                    std::vector<BoundaryEdge>& result);

template<class LabelT>
std::array<std::size_t, 2> boundary_sample_counts(const LabelT* labels,
    const std::vector<std::size_t>& shape, int connectivity);

template<class LabelT, class EdgeT>
void write_boundary_values(const LabelT* labels, const EdgeT* values,
    const std::vector<std::size_t>& shape, int connectivity, std::array<std::size_t, 2> counts,
    void* low, void* high, EdgeT* output, bool wide);

struct SpectralCut {
    std::vector<std::uint8_t> mask;
    double cost;
};

// Score evenly spaced cuts on an eigenvector of the normalized Laplacian.
// Weights are an undirected CSC matrix and degrees follow its column order.
SpectralCut spectral_cut(const double* eigenvector, const double* degrees,
                         std::size_t nodes, const std::int32_t* columns,
                         const std::int32_t* rows, const double* weights,
                         std::size_t cuts);
SpectralCut spectral_cut(const double* eigenvector, const double* degrees,
                         std::size_t nodes, const std::int32_t* columns,
                         const std::int32_t* rows, const double* weights,
                         std::size_t cuts, bool symmetric);

struct BoundaryExtract {
    std::vector<Label> lo_first;
    std::vector<Label> lo_second;
    std::vector<std::size_t> lo_pixels;
    std::vector<Label> hi_first;
    std::vector<Label> hi_second;
    std::vector<std::size_t> hi_pixels;
    std::vector<Label> edge_first;
    std::vector<Label> edge_second;
    std::vector<std::size_t> edge_counts;
    std::size_t extent = 0;
};

template<class LabelT>
BoundaryExtract extract_boundary_values(const LabelT* labels,
                                        const std::vector<std::size_t>& shape,
                                        int connectivity);

struct BoundaryCsrLayout {
    std::vector<std::size_t> indptr;
    std::vector<std::size_t> lo_cursor;
    std::vector<std::size_t> hi_cursor;
    std::size_t total = 0;
    std::size_t extent = 0;
};

template<class LabelT>
BoundaryCsrLayout boundary_csr_counts(const LabelT* labels,
                                      const std::vector<std::size_t>& shape,
                                      int connectivity);

template<class LabelT>
void fill_boundary_csr(const LabelT* labels, const void* values,
                       const std::vector<std::size_t>& shape, int connectivity,
                       BoundaryCsrLayout& layout, std::size_t elem_size, bool wide,
                       void* indices_out, void* data_out);

struct BoundaryCsrExtracted {
    BoundaryCsrLayout layout;
    std::vector<BoundarySample> lo_samples;
    std::vector<BoundarySample> hi_samples;
};

template<class LabelT>
BoundaryCsrExtracted boundary_csr_extract(const LabelT* labels,
                                          const std::vector<std::size_t>& shape,
                                          int connectivity);

bool fiedler_vector(std::size_t nodes,
                    const std::int32_t* lap_offsets, const std::int32_t* lap_indices,
                    const double* lap_values,
                    const std::int32_t* w_offsets, const std::int32_t* w_indices,
                    const double* w_weights,
                    const double* degrees, const double* v0, std::size_t cuts,
                    double* eigenvector);

bool fiedler_cut(std::size_t nodes,
                 const std::int32_t* lap_offsets, const std::int32_t* lap_indices,
                 const double* lap_values,
                 const std::int32_t* w_offsets, const std::int32_t* w_indices,
                 const double* w_weights,
                 const double* degrees, const double* v0, std::size_t cuts,
                 SpectralCut& cut);

} // namespace slimcv::graph_rag
