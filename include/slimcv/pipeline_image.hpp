#pragma once

#include "image.hpp"
#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace slimcv::pipeline {

enum class Op {
    rgb2gray, gaussian, sobel, greater, invert, prewitt, scharr,
    cast_f32, cast_f64, scale, add, clamp,
    box_filter, iir_gaussian, remap, parabolic_envelope, integral, binary_pointwise
};
enum class GaussianPrecision { precise, fast };
enum class BinaryOp { sub, mul, div, min, max };
enum class DType { u8, f32, f64, boolean };
struct Transform {
    Op op;
    double parameter = 0; // Gaussian sigma, box radius, parabolic scale, strict comparison threshold, scale factor or addend
    Border border = Border::nearest;
    double truncate = 4;
    GaussianPrecision precision = GaussianPrecision::precise;
    BinaryOp binary_op = BinaryOp::sub;
    const void* aux_a = nullptr;
    const void* aux_b = nullptr;
    DType aux_dtype = DType::f64;
    int aux_order = 1;
    double aux_cval = 0.0;

    constexpr bool valid_precision() const noexcept {
        return precision == GaussianPrecision::precise ||
               (op == Op::gaussian && precision == GaussianPrecision::fast);
    }
};
// Nonempty, naturally aligned, contiguous spatial axes with optional
// interleaved RGB. Booleans occupy one byte each. The caller owns the buffer.
// Five-field aggregate initialization describes a 2D image as before.
struct View {
    const void* data;
    std::size_t height, width, channels;
    DType dtype;

    // Use from_shape for 1D, 3D and 4D. Width is the last spatial extent,
    // height the product of the rest. Only ranks 3 and 4 need a stored prefix.
    std::size_t spatial_rank = 2;
    std::array<std::size_t, 3> leading{};

    static View from_shape(const void* data, std::span<const std::size_t> spatial,
                           DType dtype, std::size_t channels = 1);
    constexpr std::size_t rank() const noexcept { return spatial_rank; }
    constexpr std::array<std::size_t, 4> shape() const noexcept {
        switch (rank()) {
        case 1: return {width};
        case 2: return {height, width};
        case 3: return {leading[0], leading[1], width};
        case 4: return {leading[0], leading[1], leading[2], width};
        default: return {};
        }
    }

    // Aggregate fields are writable, so verify the prefix before trusting
    // either its product or the rank. Exact divisions cannot overflow.
    constexpr bool valid_shape() const noexcept {
        if (!height || !width || !rank() || rank() > 4) return false;
        if (rank() <= 2)
            return (rank() == 2 || height == 1) && leading == std::array<std::size_t, 3>{};
        if (rank() == 3 && leading[2]) return false;
        auto remaining = height;
        for (std::size_t i = 0; i < rank()-1; ++i) {
            if (!leading[i] || remaining % leading[i]) return false;
            remaining /= leading[i];
        }
        return remaining == 1;
    }
};

// Construction from a View copies; copying an Image shares the owning buffer.
// No result buffer is ever reused as engine scratch.
struct Image {
    explicit Image(View);
    // Pin the supplied owner without copying. Borrowing does not grant
    // permission to write to a read-only source, even if it has one owner.
    static Image borrow(View, std::shared_ptr<void> owner);
    bool unique() const noexcept { return !borrowed_ && data_.use_count() == 1; }
    View view() const noexcept {
        auto result = shape_;
        result.data = data_.get();
        return result;
    }
    void* data() noexcept { return data_.get(); }
    const void* data() const noexcept { return data_.get(); }

private:
    friend class ImageEngine;
    friend class DeviceImage;
    struct Uninitialized {};
    Image(View, Uninitialized);
    Image(View, std::shared_ptr<void>);
    View shape_;
    std::shared_ptr<std::byte[]> data_;
    bool borrowed_ = false;
};

// Reusable across shapes and concurrent callers. An empty transform list is
// an owning copy. Native image kernels define the arithmetic and boundaries.
class ImageEngine {
public:
    ImageEngine();
    Image run(View, std::span<const Transform>);
    // Same-source fan-out. Outputs are independent, in branch order.
    std::vector<Image> run_horizontal(View, std::span<const std::span<const Transform>> branches);
    // Each destination must be disjoint from the source, the branch and
    // destination descriptors and all other destinations.
    void run_horizontal_into(View, std::span<const std::span<const Transform>> branches,
                             std::span<void* const> outputs);
    // Shape-only propagation, without requiring a materialized buffer.
    static View infer_layout(View, std::span<const Transform>);
    static std::size_t byte_size(View);
    static bool can_run_inplace(View, std::span<const Transform>);
    // An explicit device request takes precedence over CPU branch batching.
    static bool cuda_requested();
    // Validate the chain and return its output layout with data == nullptr.
    static View output_spec(View, std::span<const Transform>);
    // The caller supplies disjoint, aligned storage for exactly that layout.
    void run_into(View, std::span<const Transform>, void* output);
    // The caller owns writable storage. Only exact aliases and pointwise
    // chains preserving the layout at every step are legal.
    void run_inplace(View, std::span<const Transform>, void* output);
    std::string explain() const;

private:
    friend struct DenseUnary;
    struct State;
    std::shared_ptr<State> state_;
};

} // namespace slimcv::pipeline
