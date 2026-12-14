#pragma once

#include "slimcv/morphology.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>

namespace slimcv::detail {
struct MorphologyFootprintView {
    const std::int64_t* offsets = nullptr;
    std::size_t offset_count = 0;
    std::int64_t iterations = 1;
    bool scipy_separable = false;
};
MorphologyInfo morphology_raw_into(const void*, void*, PixelType, PixelType,
    const std::size_t*, std::size_t, const MorphologyFootprintView*, std::size_t,
    MorphologyOp, MorphologyMode, double);
} // namespace slimcv::detail

namespace slimcv::bindings {

using SpatialShape = std::span<const std::size_t>;
enum class ImageLayout { spatial, rgb_to_gray, gray_to_rgb, elements };

struct PreparedImage {
    array input;
    std::array<std::size_t, 4> extents;
    std::size_t rank;
    std::size_t pixels;

    SpatialShape shape() const { return {extents.data(), rank}; }
};

PreparedImage prepare_image(const array& image, const dtype& input_dtype,
                            ImageLayout layout = ImageLayout::spatial);

inline int native_real_typenum(const array& image) {
    const auto* descr = PyArray_DESCR(image.array_ptr());
    const auto typenum = numpy_detail::descr_typenum(descr);
    if (typenum == NPY_UINT8 ||
        ((typenum == NPY_FLOAT || typenum == NPY_DOUBLE) &&
         is_native_byteorder(numpy_detail::descr_byteorder(descr))))
        return typenum;
    return -1;
}

int equivalent_real_typenum(const array& image);

using ExecuteKernel = void (*)(const void*, void*, SpatialShape, const void*);

array execute_erased(const array& image,
                     const dtype& input_dtype,
                     const dtype& output_dtype,
                     ImageLayout layout,
                     ExecuteKernel fn, const void* ctx);

struct RealKernels {
    ExecuteKernel uint8, float32, float64;
};

array execute_real(const array& image, int typenum, bool promote_uint8, ImageLayout layout,
                   RealKernels kernels, const void* context, const char* error);

template<class Input, class Output, class F>
constexpr ExecuteKernel erase_execute_kernel() {
    return +[](const void* src, void* dst, SpatialShape shape, const void* ctx) {
        (*static_cast<const F*>(ctx))(static_cast<const Input*>(src), static_cast<Output*>(dst), shape);
    };
}

template<bool promote_uint8, class F>
array execute_real_kernel(const array& image, int typenum, ImageLayout layout, const F& function,
                          const char* error = "supported dtypes are uint8, float32, and float64") {
    using Output = std::conditional_t<promote_uint8, double, std::uint8_t>;
    return execute_real(image, typenum, promote_uint8, layout, {
        erase_execute_kernel<std::uint8_t, Output, F>(),
        erase_execute_kernel<float, float, F>(),
        erase_execute_kernel<double, double, F>()
    }, std::addressof(function), error);
}

} // namespace slimcv::bindings

void bind_core_cold(nanobind::module_& m);
