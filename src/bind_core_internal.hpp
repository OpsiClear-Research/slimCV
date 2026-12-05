#pragma once

#include "slimcv/morphology.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include <cstddef>
#include <cstdint>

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

struct PreparedExecute {
    array input;
    array output;
    const void* source;
    void* destination;
    std::size_t h;
    std::size_t w;
};

void check_image_shape(const array& a, bool rgb);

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

using ExecuteKernel = void (*)(const void*, void*, std::size_t, std::size_t, const void*);

PreparedExecute prepare_execute(const array& image,
                                const dtype& input_dtype,
                                const dtype& output_dtype,
                                bool flat);

array execute_erased(const array& image,
                     const dtype& input_dtype,
                     const dtype& output_dtype,
                     bool flat,
                     ExecuteKernel fn, const void* ctx);

struct RealKernels {
    ExecuteKernel uint8, float32, float64;
};

array execute_real(const array& image, int typenum, bool promote_uint8, bool flat,
                   RealKernels kernels, const void* context, const char* error);

template<class Input, class Output, class F>
constexpr ExecuteKernel erase_execute_kernel() {
    return +[](const void* src, void* dst, std::size_t h, std::size_t w, const void* ctx) {
        (*static_cast<const F*>(ctx))(static_cast<const Input*>(src), static_cast<Output*>(dst), h, w);
    };
}

} // namespace slimcv::bindings

void bind_core_cold(nanobind::module_& m);
