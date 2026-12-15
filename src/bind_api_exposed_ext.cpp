#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"

#include "slimcv/image_layout_stats.hpp"
#include "slimcv/morphology.hpp"
#include "slimcv/pixel_ops.hpp"
#include "slimcv/reconstruction.hpp"
#include "slimcv/spline_filter.hpp"
#include "slimcv/uniform_filter.hpp"
#include "slimcv/windowed_resample.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

using Shape = std::vector<Py_ssize_t>;

Shape dimensions(const b::array& a) {
    return {a.shape(), a.shape() + a.ndim()};
}

std::vector<std::size_t> size_shape(const b::array& a) {
    std::vector<std::size_t> out(static_cast<std::size_t>(a.ndim()));
    for (Py_ssize_t d = 0; d < a.ndim(); ++d) {
        out[static_cast<std::size_t>(d)] = static_cast<std::size_t>(a.shape(d));
    }
    return out;
}

b::array checked_array(nb::handle obj) {
    auto a = b::as_array(obj);
    b::check_array_storage_with_buffers(a);
    return a;
}

b::array native_contiguous(nb::handle obj) {
    auto a = checked_array(obj);
    if (!b::is_native_byteorder(a.dtype())) {
        a = nb::cast<b::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    }
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous image");
}

Py_ssize_t parse_index(nb::handle h) {
    auto n = PyNumber_AsSsize_t(h.ptr(), PyExc_OverflowError);
    if (n == -1 && PyErr_Occurred()) {
        throw nb::python_error();
    }
    return n;
}

double parse_number(nb::handle h) {
    const double v = PyFloat_AsDouble(h.ptr());
    if (PyErr_Occurred()) {
        throw nb::python_error();
    }
    return v;
}

bool is_scalar_int(nb::handle h) {
    return PyIndex_Check(h.ptr()) &&
           (!PyArray_Check(h.ptr()) || nb::borrow<b::array>(h).ndim() == 0);
}

slimcv::ResampleKernel parse_resample_kernel(const std::string& method) {
    if (method == "lanczos") return slimcv::ResampleKernel::lanczos;
    if (method == "bicubic") return slimcv::ResampleKernel::bicubic;
    if (method == "hamming") return slimcv::ResampleKernel::hamming;
    if (method == "box") return slimcv::ResampleKernel::box;
    if (method == "bilinear") return slimcv::ResampleKernel::bilinear;
    if (method == "nearest") return slimcv::ResampleKernel::nearest;
    throw nb::value_error(("unsupported resample method: '" + method + "'").c_str());
}

slimcv::GaussianBorder parse_gaussian_border(const std::string& mode) {
    if (mode == "reflect" || mode == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (mode == "constant" || mode == "grid-constant") return slimcv::GaussianBorder::constant;
    if (mode == "nearest" || mode == "edge") return slimcv::GaussianBorder::nearest;
    if (mode == "mirror") return slimcv::GaussianBorder::mirror;
    if (mode == "wrap" || mode == "grid-wrap") return slimcv::GaussianBorder::wrap;
    throw nb::value_error(("unsupported boundary mode: '" + mode + "'").c_str());
}

slimcv::MorphologyMode parse_morphology_mode(const std::string& mode) {
    if (mode == "reflect") return slimcv::MorphologyMode::reflect;
    if (mode == "constant") return slimcv::MorphologyMode::constant;
    if (mode == "nearest") return slimcv::MorphologyMode::nearest;
    if (mode == "mirror") return slimcv::MorphologyMode::mirror;
    if (mode == "wrap") return slimcv::MorphologyMode::wrap;
    if (mode == "max") return slimcv::MorphologyMode::maximum;
    if (mode == "min") return slimcv::MorphologyMode::minimum;
    if (mode == "ignore") return slimcv::MorphologyMode::ignore;
    throw nb::value_error(("unsupported morphology mode: '" + mode + "'").c_str());
}

slimcv::DihedralOp parse_dihedral_op(nb::handle op) {
    if (is_scalar_int(op)) {
        const auto code = parse_index(op);
        if (code < 1 || code > 8) {
            throw nb::value_error("orient_2d tag must be in 1..8");
        }
        return static_cast<slimcv::DihedralOp>(code);
    }
    if (PyUnicode_Check(op.ptr())) {
        const auto s = nb::cast<std::string>(op);
        if (s == "identity") return slimcv::DihedralOp::identity;
        if (s == "flip_h") return slimcv::DihedralOp::flip_h;
        if (s == "rotate_180") return slimcv::DihedralOp::rotate_180;
        if (s == "flip_v") return slimcv::DihedralOp::flip_v;
        if (s == "transpose") return slimcv::DihedralOp::transpose;
        if (s == "rotate_90_cw") return slimcv::DihedralOp::rotate_90_cw;
        if (s == "transverse") return slimcv::DihedralOp::transverse;
        if (s == "rotate_270_cw") return slimcv::DihedralOp::rotate_270_cw;
    }
    throw nb::value_error("orient_2d op must be an EXIF orientation tag (1..8) or D4 name");
}

nb::object write_or_cast_output(const b::array& result, nb::handle output, const Shape& shape) {
    if (output.is_none()) {
        return result;
    }
    if (PyArray_Check(output.ptr())) {
        auto target = b::validate_out_array(output, shape, NPY_NOTYPE);
        if (PyArray_CopyInto(target.array_ptr(), result.array_ptr()) < 0) {
            throw nb::python_error();
        }
        return target;
    }
    auto np = nb::module_::import_("numpy");
    auto dt = nb::cast<b::dtype>(np.attr("dtype")(output));
    if (b::dtype_matches(result.dtype(), dt)) {
        return result;
    }
    return result.attr("astype")(dt);
}

std::vector<std::ptrdiff_t> dense_byte_strides(const std::vector<std::size_t>& shape, std::size_t itemsize) {
    std::vector<std::ptrdiff_t> strides(shape.size(), 0);
    std::ptrdiff_t s = static_cast<std::ptrdiff_t>(itemsize);
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = s;
        s *= static_cast<std::ptrdiff_t>(shape[i]);
    }
    return strides;
}

std::vector<std::size_t> c_elem_strides(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> strides(shape.size(), 1);
    for (std::size_t i = shape.size(); i-- > 1;) {
        strides[i - 1] = strides[i] * shape[i];
    }
    return strides;
}

slimcv::ReconstructionType to_recon_type(slimcv::PixelType pt) {
    switch (pt) {
        case slimcv::PixelType::boolean: return slimcv::ReconstructionType::boolean;
        case slimcv::PixelType::uint8: return slimcv::ReconstructionType::uint8;
        case slimcv::PixelType::int8: return slimcv::ReconstructionType::int8;
        case slimcv::PixelType::uint16: return slimcv::ReconstructionType::uint16;
        case slimcv::PixelType::int16: return slimcv::ReconstructionType::int16;
        case slimcv::PixelType::uint32: return slimcv::ReconstructionType::uint32;
        case slimcv::PixelType::int32: return slimcv::ReconstructionType::int32;
        case slimcv::PixelType::uint64: return slimcv::ReconstructionType::uint64;
        case slimcv::PixelType::int64: return slimcv::ReconstructionType::int64;
        case slimcv::PixelType::float32: return slimcv::ReconstructionType::float32;
        case slimcv::PixelType::float64: return slimcv::ReconstructionType::float64;
    }
    throw std::invalid_argument("unsupported reconstruction pixel type");
}

struct PreparedReconFootprint {
    std::vector<std::uint8_t> data;
    std::vector<std::size_t> shape;
    std::vector<std::size_t> offset;
};

PreparedReconFootprint prepare_recon_footprint(nb::handle fp_handle, std::size_t ndim, bool allow_even_center) {
    PreparedReconFootprint fp;
    if (fp_handle.is_none()) {
        fp.shape.assign(ndim, 3);
        fp.offset.assign(ndim, 1);
        std::size_t n = 1;
        for (std::size_t d = 0; d < ndim; ++d) {
            n *= 3;
        }
        fp.data.assign(n, 1);
        return fp;
    }
    auto arr = b::as_c_array<bool>(checked_array(fp_handle));
    if (static_cast<std::size_t>(arr.ndim()) != ndim) {
        throw nb::value_error("footprint and image ranks must match");
    }
    fp.shape.resize(ndim);
    fp.offset.resize(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        const auto ext = static_cast<std::size_t>(arr.shape(static_cast<Py_ssize_t>(d)));
        if (ext == 0 || (!allow_even_center && (ext % 2 == 0))) {
            throw nb::value_error("footprint dimensions must be positive odd integers");
        }
        fp.shape[d] = ext;
        fp.offset[d] = ext / 2;
    }
    const auto* raw = reinterpret_cast<const std::uint8_t*>(arr.data());
    fp.data.assign(raw, raw + static_cast<std::size_t>(arr.size()));
    return fp;
}

PreparedReconFootprint make_cross_footprint(std::size_t ndim) {
    PreparedReconFootprint fp;
    fp.shape.assign(ndim, 3);
    fp.offset.assign(ndim, 1);
    std::size_t total = 1;
    for (std::size_t d = 0; d < ndim; ++d) {
        total *= 3;
    }
    fp.data.assign(total, 0);
    const auto strides = c_elem_strides(fp.shape);
    for (std::size_t i = 0; i < total; ++i) {
        std::size_t rem = i;
        std::size_t l1 = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t c = rem / strides[d];
            rem %= strides[d];
            l1 += (c == 1) ? 0 : 1;
        }
        if (l1 <= 1) {
            fp.data[i] = 1;
        }
    }
    return fp;
}

b::array run_reconstruction_dense(
    const void* seed_ptr, slimcv::PixelType seed_pt, std::size_t seed_bytes,
    const void* mask_ptr, slimcv::PixelType mask_pt, std::size_t mask_bytes,
    const std::vector<std::size_t>& shape,
    PreparedReconFootprint fp,
    slimcv::ReconstructionMethod method) {
    const std::size_t ndim = shape.size();
    const auto fp_strides_elem = c_elem_strides(fp.shape);
    std::size_t center_idx = 0;
    for (std::size_t d = 0; d < ndim; ++d) {
        center_idx += fp.offset[d] * fp_strides_elem[d];
    }
    if (!fp.data.empty()) {
        fp.data[center_idx] = 0;
    }

    const auto seed_strides = dense_byte_strides(shape, slimcv::pixel_size(seed_pt));
    const auto mask_strides = dense_byte_strides(shape, slimcv::pixel_size(mask_pt));
    const auto fp_strides = dense_byte_strides(fp.shape, 1);

    slimcv::ReconstructionView seed_view{
        seed_ptr, seed_ptr, seed_bytes,
        {shape.data(), shape.size()}, {seed_strides.data(), seed_strides.size()},
        to_recon_type(seed_pt), false
    };
    slimcv::ReconstructionView mask_view{
        mask_ptr, mask_ptr, mask_bytes,
        {shape.data(), shape.size()}, {mask_strides.data(), mask_strides.size()},
        to_recon_type(mask_pt), false
    };
    slimcv::ReconstructionView fp_view{
        fp.data.data(), fp.data.data(), fp.data.size(),
        {fp.shape.data(), fp.shape.size()}, {fp_strides.data(), fp_strides.size()},
        slimcv::ReconstructionType::boolean, false
    };
    slimcv::ReconstructionFootprint rf{fp_view, {fp.offset.data(), fp.offset.size()}};

    const bool ordered = slimcv::reconstruction_ordered(seed_view, mask_view, method);
    if (!ordered) {
        throw nb::value_error(
            method == slimcv::ReconstructionMethod::dilation
                ? "Intensity of seed image must be less than that of the mask image for reconstruction by dilation."
                : "Intensity of seed image must be greater than that of the mask image for reconstruction by erosion.");
    }

    const auto req = slimcv::reconstruction_requirements(seed_view, mask_view, rf);
    slimcv::ReconstructionZero zero{};
    if (slimcv::reconstruction_negative_zero(seed_view, mask_view)) {
        zero.supplied = true;
        zero.negative = true;
    }

    const bool out_f32 = (req.output_type == slimcv::ReconstructionType::float32);
    Shape out_shape(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        out_shape[d] = static_cast<Py_ssize_t>(shape[d]);
    }
    b::array out = out_f32 ? b::array(b::alloc_c_array<float>(out_shape))
                           : b::array(b::alloc_c_array<double>(out_shape));

    {
        nb::gil_scoped_release release;
        std::vector<unsigned char> padded_out(req.output_bytes);
        std::vector<unsigned char> mask_buf(req.mask_bytes);
        std::vector<std::size_t> to_pad(req.samples), from_pad(req.padded_samples);
        std::vector<std::size_t> queue(req.samples), pos(req.samples), heads(req.bucket_heads);
        std::vector<std::ptrdiff_t> neighbors(req.neighbor_capacity);

        slimcv::ReconstructionBuffers bufs{
            {padded_out.data(), padded_out.size()},
            {mask_buf.data(), mask_buf.size()},
            {to_pad.data(), to_pad.size()},
            {from_pad.data(), from_pad.size()},
            {queue.data(), queue.size()},
            {pos.data(), pos.size()},
            {heads.data(), heads.size()},
            {neighbors.data(), neighbors.size()},
        };
        slimcv::reconstruction_into(seed_view, mask_view, rf, method, bufs, zero);

        std::vector<std::size_t> padded_shape(ndim);
        for (std::size_t d = 0; d < ndim; ++d) {
            padded_shape[d] = shape[d] + fp.shape[d] - 1;
        }
        const auto p_strides = c_elem_strides(padded_shape);
        const auto o_strides = c_elem_strides(shape);
        const std::size_t elem_sz = out_f32 ? sizeof(float) : sizeof(double);
        auto* dst_bytes = static_cast<unsigned char*>(out.mutable_data());
        const std::size_t width = shape.back();
        const std::size_t rows = req.samples / width;
        for (std::size_t r = 0; r < rows; ++r) {
            std::size_t rem = r * width;
            std::size_t p_idx = 0;
            for (std::size_t d = 0; d < ndim; ++d) {
                const std::size_t coord = rem / o_strides[d];
                rem %= o_strides[d];
                p_idx += (coord + fp.offset[d]) * p_strides[d];
            }
            std::memcpy(dst_bytes + r * width * elem_sz, padded_out.data() + p_idx * elem_sz, width * elem_sz);
        }
    }
    return out;
}

std::vector<slimcv::MorphologyFootprint> build_morph_footprints(nb::handle fp_handle, std::size_t rank) {
    if (fp_handle.is_none()) {
        slimcv::MorphologyFootprint cross;
        cross.offsets.assign((2 * rank + 1) * rank, 0);
        for (std::size_t d = 0; d < rank; ++d) {
            cross.offsets[d * rank + d] = -1;
            cross.offsets[(2 * rank - d) * rank + d] = 1;
        }
        cross.scipy_separable = (rank == 1);
        return {std::move(cross)};
    }
    auto fp = b::as_c_array<bool>(checked_array(fp_handle));
    if (static_cast<std::size_t>(fp.ndim()) != rank) {
        throw nb::value_error("footprint and image must have the same rank");
    }
    const auto shape = size_shape(fp);
    slimcv::MorphologyFootprint plan;
    plan.iterations = 1;
    plan.scipy_separable = std::all_of(shape.begin(), shape.end(), [](std::size_t n) { return n % 2 != 0; });
    std::vector<std::size_t> center(rank);
    for (std::size_t d = 0; d < rank; ++d) {
        if (shape[d] == 0) {
            throw nb::value_error("footprint dimensions must be positive");
        }
        center[d] = (shape[d] - 1) / 2;
    }
    std::vector<std::size_t> pos(rank, 0);
    const auto* bits = reinterpret_cast<const std::uint8_t*>(fp.data());
    for (Py_ssize_t i = 0; i < fp.size(); ++i) {
        if (bits[i]) {
            for (std::size_t d = 0; d < rank; ++d) {
                plan.offsets.push_back(static_cast<std::ptrdiff_t>(pos[d]) -
                                       static_cast<std::ptrdiff_t>(center[d]));
            }
        } else {
            plan.scipy_separable = false;
        }
        for (std::size_t d = rank; d-- > 0;) {
            if (++pos[d] < shape[d]) break;
            pos[d] = 0;
        }
    }
    if (plan.offsets.empty()) {
        throw nb::value_error("All-zero footprint is not supported.");
    }
    return {std::move(plan)};
}

b::array run_morph_op(const nb::module_& sub, nb::handle image_handle, nb::handle footprint,
                      slimcv::MorphologyOp op, const std::string& mode_str, double cval) {
    auto input = native_contiguous(image_handle);
    if (input.ndim() == 0) {
        throw nb::value_error("morphology requires a non-scalar image");
    }
    if (input.dtype().num() == NPY_HALF) {
        const char* name = (op == slimcv::MorphologyOp::dilation) ? "dilation" : "erosion";
        return nb::cast<b::array>(sub.attr(name)(image_handle, footprint, nb::none(), "mode"_a = mode_str, "cval"_a = cval));
    }
    const auto mode = parse_morphology_mode(mode_str);
    const auto shape = dimensions(input);
    const auto sizes = size_shape(input);
    auto plans = build_morph_footprints(footprint, sizes.size());
    auto out = b::empty_c_array(input.dtype(), shape.data(), static_cast<int>(shape.size()));
    if (!input.size()) {
        return out;
    }
    const auto ptype = b::pixel_type(input.dtype());
    slimcv::MorphologyInfo info;
    {
        b::optional_gil_release release(input.size() >= 4096);
        info = slimcv::morphology_into(input.data(), out.mutable_data(), ptype, ptype,
                                       sizes, plans, op, mode, cval);
    }
    if (info.unsupported_nan) {
        const char* name = (op == slimcv::MorphologyOp::dilation) ? "dilation" : "erosion";
        return nb::cast<b::array>(sub.attr(name)(image_handle, footprint, nb::none(), "mode"_a = mode_str, "cval"_a = cval));
    }
    return out;
}

template <typename T>
void subtract_buffers(const T* hi, const T* lo, T* dst, std::size_t count) {
    if constexpr (std::is_same_v<T, bool>) {
        for (std::size_t i = 0; i < count; ++i) {
            dst[i] = (hi[i] != lo[i]);
        }
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            dst[i] = static_cast<T>(hi[i] - lo[i]);
        }
    }
}

nb::object windowed_resample_py(
    nb::handle image,
    nb::handle output_shape,
    const std::string& method,
    double reducing_gap,
    bool premultiply_alpha,
    nb::handle crop) {
    auto arr = native_contiguous(image);
    const auto ndim = arr.ndim();
    if (ndim != 2 && ndim != 3) {
        throw nb::value_error("windowed_resample requires a 2D or 3D (H, W, C) image");
    }
    const std::size_t src_h = static_cast<std::size_t>(arr.shape(0));
    const std::size_t src_w = static_cast<std::size_t>(arr.shape(1));
    const std::size_t channels = (ndim == 3) ? static_cast<std::size_t>(arr.shape(2)) : 1;
    if (channels < 1 || channels > 4) {
        throw nb::value_error("windowed_resample supports 1 to 4 channels");
    }

    auto target_seq = b::snapshot_sequence_tuple(output_shape, "output_shape must be a sequence");
    if (target_seq.size() != 2 && !(ndim == 3 && target_seq.size() == 3)) {
        throw nb::value_error("output_shape must have length 2 (or 3 matching channels)");
    }
    const Py_ssize_t dst_h_ss = parse_index(target_seq[0]);
    const Py_ssize_t dst_w_ss = parse_index(target_seq[1]);
    if (dst_h_ss <= 0 || dst_w_ss <= 0 || src_h == 0 || src_w == 0) {
        throw nb::value_error("windowed_resample requires positive source and destination dimensions");
    }
    if (target_seq.size() == 3 && static_cast<std::size_t>(parse_index(target_seq[2])) != channels) {
        throw nb::value_error("output_shape channel count must match input");
    }
    const std::size_t dst_h = static_cast<std::size_t>(dst_h_ss);
    const std::size_t dst_w = static_cast<std::size_t>(dst_w_ss);

    slimcv::WindowedResampleOptions opts;
    opts.kernel = parse_resample_kernel(method);
    opts.reducing_gap = reducing_gap;
    opts.premultiply_alpha = premultiply_alpha;
    if (!crop.is_none()) {
        auto box = b::snapshot_sequence_tuple(crop, "crop must be a 4-tuple (x0, y0, x1, y1)");
        if (box.size() != 4) {
            throw nb::value_error("crop must contain 4 coordinates (x0, y0, x1, y1)");
        }
        opts.crop_x0 = parse_number(box[0]);
        opts.crop_y0 = parse_number(box[1]);
        opts.crop_x1 = parse_number(box[2]);
        opts.crop_y1 = parse_number(box[3]);
    }

    const int tnum = arr.dtype().num();
    slimcv::PixelType ptype;
    if (tnum == NPY_UINT8) {
        ptype = slimcv::PixelType::uint8;
    } else if (tnum == NPY_FLOAT) {
        ptype = slimcv::PixelType::float32;
    } else if (tnum == NPY_DOUBLE) {
        ptype = slimcv::PixelType::float64;
    } else {
        arr = b::as_c_array<double>(arr);
        ptype = slimcv::PixelType::float64;
    }

    Shape out_shape = (ndim == 3)
        ? Shape{dst_h_ss, dst_w_ss, static_cast<Py_ssize_t>(channels)}
        : Shape{dst_h_ss, dst_w_ss};
    auto out = b::empty_c_array(arr.dtype(), out_shape.data(), static_cast<int>(out_shape.size()));
    const void* src_ptr = arr.data();
    void* dst_ptr = out.mutable_data();
    {
        nb::gil_scoped_release release;
        slimcv::windowed_resample_into(src_ptr, dst_ptr, ptype,
                                       src_h, src_w, dst_h, dst_w, channels, opts);
    }
    return out;
}

nb::object spline_filter_py(
    nb::handle image,
    int order,
    nb::handle output,
    const std::string& mode) {
    if (order < 0 || order > 5) {
        throw nb::value_error("spline order must be between 0 and 5");
    }
    const auto border = parse_gaussian_border(mode);
    auto src = b::as_c_array<double>(checked_array(image));
    const auto shape = dimensions(src);
    const auto sizes = size_shape(src);
    auto out_f64 = b::alloc_c_array<double>(shape);
    if (src.size() > 0) {
        const double* in_ptr = src.data();
        double* out_ptr = out_f64.mutable_data();
        {
            b::optional_gil_release release(src.size() >= 4096);
            slimcv::spline_filter_into(in_ptr, out_ptr, sizes, order, border);
        }
    }
    return write_or_cast_output(out_f64, output, shape);
}

nb::object uniform_filter_py(
    nb::handle image,
    nb::handle size,
    nb::handle output,
    const std::string& mode,
    double cval) {
    auto arr = native_contiguous(image);
    const auto ndim = static_cast<std::size_t>(arr.ndim());
    const auto shape = dimensions(arr);
    const auto sizes_vec = size_shape(arr);

    std::vector<std::size_t> windows(ndim, 3);
    if (is_scalar_int(size)) {
        const auto w = parse_index(size);
        if (w <= 0) {
            throw nb::value_error("uniform_filter size must be positive");
        }
        std::fill(windows.begin(), windows.end(), static_cast<std::size_t>(w));
    } else {
        auto seq = b::snapshot_sequence_tuple(size, "size must be an integer or sequence of integers");
        if (seq.size() != ndim) {
            throw nb::value_error("size sequence length must match image dimensions");
        }
        for (std::size_t d = 0; d < ndim; ++d) {
            const auto w = parse_index(seq[d]);
            if (w <= 0) {
                throw nb::value_error("uniform_filter size entries must be positive");
            }
            windows[d] = static_cast<std::size_t>(w);
        }
    }

    const auto border = parse_gaussian_border(mode);
    std::vector<slimcv::GaussianBorder> modes(ndim, border);

    bool use_f32 = (arr.dtype().num() == NPY_FLOAT);
    if (!output.is_none()) {
        if (PyArray_Check(output.ptr())) {
            auto target = b::validate_out_array(output, shape, NPY_NOTYPE);
            use_f32 = use_f32 && (target.dtype().num() == NPY_FLOAT);
        } else {
            auto np = nb::module_::import_("numpy");
            auto dt = nb::cast<b::dtype>(np.attr("dtype")(output));
            use_f32 = use_f32 && (dt.num() == NPY_FLOAT);
        }
    }

    b::array typed_in = use_f32 ? arr : b::array(b::as_c_array<double>(arr));
    b::array result = use_f32 ? b::array(b::alloc_c_array<float>(shape))
                              : b::array(b::alloc_c_array<double>(shape));
    const auto ptype = use_f32 ? slimcv::PixelType::float32 : slimcv::PixelType::float64;
    if (typed_in.size() > 0) {
        const void* in_ptr = typed_in.data();
        void* out_ptr = result.mutable_data();
        {
            b::optional_gil_release release(typed_in.size() >= 4096);
            slimcv::uniform_filter_into(in_ptr, out_ptr, ptype, sizes_vec, windows, modes, cval);
        }
    }
    return write_or_cast_output(result, output, shape);
}

nb::object apply_lut_3d_py(nb::handle image, nb::handle lut) {
    auto arr = native_contiguous(image);
    if (arr.ndim() < 1 || arr.shape(arr.ndim() - 1) != 3) {
        throw nb::value_error("apply_lut_3d requires an RGB image with trailing axis size 3");
    }
    auto lut_arr = b::as_c_array<float>(checked_array(lut));
    if (lut_arr.ndim() != 4) {
        throw nb::value_error("lut must be a 4D array with shape (B, G, R, out_channels)");
    }
    const auto size_b = static_cast<std::size_t>(lut_arr.shape(0));
    const auto size_g = static_cast<std::size_t>(lut_arr.shape(1));
    const auto size_r = static_cast<std::size_t>(lut_arr.shape(2));
    const auto out_ch = static_cast<std::size_t>(lut_arr.shape(3));
    if (size_b < 2 || size_g < 2 || size_r < 2 || (out_ch != 3 && out_ch != 4)) {
        throw nb::value_error("lut axes must be >= 2 and output channels must be 3 or 4");
    }

    const int tnum = arr.dtype().num();
    slimcv::PixelType ptype;
    if (tnum == NPY_UINT8) {
        ptype = slimcv::PixelType::uint8;
    } else if (tnum == NPY_FLOAT) {
        ptype = slimcv::PixelType::float32;
    } else if (tnum == NPY_DOUBLE) {
        ptype = slimcv::PixelType::float64;
    } else if (arr.dtype().kind() == 'f') {
        arr = b::as_c_array<double>(arr);
        ptype = slimcv::PixelType::float64;
    } else {
        throw nb::type_error("apply_lut_3d requires uint8, float32, or float64 RGB image");
    }

    Shape out_shape = dimensions(arr);
    out_shape.back() = static_cast<Py_ssize_t>(out_ch);
    auto out = b::empty_c_array(arr.dtype(), out_shape.data(), static_cast<int>(out_shape.size()));
    const std::size_t pixels = static_cast<std::size_t>(arr.size()) / 3;
    if (pixels > 0) {
        const void* src_ptr = arr.data();
        void* dst_ptr = out.mutable_data();
        const float* lut_ptr = lut_arr.data();
        {
            b::optional_gil_release release(pixels >= 4096);
            slimcv::apply_lut_3d_into(src_ptr, dst_ptr, ptype, pixels, out_ch,
                                      size_r, size_g, size_b, lut_ptr);
        }
    }
    return out;
}

nb::object alpha_composite_py(nb::handle dst_handle, nb::handle src_handle) {
    auto dst = native_contiguous(dst_handle);
    auto src = native_contiguous(src_handle);
    if (!b::shapes_equal(dst, src) || dst.ndim() < 1 || dst.shape(dst.ndim() - 1) != 4) {
        throw nb::value_error("alpha_composite requires matching RGBA arrays with trailing axis size 4");
    }
    const int dnum = dst.dtype().num();
    const int snum = src.dtype().num();
    slimcv::PixelType ptype;
    if (dnum == NPY_UINT8 && snum == NPY_UINT8) {
        ptype = slimcv::PixelType::uint8;
    } else if (dnum == NPY_FLOAT && snum == NPY_FLOAT) {
        ptype = slimcv::PixelType::float32;
    } else if (dst.dtype().kind() == 'f' && src.dtype().kind() == 'f') {
        dst = b::as_c_array<double>(dst);
        src = b::as_c_array<double>(src);
        ptype = slimcv::PixelType::float64;
    } else {
        throw nb::type_error("alpha_composite requires matching uint8 or floating RGBA images");
    }

    const auto shape = dimensions(dst);
    auto out = b::empty_c_array(dst.dtype(), shape.data(), static_cast<int>(shape.size()));
    const std::size_t pixels = static_cast<std::size_t>(dst.size()) / 4;
    if (pixels > 0) {
        const void* d_ptr = dst.data();
        const void* s_ptr = src.data();
        void* o_ptr = out.mutable_data();
        {
            b::optional_gil_release release(pixels >= 4096);
            slimcv::alpha_composite_into(d_ptr, s_ptr, o_ptr, ptype, pixels);
        }
    }
    return out;
}

nb::object orient_2d_py(nb::handle image, nb::handle op_handle) {
    auto arr = native_contiguous(image);
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error("orient_2d requires a 2D or 3D (H, W, C) image");
    }
    if (b::has_object(arr.dtype())) {
        throw nb::type_error("orient_2d does not support object dtypes");
    }
    const auto op = parse_dihedral_op(op_handle);
    const std::size_t height = static_cast<std::size_t>(arr.shape(0));
    const std::size_t width = static_cast<std::size_t>(arr.shape(1));
    const std::size_t channels = (arr.ndim() == 3) ? static_cast<std::size_t>(arr.shape(2)) : 1;
    const std::size_t pixel_bytes = channels * static_cast<std::size_t>(arr.itemsize());
    const bool swapped = static_cast<int>(op) >= 5;
    Shape out_shape = dimensions(arr);
    if (swapped) {
        std::swap(out_shape[0], out_shape[1]);
    }
    auto out = b::empty_c_array(arr.dtype(), out_shape.data(), static_cast<int>(out_shape.size()));
    if (height > 0 && width > 0 && pixel_bytes > 0) {
        const void* src_ptr = arr.data();
        void* dst_ptr = out.mutable_data();
        {
            b::optional_gil_release release(height * width * pixel_bytes >= 65536);
            slimcv::orient_2d_into(src_ptr, dst_ptr, height, width, pixel_bytes, op);
        }
    }
    return out;
}

nb::dict band_stats_py(nb::handle image, nb::handle mask, nb::handle channel_axis, nb::handle unset) {
    auto arr = native_contiguous(image);
    const auto ndim = arr.ndim();
    std::optional<Py_ssize_t> axis_opt;
    if (channel_axis.is(unset)) {
        if (ndim >= 3) {
            axis_opt = ndim - 1;
        }
    } else if (!channel_axis.is_none()) {
        axis_opt = b::normalize_axis(parse_index(channel_axis), ndim);
    }

    if (axis_opt && *axis_opt != ndim - 1) {
        arr = native_contiguous(arr.attr("moveaxis")(*axis_opt, -1));
    }

    const std::size_t channels = axis_opt ? static_cast<std::size_t>(arr.shape(ndim - 1)) : 1;
    if (channels == 0) {
        throw nb::value_error("band_stats requires positive channel count");
    }
    const std::size_t pixels = static_cast<std::size_t>(arr.size()) / channels;

    b::array mask_arr;
    const std::uint8_t* mask_ptr = nullptr;
    if (!mask.is_none()) {
        auto raw_mask = checked_array(mask);
        Shape expected_spatial;
        if (axis_opt) {
            for (Py_ssize_t d = 0; d < ndim - 1; ++d) {
                expected_spatial.push_back(arr.shape(d));
            }
        } else {
            expected_spatial = dimensions(arr);
        }
        if (dimensions(raw_mask) != expected_spatial) {
            throw nb::value_error("band_stats mask shape must match image spatial dimensions");
        }
        if (raw_mask.dtype().kind() == 'b' || raw_mask.dtype().num() == NPY_UINT8) {
            mask_arr = native_contiguous(raw_mask);
        } else {
            auto np = nb::module_::import_("numpy");
            mask_arr = b::as_c_array<std::uint8_t>(np.attr("not_equal")(raw_mask, 0));
        }
        mask_ptr = static_cast<const std::uint8_t*>(mask_arr.data());
    }

    const int tnum = arr.dtype().num();
    slimcv::PixelType ptype;
    if (tnum == NPY_UINT8) ptype = slimcv::PixelType::uint8;
    else if (tnum == NPY_UINT16) ptype = slimcv::PixelType::uint16;
    else if (tnum == NPY_INT32) ptype = slimcv::PixelType::int32;
    else if (tnum == NPY_FLOAT) ptype = slimcv::PixelType::float32;
    else if (tnum == NPY_DOUBLE) ptype = slimcv::PixelType::float64;
    else {
        arr = b::as_c_array<double>(arr);
        ptype = slimcv::PixelType::float64;
    }

    std::vector<slimcv::BandStats> stats(channels);
    const void* img_ptr = arr.data();
    {
        b::optional_gil_release release(pixels * channels >= 4096);
        slimcv::band_stats(img_ptr, mask_ptr, ptype, pixels, channels, stats.data());
    }

    nb::list counts, mins, maxs, sums, sum2s, means, vars, stddevs, rmss;
    for (const auto& s : stats) {
        counts.append(s.count);
        mins.append(s.min_val);
        maxs.append(s.max_val);
        sums.append(s.sum);
        sum2s.append(s.sum2);
        means.append(s.mean());
        vars.append(s.var());
        stddevs.append(s.stddev());
        rmss.append(s.rms());
    }
    nb::dict out;
    out["count"] = counts;
    out["min"] = mins;
    out["max"] = maxs;
    out["sum"] = sums;
    out["sum2"] = sum2s;
    out["mean"] = means;
    out["var"] = vars;
    out["stddev"] = stddevs;
    out["rms"] = rmss;
    return out;
}

nb::object morphological_gradient_py(
    const nb::module_& sub,
    nb::handle image,
    nb::handle footprint,
    nb::handle out,
    const std::string& mode,
    double cval) {
    auto dilated = run_morph_op(sub, image, footprint, slimcv::MorphologyOp::dilation, mode, cval);
    auto eroded = run_morph_op(sub, image, footprint, slimcv::MorphologyOp::erosion, mode, cval);
    const auto shape = dimensions(dilated);
    if (dilated.dtype().num() == NPY_HALF) {
        auto diff = nb::steal<nb::object>(PyNumber_Subtract(dilated.ptr(), eroded.ptr()));
        if (!diff.is_valid()) throw nb::python_error();
        return write_or_cast_output(b::as_array(diff), out, shape);
    }
    auto result = b::empty_c_array(dilated.dtype(), shape.data(), static_cast<int>(shape.size()));
    const std::size_t n = static_cast<std::size_t>(dilated.size());
    if (n > 0) {
        const auto ptype = b::pixel_type(dilated.dtype());
        const void* dp = dilated.data();
        const void* ep = eroded.data();
        void* rp = result.mutable_data();
        nb::gil_scoped_release release;
        switch (ptype) {
            case slimcv::PixelType::boolean:
                subtract_buffers(static_cast<const bool*>(dp), static_cast<const bool*>(ep), static_cast<bool*>(rp), n);
                break;
            case slimcv::PixelType::uint8:
                subtract_buffers(static_cast<const std::uint8_t*>(dp), static_cast<const std::uint8_t*>(ep), static_cast<std::uint8_t*>(rp), n);
                break;
            case slimcv::PixelType::int8:
                subtract_buffers(static_cast<const std::int8_t*>(dp), static_cast<const std::int8_t*>(ep), static_cast<std::int8_t*>(rp), n);
                break;
            case slimcv::PixelType::uint16:
                subtract_buffers(static_cast<const std::uint16_t*>(dp), static_cast<const std::uint16_t*>(ep), static_cast<std::uint16_t*>(rp), n);
                break;
            case slimcv::PixelType::int16:
                subtract_buffers(static_cast<const std::int16_t*>(dp), static_cast<const std::int16_t*>(ep), static_cast<std::int16_t*>(rp), n);
                break;
            case slimcv::PixelType::uint32:
                subtract_buffers(static_cast<const std::uint32_t*>(dp), static_cast<const std::uint32_t*>(ep), static_cast<std::uint32_t*>(rp), n);
                break;
            case slimcv::PixelType::int32:
                subtract_buffers(static_cast<const std::int32_t*>(dp), static_cast<const std::int32_t*>(ep), static_cast<std::int32_t*>(rp), n);
                break;
            case slimcv::PixelType::uint64:
                subtract_buffers(static_cast<const std::uint64_t*>(dp), static_cast<const std::uint64_t*>(ep), static_cast<std::uint64_t*>(rp), n);
                break;
            case slimcv::PixelType::int64:
                subtract_buffers(static_cast<const std::int64_t*>(dp), static_cast<const std::int64_t*>(ep), static_cast<std::int64_t*>(rp), n);
                break;
            case slimcv::PixelType::float32:
                subtract_buffers(static_cast<const float*>(dp), static_cast<const float*>(ep), static_cast<float*>(rp), n);
                break;
            case slimcv::PixelType::float64:
                subtract_buffers(static_cast<const double*>(dp), static_cast<const double*>(ep), static_cast<double*>(rp), n);
                break;
        }
    }
    return write_or_cast_output(result, out, shape);
}

nb::object binary_fill_holes_py(nb::handle image, nb::handle structure, nb::handle output) {
    auto arr = b::as_c_array<bool>(checked_array(image));
    const auto shape = dimensions(arr);
    if (arr.ndim() == 0 || arr.size() == 0) {
        auto copy = b::copy_array(arr);
        return write_or_cast_output(copy, output, shape);
    }
    const auto sizes = size_shape(arr);
    const std::size_t ndim = sizes.size();
    PreparedReconFootprint fp = structure.is_none()
        ? make_cross_footprint(ndim)
        : prepare_recon_footprint(structure, ndim, true);

    std::vector<std::size_t> pad_before(ndim);
    std::vector<std::size_t> pad_shape(ndim);
    std::size_t pad_total = 1;
    for (std::size_t d = 0; d < ndim; ++d) {
        const std::size_t pb = std::max<std::size_t>(1, fp.offset[d]);
        const std::size_t pa = std::max<std::size_t>(1, fp.shape[d] - 1 - fp.offset[d]);
        pad_before[d] = pb;
        pad_shape[d] = sizes[d] + pb + pa;
        pad_total *= pad_shape[d];
    }

    std::vector<std::uint8_t> seed_pad(pad_total, 0);
    std::vector<std::uint8_t> mask_pad(pad_total, 0);
    const auto in_strides = c_elem_strides(sizes);
    const auto pad_strides = c_elem_strides(pad_shape);
    const auto* src_bytes = reinterpret_cast<const std::uint8_t*>(arr.data());
    const std::size_t width = sizes.back();
    const std::size_t rows = static_cast<std::size_t>(arr.size()) / width;
    for (std::size_t r = 0; r < rows; ++r) {
        std::size_t rem = r * width;
        std::size_t p_idx = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t coord = rem / in_strides[d];
            rem %= in_strides[d];
            p_idx += (coord + pad_before[d]) * pad_strides[d];
        }
        std::memset(seed_pad.data() + p_idx, 1, width);
        for (std::size_t c = 0; c < width; ++c) {
            mask_pad[p_idx + c] = src_bytes[r * width + c] ? 1 : 0;
        }
    }

    auto recon = run_reconstruction_dense(
        seed_pad.data(), slimcv::PixelType::boolean, seed_pad.size(),
        mask_pad.data(), slimcv::PixelType::boolean, mask_pad.size(),
        pad_shape, std::move(fp), slimcv::ReconstructionMethod::erosion);

    auto out = b::alloc_c_array<bool>(shape);
    const double* recon_ptr = static_cast<const double*>(recon.data());
    auto* out_ptr = reinterpret_cast<std::uint8_t*>(out.mutable_data());
    for (std::size_t r = 0; r < rows; ++r) {
        std::size_t rem = r * width;
        std::size_t p_idx = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t coord = rem / in_strides[d];
            rem %= in_strides[d];
            p_idx += (coord + pad_before[d]) * pad_strides[d];
        }
        for (std::size_t c = 0; c < width; ++c) {
            out_ptr[r * width + c] = (recon_ptr[p_idx + c] != 0.0) ? 1 : 0;
        }
    }
    return write_or_cast_output(out, output, shape);
}

nb::object impose_minima_py(nb::handle image, nb::handle markers, nb::handle footprint) {
    auto img = b::as_c_array<double>(checked_array(image));
    auto mrk = b::as_c_array<bool>(checked_array(markers));
    if (!b::shapes_equal(img, mrk)) {
        throw nb::value_error("image and markers must have the same shape");
    }
    if (!img.size()) {
        throw nb::value_error("impose_minima requires a nonempty image");
    }
    const auto sizes = size_shape(img);
    auto fp = prepare_recon_footprint(footprint, sizes.size(), false);
    const std::size_t n = static_cast<std::size_t>(img.size());
    const double* img_ptr = img.data();
    const auto* mrk_ptr = reinterpret_cast<const std::uint8_t*>(mrk.data());

    double lo = img_ptr[0];
    double hi = img_ptr[0];
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(img_ptr[i])) {
            throw nb::value_error("impose_minima requires finite image values");
        }
        lo = std::min(lo, img_ptr[i]);
        hi = std::max(hi, img_ptr[i]);
    }
    const double delta = (hi > lo) ? (hi - lo) : (std::abs(lo) > 0.0 ? std::abs(lo) : 1.0);
    const double marker_val = lo - delta;
    const double non_marker_val = hi + delta;
    if (!std::isfinite(marker_val) || !std::isfinite(non_marker_val)) {
        throw std::overflow_error("impose_minima range overflows float64");
    }

    std::vector<double> seed(n);
    std::vector<double> mask(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (mrk_ptr[i]) {
            seed[i] = marker_val;
            mask[i] = marker_val;
        } else {
            seed[i] = non_marker_val;
            mask[i] = img_ptr[i];
        }
    }
    return run_reconstruction_dense(
        seed.data(), slimcv::PixelType::float64, n * sizeof(double),
        mask.data(), slimcv::PixelType::float64, n * sizeof(double),
        sizes, std::move(fp), slimcv::ReconstructionMethod::erosion);
}

nb::object morph_by_reconstruction(
    const nb::module_& sub,
    nb::handle image,
    nb::handle footprint,
    const std::string& mode,
    double cval,
    nb::handle recon_footprint,
    bool closing) {
    auto arr = native_contiguous(image);
    if (arr.ndim() == 0) {
        throw nb::value_error("reconstruction morphology requires a non-scalar image");
    }
    if (!arr.size()) {
        const auto shape = dimensions(arr);
        return (arr.dtype().num() == NPY_FLOAT)
            ? nb::object(b::alloc_c_array<float>(shape))
            : nb::object(b::alloc_c_array<double>(shape));
    }
    const auto op = closing ? slimcv::MorphologyOp::dilation : slimcv::MorphologyOp::erosion;
    const auto method = closing ? slimcv::ReconstructionMethod::erosion : slimcv::ReconstructionMethod::dilation;
    auto marker = run_morph_op(sub, arr, footprint, op, mode, cval);
    const auto sizes = size_shape(arr);
    auto fp = prepare_recon_footprint(recon_footprint, sizes.size(), false);
    if (arr.dtype().num() == NPY_HALF) {
        auto f64_marker = b::as_c_array<double>(marker);
        auto f64_mask = b::as_c_array<double>(arr);
        return run_reconstruction_dense(
            f64_marker.data(), slimcv::PixelType::float64, static_cast<std::size_t>(f64_marker.nbytes()),
            f64_mask.data(), slimcv::PixelType::float64, static_cast<std::size_t>(f64_mask.nbytes()),
            sizes, std::move(fp), method);
    }
    const auto m_pt = b::pixel_type(marker.dtype());
    const auto i_pt = b::pixel_type(arr.dtype());
    return run_reconstruction_dense(
        marker.data(), m_pt, static_cast<std::size_t>(marker.nbytes()),
        arr.data(), i_pt, static_cast<std::size_t>(arr.nbytes()),
        sizes, std::move(fp), method);
}

nb::object h_dome_py(nb::handle image, double h, nb::handle footprint) {
    if (!std::isfinite(h) || h < 0.0) {
        throw nb::value_error("h_dome requires a finite nonnegative height h");
    }
    auto arr = native_contiguous(image);
    const auto shape = dimensions(arr);
    const bool use_f32 = (arr.dtype().num() == NPY_FLOAT);
    if (!arr.size()) {
        return use_f32 ? nb::object(b::alloc_c_array<float>(shape))
                       : nb::object(b::alloc_c_array<double>(shape));
    }
    if (h == 0.0) {
        if (use_f32) {
            auto z = b::alloc_c_array<float>(shape);
            std::fill_n(z.mutable_data(), z.size(), 0.0f);
            return z;
        }
        auto z = b::alloc_c_array<double>(shape);
        std::fill_n(z.mutable_data(), z.size(), 0.0);
        return z;
    }
    const auto sizes = size_shape(arr);
    auto fp = prepare_recon_footprint(footprint, sizes.size(), false);

    if (use_f32) {
        auto f32 = b::as_c_array<float>(arr);
        const std::size_t n = static_cast<std::size_t>(f32.size());
        const float hf = static_cast<float>(h);
        std::vector<float> seed(n);
        const float* in_ptr = f32.data();
        for (std::size_t i = 0; i < n; ++i) {
            seed[i] = in_ptr[i] - hf;
        }
        auto recon = run_reconstruction_dense(
            seed.data(), slimcv::PixelType::float32, n * sizeof(float),
            in_ptr, slimcv::PixelType::float32, n * sizeof(float),
            sizes, std::move(fp), slimcv::ReconstructionMethod::dilation);
        auto out = b::alloc_c_array<float>(shape);
        const float* rp = static_cast<const float*>(recon.data());
        float* op = out.mutable_data();
        for (std::size_t i = 0; i < n; ++i) {
            op[i] = in_ptr[i] - rp[i];
        }
        return out;
    }

    auto f64 = b::as_c_array<double>(arr);
    const std::size_t n = static_cast<std::size_t>(f64.size());
    std::vector<double> seed(n);
    const double* in_ptr = f64.data();
    for (std::size_t i = 0; i < n; ++i) {
        seed[i] = in_ptr[i] - h;
    }
    auto recon = run_reconstruction_dense(
        seed.data(), slimcv::PixelType::float64, n * sizeof(double),
        in_ptr, slimcv::PixelType::float64, n * sizeof(double),
        sizes, std::move(fp), slimcv::ReconstructionMethod::dilation);
    auto out = b::alloc_c_array<double>(shape);
    const double* rp = static_cast<const double*>(recon.data());
    double* op = out.mutable_data();
    for (std::size_t i = 0; i < n; ++i) {
        op[i] = in_ptr[i] - rp[i];
    }
    return out;
}

} // namespace

void bind_exposed_transform(nanobind::module_& sub, nanobind::list& names) {
    sub.def("windowed_resample", &windowed_resample_py,
            "image"_a, "output_shape"_a, "method"_a = "lanczos",
            nb::kw_only(), "reducing_gap"_a = 0.0, "premultiply_alpha"_a = true, "crop"_a = nb::none());
    names.append("windowed_resample");

    sub.def("spline_filter", &spline_filter_py,
            "image"_a, "order"_a = 3, "output"_a = nb::none(), "mode"_a = "mirror");
    names.append("spline_filter");
}

void bind_exposed_filters(nanobind::module_& sub, nanobind::list& names) {
    sub.def("uniform_filter", &uniform_filter_py,
            "image"_a, "size"_a = 3, "output"_a = nb::none(), "mode"_a = "reflect", "cval"_a = 0.0);
    names.append("uniform_filter");
}

void bind_exposed_color(nanobind::module_& sub, nanobind::list& names) {
    sub.def("apply_lut_3d", &apply_lut_3d_py, "image"_a, "lut"_a);
    names.append("apply_lut_3d");
}

void bind_exposed_util(nanobind::module_& sub, nanobind::list& names) {
    sub.def("alpha_composite", &alpha_composite_py, "dst"_a, "src"_a);
    names.append("alpha_composite");

    sub.def("orient_2d", &orient_2d_py, "image"_a, "op"_a);
    names.append("orient_2d");

    auto unset = nb::steal<nb::object>(PyObject_CallNoArgs(reinterpret_cast<PyObject*>(&PyBaseObject_Type)));
    sub.def("band_stats",
            [unset](nb::handle image, nb::handle mask, nb::handle channel_axis) {
                return band_stats_py(image, mask, channel_axis, unset);
            },
            "image"_a, "mask"_a = nb::none(), nb::kw_only(), nb::arg("channel_axis").sig("None") = unset);
    names.append("band_stats");
}

void bind_exposed_morphology(nanobind::module_& sub, nanobind::list& names) {
    sub.def("morphological_gradient",
            [sub](nb::handle image, nb::handle footprint, nb::handle out, const std::string& mode, double cval) {
                return morphological_gradient_py(sub, image, footprint, out, mode, cval);
            },
            "image"_a, "footprint"_a = nb::none(), "out"_a = nb::none(),
            nb::kw_only(), "mode"_a = "reflect", "cval"_a = 0.0);
    names.append("morphological_gradient");

    sub.def("binary_fill_holes", &binary_fill_holes_py,
            "image"_a, "structure"_a = nb::none(), "output"_a = nb::none());
    names.append("binary_fill_holes");

    sub.def("impose_minima", &impose_minima_py,
            "image"_a, "markers"_a, "footprint"_a = nb::none());
    names.append("impose_minima");

    sub.def("opening_by_reconstruction",
            [sub](nb::handle image, nb::handle footprint, const std::string& mode, double cval, nb::handle recon_fp) {
                return morph_by_reconstruction(sub, image, footprint, mode, cval, recon_fp, false);
            },
            "image"_a, "footprint"_a = nb::none(), nb::kw_only(),
            "mode"_a = "reflect", "cval"_a = 0.0, "reconstruction_footprint"_a = nb::none());
    names.append("opening_by_reconstruction");

    sub.def("closing_by_reconstruction",
            [sub](nb::handle image, nb::handle footprint, const std::string& mode, double cval, nb::handle recon_fp) {
                return morph_by_reconstruction(sub, image, footprint, mode, cval, recon_fp, true);
            },
            "image"_a, "footprint"_a = nb::none(), nb::kw_only(),
            "mode"_a = "reflect", "cval"_a = 0.0, "reconstruction_footprint"_a = nb::none());
    names.append("closing_by_reconstruction");

    sub.def("h_dome", &h_dome_py,
            "image"_a, "h"_a, "footprint"_a = nb::none());
    names.append("h_dome");
}
