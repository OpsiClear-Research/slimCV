#include "bind_api_common.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <cmath>
#include <cstdio>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;
using nb::object;
using b::array;

namespace slimcv::api {
array image_array(nb::handle);
array contiguous(const array&, int);
}

namespace {
using slimcv::api::image_array;
using slimcv::api::contiguous;

constexpr const char* names[] = {
    "minimum", "maximum", "mean", "sum", "pop", "gradient", "median", "modal",
    "entropy", "autolevel", "equalize", "enhance_contrast", "threshold",
    "geometric_mean", "noise_filter", "subtract_mean", "windowed_histogram",
    "autolevel_percentile", "enhance_contrast_percentile", "gradient_percentile",
    "mean_percentile", "pop_percentile", "subtract_mean_percentile", "threshold_percentile",
    "sum_percentile", "percentile", "mean_bilateral", "pop_bilateral", "sum_bilateral",
    "otsu", "majority"
};

void warn(const std::string& message) {
    if (PyErr_WarnEx(PyExc_UserWarning, message.c_str(), 1)) throw nb::python_error();
}

array ubyte(const array& image, const nb::module_& core, const nb::module_& np) {
    auto dt = image.dtype();
    if (dt.num() == NPY_UINT8) return image;
    if (dt.kind() == 'f') {
        if (nb::cast<double>(image.attr("min")()) < -1 || nb::cast<double>(image.attr("max")()) > 1)
            throw nb::value_error("Images of type float must be between -1 and 1.");
        b::check_array_storage_with_buffers(image);
        auto work = np.attr("multiply")(image, 255, "dtype"_a = dt.attr("type"));
        np.attr("rint")(work, "out"_a = work);
        np.attr("clip")(work, 0, 255, "out"_a = work);
        return b::as_array(work.attr("astype")("uint8"));
    }
    if (dt.kind() != 'i' && dt.kind() != 'u' && dt.kind() != 'b')
        throw nb::value_error(("Cannot convert from " + nb::cast<std::string>(nb::str(dt)) + " to uint8.").c_str());
    auto result = core.attr("rank_convert")(image);
    if (!nb::cast<bool>(result[1])) return b::as_array(result[0]);
    warn(nb::cast<std::string>(nb::str("Downcasting {} to uint8 without scaling because max value {} fits in uint8")
                              .format(dt, result[2])));
    // A warning hook can mutate the source. The downcast decision is already made.
    b::check_array_storage_with_buffers(image);
    auto converted = image.attr("astype")(np.attr("dtype")(dt.kind() == 'i' ? "i2" : "u1"));
    if (dt.kind() == 'i') converted = np.attr("maximum")(converted, 0).attr("astype")("uint8");
    return b::as_array(converted);
}

object apply_rank(int op, object source, object footprint, object out, object mask,
                  object sx, object sy, object sz, object lower, object upper, object depth) {
    auto core = nb::module_::import_("slimcv._core");
    auto np = nb::module_::import_("numpy");
    auto a = image_array(source);
    int n = int(a.ndim());
    if (!a.size()) throw nb::value_error("The parameter `image` cannot be an empty array");
    if (op >= 16 && op <= 28 && n != 2)
        throw nb::value_error("The parameter `image` must be a 2-dimensional array");
    if (n != 2 && n != 3)
        throw nb::value_error(("`image` must have 2 or 3 dimensions, got " + std::to_string(n) + ".").c_str());
    if (op == 16 && depth.is_none()) depth = nb::int_(a.attr("max")()) + nb::int_(1);
    if (n == 2 && a.dtype().num() == NPY_BOOL) throw nb::value_error("dtype cannot be bool.");
    if (a.dtype().num() != NPY_UINT8 && (a.dtype().num() != NPY_UINT16 || !b::is_native_byteorder(a.dtype()))) {
        warn(nb::cast<std::string>(nb::str("Possible precision loss converting image of type {} to uint8 as required "
             "by rank filters. Convert manually using skimage.util.img_as_ubyte to silence this warning.").format(a.dtype())));
        a = ubyte(image_array(source), core, np);
    }
    if (op == 6 && footprint.is_none()) footprint = np.attr("ones")(std::vector<int>(n, 3), "bool");
    if (!PyArray_Check(footprint.ptr()) && (nb::isinstance<nb::list>(footprint) || nb::isinstance<nb::tuple>(footprint)))
        throw nb::value_error("footprint sequences are not currently supported by rank filters");
    auto fp = image_array(footprint);
    if (fp.ndim() != a.ndim()) throw nb::value_error("Image dimensions and neighborhood dimensionsdo not match");
    nb::list shifts;
    shifts.append(sx); shifts.append(sy);
    if (n == 3) shifts.append(sz);
    if (op == 14) fp = b::as_array(core.attr("rank_noise_footprint")(fp, shifts));
    auto positive = contiguous(b::as_array(np.attr("greater")(fp, 0)), NPY_UINT8);
    a = contiguous(a, a.dtype().num());
    if (!mask.is_none()) mask = contiguous(ubyte(image_array(mask), core, np), NPY_UINT8);
    if (a.is(out)) {
        PyErr_SetString(PyExc_NotImplementedError, "Cannot perform rank operation in place.");
        throw nb::python_error();
    }
    auto out_shape = nb::cast<std::vector<Py_ssize_t>>(a.attr("shape"));
    if (out.is_none()) {
        out_shape.push_back(op == 16 ? nb::cast<Py_ssize_t>(depth) : 1);
        out = np.attr("empty")(out_shape, (op == 8 || op == 16) ? b::dtype::of<double>() : a.dtype());
    } else {
        auto target = b::as_array(out);
        if (!PyArray_Check(out.ptr())) throw nb::type_error("out must be a numpy.ndarray");
        b::check_array_storage_with_buffers(target);
        if (target.ndim() == n) out = out[nb::make_tuple(nb::ellipsis(), nb::none())];
    }
    auto dest = b::as_array(out);
    char kind = dest.dtype().kind();
    if (dest.ndim() != n + 1 || !((kind == 'u' && dest.itemsize() <= 2) || kind == 'b' ||
                                  (kind == 'f' && (dest.itemsize() == 4 || dest.itemsize() == 8))))
        throw nb::type_error("Function call with ambiguous argument types");
    int bins = a.dtype().num() == NPY_UINT8 ? 256 : nb::cast<int>(core.attr("rank_bins")(a));
    if (bins > 1024) {
        char message[160];
        std::snprintf(message, sizeof(message), "Bad rank filter performance is expected due to a large number of bins "
                      "(%d), equivalent to an approximate bitdepth of %.1f.", bins, std::log2(bins));
        warn(message);
    }
    for (int i = 0; i < n; ++i) {
        if (PyBool_Check(shifts[i].ptr()) || PyArray_IsScalar(shifts[i].ptr(), Bool))
            warn(std::string(n == 2 ? "Paramter" : "Parameter") + " `shift_" + char('x' + i) +
                 "` is boolean and will be interpreted as int. This is not officially supported, use int instead.");
    }
    if (op < 13) core.attr("rank_run")(a, positive, mask, out, shifts, bins, op);
    else if (op < 16) core.attr("rank_statistics_run")(a, positive, mask, out, shifts, bins, op);
    else if (op == 16) {
        core.attr("rank_windowed_histogram_run")(a, positive, mask, out, shifts, bins);
        return out;
    } else if (op <= 25) core.attr("rank_percentile_run")(a, positive, mask, out, shifts, bins, op, lower, upper);
    else if (op <= 28) core.attr("rank_bilateral_run")(a, positive, mask, out, shifts, bins, op, lower, upper);
    else core.attr("rank_decisions_run")(a, positive, mask, out, shifts, bins, op);
    return out.attr("squeeze")(-1);
}
} // namespace

void bind_api_filters_rank(nb::module_& filters_mod) {
    auto rank = filters_mod.def_submodule("rank");
    auto generic = rank.def_submodule("generic");
    auto bilateral = rank.def_submodule("bilateral");
    nb::list all, generic_all, bilateral_all;
    for (int op = 0; op < int(std::size(names)); ++op) {
        auto name = names[op];
        auto basic = [op](object a, object f, object out, object mask, object x, object y, object z) {
            return apply_rank(op, a, f, out, mask, x, y, z, nb::none(), nb::none(), nb::none());
        };
        auto pair = [op](object a, object f, object out, object mask, object x, object y, object lo, object hi) {
            return apply_rank(op, a, f, out, mask, x, y, nb::int_(0), lo, hi, nb::none());
        };
        if (op == 6)
            rank.def(name, basic, "image"_a, "footprint"_a = nb::none(), "out"_a = nb::none(),
                     "mask"_a = nb::none(), "shift_x"_a = 0, "shift_y"_a = 0, "shift_z"_a = 0);
        else if (op == 30)
            rank.def(name, basic, "image"_a, "footprint"_a, nb::kw_only(), "out"_a = nb::none(),
                     "mask"_a = nb::none(), "shift_x"_a = 0, "shift_y"_a = 0, "shift_z"_a = 0);
        else if (op == 16)
            rank.def(name, [op](object a, object f, object out, object mask, object x, object y, object bins) {
                return apply_rank(op, a, f, out, mask, x, y, nb::int_(0), nb::none(), nb::none(), bins);
            }, "image"_a, "footprint"_a, "out"_a = nb::none(), "mask"_a = nb::none(),
               "shift_x"_a = 0, "shift_y"_a = 0, "n_bins"_a = nb::none());
        else if (op == 23 || op == 25)
            rank.def(name, [pair](object a, object f, object out, object mask, object x, object y, object p) {
                return pair(a, f, out, mask, x, y, p, nb::int_(1));
            }, "image"_a, "footprint"_a, "out"_a = nb::none(), "mask"_a = nb::none(),
               "shift_x"_a = 0, "shift_y"_a = 0, "p0"_a = 0);
        else if (op >= 17 && op <= 25)
            rank.def(name, pair, "image"_a, "footprint"_a, "out"_a = nb::none(), "mask"_a = nb::none(),
                     "shift_x"_a = 0, "shift_y"_a = 0, "p0"_a = 0, "p1"_a = 1);
        else if (op >= 26 && op <= 28)
            rank.def(name, pair, "image"_a, "footprint"_a, "out"_a = nb::none(), "mask"_a = nb::none(),
                     "shift_x"_a = 0, "shift_y"_a = 0, "s0"_a = 10, "s1"_a = 10);
        else
            rank.def(name, basic, "image"_a, "footprint"_a, "out"_a = nb::none(), "mask"_a = nb::none(),
                     "shift_x"_a = 0, "shift_y"_a = 0, "shift_z"_a = 0);
        all.append(name);
        if (op <= 16 || op >= 29) {
            generic.attr(name) = rank.attr(name);
            generic_all.append(name);
        } else if (op >= 26) {
            bilateral.attr(name) = rank.attr(name);
            bilateral_all.append(name);
        }
    }
    rank.attr("__all__") = all;
    generic.attr("__all__") = generic_all;
    bilateral.attr("__all__") = bilateral_all;
    for (auto mod : {rank, generic, bilateral}) mod.attr("__file__") = nb::none();
}
