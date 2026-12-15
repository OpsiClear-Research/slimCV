#include "bind_api_transform.hpp"

namespace transform_api {
namespace {
// CPython's builtin help and inspect readers use Argument Clinic text signatures.
PyObject* forward_call(PyObject* function, PyObject* const* args, Py_ssize_t count, PyObject* keywords) {
    return PyObject_Vectorcall(function, args, static_cast<size_t>(count), keywords);
}
void publish_signatures(nb::module_& module) {
#define ENTRY(name, args)                                                                                  \
    {#name, reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(forward_call)),                  \
     METH_FASTCALL | METH_KEYWORDS, #name args "\n--\n\n"}
    static PyMethodDef entries[] = {
        ENTRY(integral_image, "(image, *, dtype=None)"),
        ENTRY(integrate, "(ii, start, end)"),
        ENTRY(downscale_local_mean, "(image, factors, cval=0, clip=True)"),
        ENTRY(estimate_transform, "(ttype, src, dst, *args, **kwargs)"),
        ENTRY(frt2, "(a)"),
        ENTRY(ifrt2, "(a)"),
        ENTRY(hough_circle, "(image, radius, normalize=True, full_output=False)"),
        ENTRY(hough_circle_peaks, "(hspaces, radii, min_xdistance=1, min_ydistance=1, threshold=None, "
                                  "num_peaks=1e999, total_num_peaks=1e999, normalize=False)"),
        ENTRY(hough_ellipse, "(image, threshold=4, accuracy=1, min_size=4, max_size=None)"),
        ENTRY(hough_line, "(image, theta=None)"),
        ENTRY(hough_line_peaks,
              "(hspace, angles, dists, min_distance=9, min_angle=10, threshold=None, num_peaks=1e999)"),
        ENTRY(matrix_transform, "(coords, matrix)"),
        ENTRY(order_angles_golden_ratio, "(theta)"),
        ENTRY(probabilistic_hough_line,
              "(image, threshold=10, line_length=50, line_gap=10, theta=None, rng=None)"),
        ENTRY(pyramid_gaussian, "(image, max_layer=-1, downscale=2, sigma=None, order=1, mode='reflect', "
                                "cval=0, preserve_range=False, *, channel_axis=None)"),
        ENTRY(pyramid_laplacian, "(image, max_layer=-1, downscale=2, sigma=None, order=1, mode='reflect', "
                                 "cval=0, preserve_range=False, *, channel_axis=None)"),
        ENTRY(pyramid_reduce, "(image, downscale=2, sigma=None, order=1, mode='reflect', cval=0, "
                              "preserve_range=False, *, channel_axis=None)"),
        ENTRY(pyramid_expand, "(image, upscale=2, sigma=None, order=1, mode='reflect', cval=0, "
                              "preserve_range=False, *, channel_axis=None)"),
        ENTRY(resize, "(image, output_shape, order=None, mode='reflect', cval=0, clip=True, "
                      "preserve_range=False, anti_aliasing=None, anti_aliasing_sigma=None)"),
        ENTRY(rescale,
              "(image, scale, order=None, mode='reflect', cval=0, clip=True, preserve_range=False, "
              "anti_aliasing=None, anti_aliasing_sigma=None, *, channel_axis=None)"),
        ENTRY(resize_local_mean,
              "(image, output_shape, grid_mode=True, preserve_range=False, *, channel_axis=None)"),
        ENTRY(rotate, "(image, angle, resize=False, center=None, order=None, mode='constant', cval=0, "
                      "clip=True, preserve_range=False)"),
        ENTRY(swirl, "(image, center=None, strength=1, radius=100, rotation=0, output_shape=None, "
                     "order=None, mode='reflect', cval=0, clip=True, preserve_range=False)"),
        ENTRY(radon, "(image, theta=None, circle=True, *, preserve_range=False)"),
        ENTRY(iradon, "(radon_image, theta=None, output_size=None, filter_name='ramp', "
                      "interpolation='linear', circle=True, preserve_range=True)"),
        ENTRY(iradon_sart, "(radon_image, theta=None, image=None, projection_shifts=None, clip=None, "
                           "relaxation=0.15, dtype=None)"),
        ENTRY(warp, "(image, inverse_map, map_args=None, output_shape=None, order=None, mode='constant', "
                    "cval=0.0, clip=True, preserve_range=False)"),
        ENTRY(warp_coords, "(coord_map, shape, dtype=numpy.float64)"),
        ENTRY(warp_polar, "(image, center=None, *, radius=None, output_shape=None, scaling='linear', "
                          "channel_axis=None, **kwargs)"),
    };
#undef ENTRY
    auto inspect = nb::module_::import_("inspect");
    Obj parameter = inspect.attr("Parameter");
    auto signature = [&](std::initializer_list<const char*> positional,
                         std::initializer_list<const char*> keyword) {
        nb::list parameters;
        for (auto key : positional)
            parameters.append(
                parameter(key, parameter.attr("POSITIONAL_OR_KEYWORD"), "default"_a = nb::none()));
        for (auto key : keyword)
            parameters.append(parameter(key, parameter.attr("KEYWORD_ONLY"), "default"_a = nb::none()));
        return inspect.attr("Signature")(parameters);
    };
    for (const char* name : {"ProjectiveTransform", "FundamentalMatrixTransform"})
        module.attr(name).attr("__signature__") = signature({"matrix"}, {"dimensionality"});
    module.attr("EssentialMatrixTransform").attr("__signature__") =
        signature({}, {"rotation", "translation", "matrix", "dimensionality"});
    module.attr("AffineTransform").attr("__signature__") =
        signature({"matrix"}, {"scale", "shear", "rotation", "translation", "dimensionality"});
    module.attr("EuclideanTransform").attr("__signature__") =
        signature({"matrix"}, {"rotation", "translation", "dimensionality"});
    module.attr("SimilarityTransform").attr("__signature__") =
        signature({"matrix"}, {"scale", "rotation", "translation", "dimensionality"});
    module.attr("PolynomialTransform").attr("__signature__") = signature({"params"}, {"dimensionality"});
    for (const char* name : {"PiecewiseAffineTransform", "ThinPlateSplineTransform"})
        module.attr(name).attr("__signature__") = signature({}, {});
    Obj origin = module.attr("__name__");
    for (auto& entry : entries) {
        Obj fn = module.attr(entry.ml_name);
        PyObject* callable = PyCFunction_NewEx(&entry, fn.ptr(), origin.ptr());
        if (!callable)
            throw nb::python_error();
        module.attr(entry.ml_name) = nb::steal<Obj>(callable);
    }
    // Argument Clinic cannot encode a type object as a default. CPython's
    // callable staticmethod descriptor carries PEP 362 metadata and forwards
    // the call directly to the native function.
    Obj warp_coords = module.attr("warp_coords");
    auto descriptor = nb::steal<Obj>(PyStaticMethod_New(warp_coords.ptr()));
    if (!descriptor.is_valid())
        throw nb::python_error();
    nb::list parameters;
    for (auto key : {"coord_map", "shape"})
        parameters.append(parameter(key, parameter.attr("POSITIONAL_OR_KEYWORD")));
    parameters.append(parameter("dtype", parameter.attr("POSITIONAL_OR_KEYWORD"),
                                "default"_a = dtype::of<double>().attr("type")));
    descriptor.attr("__signature__") = inspect.attr("Signature")(parameters);
    module.attr("warp_coords") = descriptor;
}

Obj integral(Obj image, Obj requested) {
    auto a = as_array(image);
    if (!a.ndim()) {
        if (requested.is_none()) {
            Obj kind = image.attr("real").attr("dtype").attr("kind");
        }
        return image;
    }
    if (!strchr("biuf", a.dtype().kind()))
        throw nb::type_error("expected a real image");
    auto source = a.dtype();
    Obj target = requested;
    Obj descriptor;
    if (target.is_none() && !has_metadata(source)) {
        descriptor = source.kind() == 'f'   ? dtype::of<double>()
                     : source.kind() == 'u' ? dtype::of<uint64_t>()
                                            : dtype::of<int64_t>();
    } else {
        if (target.is_none() && source.kind() == 'f')
            target = dtype::of<double>();
        // Empty storage resolves tagged descriptors and native byte order.
        descriptor = array(source, 0).attr("cumsum")("dtype"_a = target).attr("dtype");
    }
    auto dt = nb::cast<dtype>(descriptor);
    if ((source.kind() == 'f' && dt.kind() != 'f') || (dt.num() == NPY_FLOAT && source.num() != NPY_FLOAT))
        throw nb::value_error("unsupported integral accumulation dtype");
    return require(core().attr("integral_image")(a, descriptor), "integral_image");
}

Obj integrate(Obj table, Obj start, Obj end) {
    auto a = as_array(table);
    if (PyArray_Check(table.ptr()) && !is_exact_ndarray(a) && !nb::isinstance(table, np().attr("memmap")))
        throw nb::type_error("expected an ordinary integral table");
    auto coordinates = [&](Obj obj) {
        auto v = input(obj);
        if (v.size() && !strchr("biu", v.dtype().kind()))
            throw nb::type_error("expected integer coordinates");
        if (v.ndim() > 2)
            throw nb::value_error("coordinates must be at most two-dimensional");
        auto c = as_c_array<int64_t>(v);
        if (v.dtype().kind() == 'u' && v.itemsize() == 8 &&
            std::any_of(c.data(), c.data() + c.size(), [](int64_t n) { return n < 0; }))
            throw nb::value_error("coordinate exceeds signed index range");
        return nb::cast<array>(
            c.attr("reshape")(v.ndim() == 2 ? v.shape(0) : 1, v.ndim() ? v.shape(v.ndim() - 1) : 1));
    };
    auto first = coordinates(start), last = coordinates(end);
    auto rows = first.shape(0), dims = a.ndim();
    auto lower = alloc_c_array<int64_t>({rows, dims}), upper = alloc_c_array<int64_t>({rows, dims});
    auto out = alloc_c_array<double>({rows});
    if (!rows)
        return out;
    if ((first.shape(1) != 1 && first.shape(1) != dims) || (last.shape(1) != 1 && last.shape(1) != dims) ||
        !last.shape(0) || (rows != last.shape(0) && rows != 1 && last.shape(0) != 1))
        throw nb::value_error("coordinate shapes cannot be broadcast");
    for (Py_ssize_t i = 0; i < rows; ++i)
        for (Py_ssize_t j = 0; j < dims; ++j) {
            auto n = a.shape(j);
            auto lo = *static_cast<const int64_t*>(first.data(i, first.shape(1) == 1 ? 0 : j));
            auto hi = *static_cast<const int64_t*>(
                last.data(last.shape(0) == 1 ? 0 : i, last.shape(1) == 1 ? 0 : j));
            if (lo < 0)
                lo += n;
            if (hi < 0)
                hi += n;
            if (hi < lo)
                throw nb::index_error("end coordinates must be greater or equal to start");
            if (hi < -n || hi >= n)
                throw nb::index_error(("index " + std::to_string(hi) + " is out of bounds for axis " +
                                       std::to_string(j) + " with size " + std::to_string(n))
                                          .c_str());
            *lower.mutable_data(i, j) = lo <= 0 ? -1 : lo - 1;
            *upper.mutable_data(i, j) = hi < 0 ? hi + n : hi;
        }
    if (!nb::cast<bool>(core().attr("integrate")(a, lower, upper, out)))
        throw nb::value_error("unsupported integral table or sampled values");
    return out;
}

array mean_output(array a, Shape blocks, Shape after, Shape shape, dtype target) {
    auto rank = size_t(a.ndim());
    if (blocks.size() != rank || after.size() != rank || shape.size() != rank ||
        !strchr("biuf", a.dtype().kind()) || !strchr("f", target.kind()))
        throw nb::value_error("invalid block output descriptor");
    for (size_t i = 0; i < rank; ++i) {
        auto b = blocks[i], n = a.shape(i);
        if (b <= 0 || after[i] != (b - n % b) % b || shape[i] != (n ? (n - 1) / b + 1 : 0))
            throw nb::value_error("invalid block output geometry");
    }
    bool padded = std::any_of(after.begin(), after.end(), [](auto n) { return n != 0; });
    if (!a.ndim() || std::count(shape.begin(), shape.end(), 0) || (a.flags() & array::c_style) ||
        (padded && !(a.flags() & array::f_style)))
        return array(target, shape);
    Shape strides(a.strides(), a.strides() + a.ndim());
    if (padded) {
        Py_ssize_t step = a.itemsize();
        for (int i = 0; i < a.ndim(); ++i) {
            strides[i] = step;
            step = extent(double(step) * (a.shape(i) + double(after[i])));
        }
    }
    Shape virtual_shape = shape, virtual_strides = strides, axes;
    virtual_shape.insert(virtual_shape.end(), blocks.begin(), blocks.end());
    for (int i = 0; i < a.ndim(); ++i) {
        virtual_strides[i] *= blocks[i];
        axes.push_back(i);
    }
    virtual_strides.insert(virtual_strides.end(), strides.begin(), strides.end());
    axes.resize(2 * a.ndim(), -1);
    // Use delayed buffer allocation. This view describes a virtual padded
    // array whose addresses may extend beyond the actual storage. Never
    // reset or advance this iterator.
    array view(a.dtype(), virtual_shape, virtual_strides, a.data(), a);
    PyArrayObject* operands[]{nullptr, view.array_ptr()};
    PyArray_Descr* types[]{target.descr(), target.descr()};
    npy_uint32 flags[]{NPY_ITER_READWRITE | NPY_ITER_ALLOCATE | NPY_ITER_NO_SUBTYPE,
                       NPY_ITER_READONLY | NPY_ITER_ALIGNED | NPY_ITER_NO_BROADCAST};
    std::vector<int> out_axes(axes.begin(), axes.end());
    int* op_axes[]{out_axes.data(), nullptr};
    auto it = NpyIter_AdvancedNew(
        2, operands,
        NPY_ITER_REDUCE_OK | NPY_ITER_BUFFERED | NPY_ITER_DELAY_BUFALLOC | NPY_ITER_ZEROSIZE_OK,
        NPY_KEEPORDER, NPY_UNSAFE_CASTING, flags, types, int(axes.size()), op_axes, nullptr, 0);
    if (!it)
        throw nb::python_error();
    auto result = nb::borrow<array>(reinterpret_cast<PyObject*>(NpyIter_GetOperandArray(it)[0]));
    if (NpyIter_Deallocate(it) != NPY_SUCCEED)
        throw nb::python_error();
    return result;
}

Obj downscale(Obj image, Obj factors, Obj cval, Obj) {
    auto a = as_array(image);
    auto n = a.ndim();
    if (!strchr("biuf", a.dtype().kind()))
        throw nb::type_error("expected a real image");
    bool scalar = PyArray_IsScalar(factors.ptr(), Generic) ||
                  (PyNumber_Check(factors.ptr()) && !PyArray_Check(factors.ptr())) ||
                  PyUnicode_Check(factors.ptr());
    if (!scalar && nb::len(factors) != size_t(n))
        throw nb::value_error("`block_size` must be a scalar or have the same length as `image.shape`");
    Shape blocks, after, shape;
    for (int i = 0; i < n; ++i) {
        Obj value = scalar ? factors : Obj(factors[i]);
        if (value < nb::int_(1))
            throw nb::value_error("Down-sampling factors must be >= 1. Use `skimage.transform.resize` to "
                                  "up-sample an image.");
        if (!PyIndex_Check(value.ptr()) && std::fmod(double(a.shape(i)), number(value)) != 0)
            throw nb::type_error("`pad_width` must be of integral type.");
        if (!scalar && !PyTuple_Check(factors.ptr()))
            throw nb::type_error("block needs to be a tuple");
        if (PyBool_Check(value.ptr()))
            throw nb::type_error("an integer is required");
        if (!PyIndex_Check(value.ptr())) {
            Obj scalar = as_array(value)[nb::tuple()];
            index(scalar);
        }
        auto b = index(value);
        if (b < 1)
            throw nb::value_error("invalid block size");
        blocks.push_back(b);
        after.push_back((b - a.shape(i) % b) % b);
        shape.push_back(a.shape(i) ? (a.shape(i) - 1) / b + 1 : 0);
    }
    Obj constant = nb::none();
    if (std::any_of(after.begin(), after.end(), [](auto v) { return v != 0; })) {
        auto tmp = array(a.dtype(), Shape{});
        if (PyLong_CheckExact(cval.ptr()) && PyObject_IsTrue(cval.ptr()) == 0)
            std::memset(tmp.mutable_data(), 0, tmp.itemsize());
        else {
            auto val = input(cval);
            if (val.size() != 1)
                throw nb::value_error("expected a scalar padding value");
            Obj one = val.attr("reshape")(-1)[0];
            for (int i = 0; i < 2 * n; ++i)
                tmp[nb::tuple()] = one;
        }
        constant = tmp;
    }
    auto descriptor =
        has_metadata(a.dtype())
            ? nb::cast<dtype>(array(a.dtype(), Shape{0, 1}).attr("mean")("axis"_a = 1).attr("dtype"))
        : a.dtype().kind() == 'f' ? dtype::from_args(a.dtype().attr("type"))
                                  : dtype::of<double>();
    auto out = mean_output(a, blocks, after, shape, descriptor);
    if (!nb::cast<bool>(core().attr("downscale_local_mean")(a, out, tuple_of(blocks), constant)))
        throw nb::value_error("unsupported local mean data or arithmetic range");
    return n ? Obj(out) : Obj(out[nb::tuple()]);
}
} // namespace
} // namespace transform_api

void bind_api_transform(nanobind::module_& m) {
    using namespace transform_api;
    auto t = m.def_submodule("transform", "Image transforms, resampling and geometric estimation.");
    t.def("integral_image", &integral, "image"_a, nb::kw_only(), "dtype"_a = nb::none());
    t.def("integrate", &integrate, "ii"_a, "start"_a, "end"_a);
    t.def("downscale_local_mean", &downscale, "image"_a, "factors"_a, "cval"_a = 0, "clip"_a = true);
    t.def("_local_mean_output", &mean_output);
    bind_geometry(t);
    m.attr("util").attr("FailedEstimationAccessError") = t.attr("_failure_error");
    bind_non_linear(t);
    bind_resampling(t);
    bind_warps(t);
    bind_projections(t);
    publish_signatures(t);
    {
        nb::list exposed;
        bind_exposed_transform(t, exposed);
        bind_remap_transform(t, exposed);
        bind_pyramid_collapse_transform(t, exposed);
        bind_stitch_transform(t, exposed);
        bind_tilted_transform(t, exposed);
        bind_tomo3d_transform(t, exposed);
        bind_document_transform(t, exposed);
    }
    slimcv::bind_api::register_transform_warp_vec_ext(t);
    nb::list exports;
    for (auto key : nb::borrow<nb::dict>(t.attr("__dict__"))) {
        auto name = nb::cast<std::string>(key.first);
        if (!name.empty() && name.front() != '_')
            exports.append(key.first);
    }
    t.attr("__all__") = exports;
}
