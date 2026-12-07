#include "bind_api_feature.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/sift.hpp"

namespace slimcv::feature_api {
object sift_space(object, object);
object sift_localize(object, object, object);
object sift_orient(object, object, object, object, object, object);
void sift_describe(object, object);
namespace {
struct Sift {
    int upsampling, n_octaves, n_scales, n_bins, n_hist, n_ori;
    double sigma_min, sigma_in, c_dog, c_edge, lambda_ori, c_max, lambda_descr, delta_min;
    object float_dtype = nb::none(), scalespace_sigmas = nb::none(), keypoints = nb::none(),
           positions = nb::none(), sigmas = nb::none(), scales = nb::none(), orientations = nb::none(),
           octaves = nb::none(), descriptors = nb::none();
    Sift(int u, int o, int s, double sm, double si, double dog, double edge, int bins, double ori, double cm,
         double descr, int hist, int no)
        : upsampling(u), n_octaves(o), n_scales(s), n_bins(bins), n_hist(hist), n_ori(no), sigma_min(sm / u),
          sigma_in(si), c_dog(dog), c_edge(edge), lambda_ori(ori), c_max(cm), lambda_descr(descr),
          delta_min(1. / u) {
        if (u != 1 && u != 2 && u != 4)
            throw nb::value_error("upsampling must be 1, 2 or 4");
        if (!s) {
            PyErr_SetString(PyExc_ZeroDivisionError, "division by zero");
            throw nb::python_error();
        }
        if (s != 3)
            c_dog *= (std::pow(2., 1. / s) - 1) / (std::pow(2., 1. / 3) - 1);
    }
    object deltas() const {
        return nb::float_(delta_min) *
               np().attr("power")(2, np().attr("arange")(n_octaves), "dtype"_a = float_dtype);
    }
    void set_octaves(std::vector<Py_ssize_t> shape) {
        if (shape.empty() || *std::min_element(shape.begin(), shape.end()) <= 0)
            throw nb::value_error("math domain error");
        n_octaves = std::min(
            n_octaves,
            int(std::log2(*std::min_element(shape.begin(), shape.end()) * double(upsampling) / 12) + 1));
    }
    void prepare_scales() {
        auto delta = deltas();
        auto base = np().attr("power")(2, np().attr("arange")(n_scales + 3) / nb::int_(n_scales)) *
                    nb::float_(sigma_min);
        scalespace_sigmas = delta[nb::make_tuple(all(), nb::none())] / at(delta, 0) * base;
    }
    void configure(array a) {
        rank(a, 2);
        float_dtype = np().attr(a.dtype().num() == NPY_FLOAT ? "float32" : "float64");
        set_octaves({a.shape(0), a.shape(1)});
    }
    void run(object image, bool describe, bool extract) {
        auto a = packed(image);
        configure(a);
        prepare_scales();
        object stored = nb::none();
        if (extract) {
            if (scales.is_none())
                throw nb::type_error("object of type 'NoneType' has no len()");
            for (auto v : {positions, sigmas, orientations, scales, octaves})
                image_array(v);
            stored =
                np().attr("column_stack")(nb::make_tuple(positions, sigmas, orientations, scales, octaves))
                    .attr("astype")("float64", "copy"_a = false);
        }
        double contrast = c_dog * ((std::pow(2., 1. / 3) - 1) / (std::pow(2., 1. / n_scales) - 1));
        object result;
        try {
            result = core().attr("sift")(a, upsampling, n_octaves, n_scales, sigma_min * upsampling, sigma_in,
                                         contrast, c_edge, n_bins, lambda_ori, c_max, lambda_descr, n_hist,
                                         n_ori, describe, stored);
        } catch (nb::python_error &e) {
            auto error = nb::cast<std::string>(nb::str(e.value()));
            if (e.matches(PyExc_ValueError) &&
                (error == "Unsupported SIFT options or image dimensions" ||
                 error == "SIFT requires a finite image" || error == "Unsupported SIFT input dtype" ||
                 (!extract && error == "SIFT requires nonzero finite descriptor norms"))) {
                auto self = nb::cast(this, nb::rv_policy::reference);
                auto n = np();
                auto space = sift_space(self, a);
                object grad;
                if (extract) {
                    list fields;
                    for (auto layer : space)
                        fields.append(n.attr("gradient")(layer));
                    grad = fields;
                } else {
                    list dogs;
                    for (auto layer : space)
                        dogs.append(n.attr("diff")(layer, "axis"_a = 2));
                    auto groups = sift_localize(self, dogs, a.attr("shape"));
                    grad =
                        sift_orient(self, at(groups, 0), at(groups, 1), at(groups, 2), at(groups, 3), space);
                    keypoints = positions.attr("round")().attr("astype")("intp");
                }
                if (describe || extract)
                    sift_describe(self, grad);
                return;
            }
            if (!e.matches(PyExc_ValueError) || !extract ||
                nb::cast<std::string>(nb::str(e.value())) != "SIFT requires nonzero finite descriptor norms")
                throw;
            // The SDK also returns the zero-filled rows in this case.
            SiftOptions options{
                upsampling, n_octaves,  n_scales, sigma_min * upsampling, sigma_in, contrast, c_edge,
                n_bins,     lambda_ori, c_max,    lambda_descr,           n_hist,   n_ori};
            auto data = sb::as_c_array<double>(stored);
            std::vector<SiftKeypoint> keys;
            for (int i = 0; i < data.shape(0); ++i) {
                auto p = data.data(i, 0);
                keys.push_back({p[0], p[1], p[2], p[3], int(p[4]), int(p[5])});
            }
            auto bytes = sift_extract(a.data(), int(a.shape(0)), int(a.shape(1)), sb::pixel_type(a.dtype()),
                                      options, keys);
            auto out = sb::alloc_c_array<uint8_t>({data.shape(0), Py_ssize_t(n_hist) * n_hist * n_ori});
            std::copy(bytes.begin(), bytes.end(), out.mutable_data());
            auto n = np();
            for (int i = 0; i < out.shape(0); ++i)
                if (!truth(at(out, i).attr("any")())) {
                    n.attr("divide")(n.attr("zeros")(1), 0).attr("astype")("uint8");
                }
            result = out;
        }
        if (extract) {
            descriptors = result;
            return;
        }
        if (!nb::len(at(result, 3)))
            throw std::runtime_error("SIFT found no features. Try passing in an image containing greater "
                                     "intensity contrasts between adjacent pixels.");
        positions = at(result, 0);
        if (!truth(at(result, 6)))
            positions = positions.attr("astype")(float_dtype, "copy"_a = false);
        sigmas = at(result, 1);
        orientations = at(result, 2);
        scales = at(result, 3);
        octaves = at(result, 4);
        if (!truth(at(result, 7)))
            octaves = octaves.attr("astype")("float64");
        if (describe)
            descriptors = at(result, 5);
        keypoints = positions.attr("round")().attr("astype")("intp");
    }
};
} // namespace
void bind_sift(nb::module_ &f) {
    nb::class_<Sift>(f, "SIFT")
        .def(nb::init<int, int, int, double, double, double, double, int, double, double, double, int, int>(),
             "upsampling"_a = 2, "n_octaves"_a = 8, "n_scales"_a = 3, "sigma_min"_a = 1.6, "sigma_in"_a = .5,
             "c_dog"_a = .04 / 3, "c_edge"_a = 10, "n_bins"_a = 36, "lambda_ori"_a = 1.5, "c_max"_a = .8,
             "lambda_descr"_a = 6, "n_hist"_a = 4, "n_ori"_a = 8)
        .def_rw("upsampling", &Sift::upsampling)
        .def_rw("n_octaves", &Sift::n_octaves)
        .def_rw("n_scales", &Sift::n_scales)
        .def_rw("sigma_min", &Sift::sigma_min)
        .def_rw("sigma_in", &Sift::sigma_in)
        .def_rw("c_dog", &Sift::c_dog)
        .def_rw("c_edge", &Sift::c_edge)
        .def_rw("n_bins", &Sift::n_bins)
        .def_rw("lambda_ori", &Sift::lambda_ori)
        .def_rw("c_max", &Sift::c_max)
        .def_rw("lambda_descr", &Sift::lambda_descr)
        .def_rw("n_hist", &Sift::n_hist)
        .def_rw("n_ori", &Sift::n_ori)
        .def_rw("delta_min", &Sift::delta_min)
        .def_rw("float_dtype", &Sift::float_dtype)
        .def_rw("scalespace_sigmas", &Sift::scalespace_sigmas)
        .def_rw("keypoints", &Sift::keypoints)
        .def_rw("positions", &Sift::positions)
        .def_rw("sigmas", &Sift::sigmas)
        .def_rw("scales", &Sift::scales)
        .def_rw("orientations", &Sift::orientations)
        .def_rw("octaves", &Sift::octaves)
        .def_rw("descriptors", &Sift::descriptors)
        .def_prop_ro("deltas", &Sift::deltas)
        .def("_set_number_of_octaves", &Sift::set_octaves, "image_shape"_a)
        .def(
            "_preprocess",
            [](Sift &s, object image) {
                auto a = floating(packed(image));
                s.configure(a);
                return a;
            },
            "image"_a)
        .def(
            "_create_scalespace",
            [](Sift &s, object image) {
                s.prepare_scales();
                return sift_space(nb::cast(&s, nb::rv_policy::reference), image);
            },
            "image"_a)
        .def("_find_localize_evaluate", &sift_localize, "dogspace"_a, "img_shape"_a)
        .def("_compute_orientation", &sift_orient, "positions_oct"_a, "scales_oct"_a, "sigmas_oct"_a,
             "octaves"_a, "gaussian_scalespace"_a)
        .def("_compute_descriptor", &sift_describe, "gradient_space"_a)
        .def(
            "_rotate",
            [](Sift &, object row, object col, double a) {
                auto c = nb::float_(std::cos(a)), s = nb::float_(std::sin(a));
                return nb::make_tuple(c * row + s * col, (-s) * row + c * col);
            },
            "row"_a, "col"_a, "angle"_a)
        .def(
            "_inrange",
            [](Sift &, object a, object dim) {
                auto y = column(a, 0), x = column(a, 1);
                auto n = np();
                return n.attr("greater")(y, 0) & n.attr("less")(y, at(dim, 0) - nb::int_(1)) &
                       n.attr("greater")(x, 0) & n.attr("less")(x, at(dim, 1) - nb::int_(1));
            },
            "a"_a, "dim"_a)
        .def(
            "_fit",
            [](Sift &, object h) {
                return (at(h, 0) - at(h, 2)) / (nb::int_(2) * (at(h, 0) + at(h, 2) - nb::int_(2) * at(h, 1)));
            },
            "h"_a)
        .def(
            "detect", [](Sift &s, object im) { s.run(im, false, false); }, "image"_a)
        .def(
            "extract", [](Sift &s, object im) { s.run(im, false, true); }, "image"_a)
        .def("detect_and_extract", [](Sift &s, object im) { s.run(im, true, false); }, "image"_a);
}
} // namespace slimcv::feature_api
