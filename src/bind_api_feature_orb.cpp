#include "bind_api_feature.hpp"

namespace slimcv::feature_api {
namespace {
struct Orb {
    object downscale;
    int n_scales, n_keypoints, fast_n;
    double fast_threshold, harris_k;
    object keypoints = nb::none(), scales = nb::none(), responses = nb::none(), orientations = nb::none(),
           descriptors = nb::none();
    Orb(object scale, int levels, int count, int fast, double threshold, double k)
        : downscale(scale), n_scales(levels), n_keypoints(count), fast_n(fast), fast_threshold(threshold),
          harris_k(k) {}
    list pyramid(object image) const {
        auto a = packed(image);
        rank(a, 2);
        rank(sb::as_array(a.attr("squeeze")()), 2);
        double scale = real(downscale);
        if (!(scale > 1 && std::isfinite(scale)))
            throw nb::value_error("scale factor must be greater than 1");
        auto prepared = core().attr("orb_image")(a);
        auto level = prepared.is_none() ? floating(a) : sb::as_array(prepared);
        list levels;
        levels.append(level);
        auto w = weights(nb::float_(scale / 3), 4);
        for (int i = 1; i != n_scales; ++i) {
            auto h = Py_ssize_t(std::ceil(level.shape(0) / scale)),
                 w2 = Py_ssize_t(std::ceil(level.shape(1) / scale));
            if (h == level.shape(0) && w2 == level.shape(1))
                break;
            level = sb::as_array(core().attr("orb_reduce")(level, h, w2, w, false));
            levels.append(level);
        }
        return levels;
    }
    object detect_octave(object image, bool angles) const {
        auto a = packed(image);
        try {
            return core().attr("orb_detect_octave")(a, fast_n, fast_threshold, harris_k,
                                                    weights(nb::int_(1), 4), angles);
        } catch (nb::python_error &e) {
            if (!e.matches(PyExc_ValueError) && !e.matches(PyExc_RuntimeError))
                throw;
        }
        auto f = core().attr("feature");
        auto n = np();
        auto points =
            f.attr("corner_peaks")(f.attr("corner_fast")(a, fast_n, fast_threshold), "min_distance"_a = 1);
        auto empty = n.attr("empty")(0, a.dtype());
        if (!nb::len(points))
            return nb::make_tuple(n.attr("empty")(nb::make_tuple(0, 2), a.dtype()), empty,
                                  empty.attr("copy")());
        auto y = column(points, 0), x = column(points, 1);
        points = points[n.attr("greater_equal")(y, 16) & n.attr("less_equal")(y, a.shape(0) - 16) &
                        n.attr("greater_equal")(x, 16) & n.attr("less_equal")(x, a.shape(1) - 16)];
        auto scores = f.attr("corner_harris")(a, "k", harris_k);
        return nb::make_tuple(points, angles ? core().attr("orb_orient_octave")(a, points) : empty,
                              scores[nb::tuple(object(points.attr("T")))]);
    }
    object extract_octave(object image, object points, object angles) const {
        auto a = packed(image);
        return core().attr("orb_extract_octave")(a, contiguous(image_array(points), NPY_DOUBLE),
                                                 contiguous(image_array(angles), a.dtype().num()));
    }
    object scale(int i) const {
        return np().attr("power")(downscale, i).attr("item")();
    }
    void detect(object image, bool describe) {
        auto levels = pyramid(image);
        auto n = np();
        list coords, local, scores, scale_list;
        for (int i = 0; i < int(nb::len(levels)); ++i) {
            auto a = sb::as_array(at(levels, i));
            if (std::min(a.shape(0), a.shape(1)) == 1)
                break;
            auto detection = detect_octave(a, false);
            auto pt = at(detection, 0), score = at(detection, 2), s = scale(i);
            if (describe && nb::len(pt)) {
                auto y = column(pt, 0), x = column(pt, 1);
                auto keep = n.attr("greater_equal")(y, 20) & n.attr("less_equal")(y, a.shape(0) - 20) &
                            n.attr("greater_equal")(x, 20) & n.attr("less_equal")(x, a.shape(1) - 20);
                pt = pt[keep];
                score = score[keep];
                scale_list.append(s * n.attr("ones")(nb::len(pt), "intp"));
                coords.append(pt * s);
            } else if (describe)
                coords.append(pt);
            else {
                coords.append(pt * s);
                scale_list.append(n.attr("full")(nb::len(pt), s, a.dtype()));
            }
            local.append(pt);
            scores.append(score);
        }
        if (describe && !nb::len(scale_list))
            throw std::runtime_error("ORB found no features. Try passing in an image containing greater "
                                     "intensity contrasts between adjacent pixels.");
        auto pts = n.attr("vstack")(coords), resp = n.attr("hstack")(scores),
             s = n.attr("hstack")(scale_list);
        bool ranked = Py_ssize_t(nb::len(pts)) >= n_keypoints;
        object indices;
        if (ranked) {
            indices = resp.attr("argsort")()[reverse()][nb::slice(0, n_keypoints, 1)];
            pts = pts[indices];
            resp = resp[indices];
            s = s[indices];
        }
        auto angles = n.attr("empty")(nb::len(pts), at(levels, 0).attr("dtype"));
        object bits;
        if (describe)
            bits = n.attr("empty")(nb::make_tuple(nb::len(pts), 256), ranked ? "bool" : "uint8");
        Py_ssize_t start = 0;
        for (int i = 0; i < int(nb::len(local)); ++i) {
            auto pt = at(local, i), a = at(levels, i);
            Py_ssize_t stop = start + nb::len(pt);
            object selected = nb::slice(start, stop, Py_ssize_t(1));
            if (ranked) {
                selected = n.attr("greater_equal")(indices, start) & n.attr("less")(indices, stop);
                pt = pt[indices[selected] - nb::int_(start)];
            }
            if (nb::len(pt)) {
                auto angle = core().attr("orb_orient_octave")(a, pt);
                angles[selected] = angle;
                if (describe)
                    bits[selected] = at(extract_octave(a, pt, angle), 0);
            }
            start = stop;
        }
        keypoints = pts;
        responses = resp;
        orientations = angles;
        scales = s;
        if (describe)
            descriptors = ranked ? bits : bits.attr("view")("bool");
    }
    void extract(object im, object pts, object s, object angles) {
        auto levels = pyramid(im);
        auto n_levels = nb::len(levels);
        auto n = np();
        auto octaves = (n.attr("log")(image_array(s)) / n.attr("log")(downscale)).attr("astype")("intp");
        auto p = image_array(pts), o = image_array(angles);
        list values, masks;
        for (int i = 0; i < int(n_levels); ++i) {
            auto keep = n.attr("equal")(octaves, i);
            if (!truth(keep.attr("any")()))
                continue;
            auto part = p[keep] / scale(i);
            auto result = extract_octave(at(levels, i), part, o[keep]);
            values.append(at(result, 0));
            masks.append(at(result, 1));
        }
        descriptors = n.attr("vstack")(values).attr("view")("bool");
        nb::cast(this, nb::rv_policy::reference).attr("mask_") = n.attr("hstack")(masks);
    }
};
} // namespace
void bind_orb(nb::module_ &f) {
    nb::class_<Orb>(f, "ORB", nb::dynamic_attr())
        .def(nb::init<object, int, int, int, double, double>(), "downscale"_a = 1.2, "n_scales"_a = 8,
             "n_keypoints"_a = 500, "fast_n"_a = 9, "fast_threshold"_a = .08, "harris_k"_a = .04)
        .def_rw("downscale", &Orb::downscale)
        .def_rw("n_scales", &Orb::n_scales)
        .def_rw("n_keypoints", &Orb::n_keypoints)
        .def_rw("fast_n", &Orb::fast_n)
        .def_rw("fast_threshold", &Orb::fast_threshold)
        .def_rw("harris_k", &Orb::harris_k)
        .def_rw("keypoints", &Orb::keypoints)
        .def_rw("orientations", &Orb::orientations)
        .def_rw("responses", &Orb::responses)
        .def_rw("scales", &Orb::scales)
        .def_rw("descriptors", &Orb::descriptors)
        .def("_build_pyramid", &Orb::pyramid, "image"_a)
        .def(
            "_detect_octave",
            [](Orb &self, object image) {
                auto parts = self.detect_octave(image, true);
                auto angles = at(parts, 1);
                if (nb::len(angles))
                    angles = np().attr("asarray")(nb::steal<object>(PyMemoryView_FromObject(angles.ptr())));
                return nb::make_tuple(at(parts, 0), angles, at(parts, 2));
            },
            "octave_image"_a)
        .def(
            "_extract_octave",
            [](Orb &s, object im, object pt, object o) {
                auto result = s.extract_octave(im, pt, o);
                auto bits = at(result, 0);
                return nb::make_tuple(
                    np().attr("asarray")(nb::steal<object>(PyMemoryView_FromObject(bits.ptr()))),
                    at(result, 1));
            },
            "octave_image"_a, "keypoints"_a, "orientations"_a)
        .def(
            "detect", [](Orb &self, object image) { self.detect(image, false); }, "image"_a)
        .def(
            "detect_and_extract", [](Orb &self, object image) { self.detect(image, true); }, "image"_a)
        .def("extract", &Orb::extract, "image"_a, "keypoints"_a, "scales"_a, "orientations"_a);
}
} // namespace slimcv::feature_api
