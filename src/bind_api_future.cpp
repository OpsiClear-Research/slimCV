#include "bind_api_common.hpp"

#include "slimcv/draw_polygon.hpp"
#include "slimcv/future_filters.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

slimcv::SegmentLabel to_segment_label(const b::dtype& dt) {
    switch (dt.num()) {
        case NPY_BOOL: return slimcv::SegmentLabel::boolean;
        case NPY_INT8: return slimcv::SegmentLabel::i8;
        case NPY_UINT8: return slimcv::SegmentLabel::u8;
        case NPY_INT16: return slimcv::SegmentLabel::i16;
        case NPY_UINT16: return slimcv::SegmentLabel::u16;
        case NPY_INT32: return slimcv::SegmentLabel::i32;
        case NPY_UINT32: return slimcv::SegmentLabel::u32;
        case NPY_INT64: return slimcv::SegmentLabel::i64;
        case NPY_UINT64: return slimcv::SegmentLabel::u64;
        default: throw nb::type_error("Unsupported label dtype for fit_segmenter");
    }
}

struct TreeNode {
    bool leaf = true;
    std::int32_t label = 0;
    std::size_t feature = 0;
    double threshold = 0.0;
    std::size_t left = 0;
    std::size_t right = 0;
};

class DefaultRandomForest {
public:
    DefaultRandomForest(int n_estimators = 25, int max_depth = 12, std::size_t min_samples_split = 2)
        : n_estimators_(n_estimators), max_depth_(max_depth), min_samples_split_(min_samples_split) {}

    DefaultRandomForest& fit(nb::handle x_obj, nb::handle y_obj) {
        auto x = b::as_c_array<double>(x_obj, true, "Expected numeric 2D feature matrix");
        auto y = b::as_c_array<std::int64_t>(y_obj, true, "Expected integer 1D target labels");
        if (x.ndim() != 2) throw nb::value_error("Expected 2D feature matrix");
        const auto n_samples = static_cast<std::size_t>(x.shape(0));
        const auto n_feat = static_cast<std::size_t>(x.shape(1));
        if (static_cast<std::size_t>(y.size()) != n_samples)
            throw nb::value_error("Number of samples in X and y must match");
        if (n_samples == 0 || n_feat == 0)
            throw nb::value_error("Cannot fit classifier on 0 labeled samples");

        const double* x_ptr = x.data();
        const std::int64_t* y_ptr = y.data();

        classes_.clear();
        for (std::size_t i = 0; i < n_samples; ++i) {
            classes_.push_back(static_cast<std::int32_t>(y_ptr[i]));
        }
        std::sort(classes_.begin(), classes_.end());
        classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());

        std::vector<std::size_t> y_idx(n_samples);
        for (std::size_t i = 0; i < n_samples; ++i) {
            const auto cls = static_cast<std::int32_t>(y_ptr[i]);
            y_idx[i] = static_cast<std::size_t>(
                std::lower_bound(classes_.begin(), classes_.end(), cls) - classes_.begin());
        }

        n_features_ = n_feat;
        trees_.clear();
        trees_.reserve(static_cast<std::size_t>(n_estimators_));
        std::uint32_t rng_state = 0x9e3779b9u;
        auto next_rand = [&]() -> double {
            rng_state += 0x6d2b79f5u;
            std::uint32_t t = (rng_state ^ (rng_state >> 15)) * (1u | rng_state);
            t = (t + (t ^ (t >> 7)) * (61u | t)) ^ t;
            return static_cast<double>(t ^ (t >> 14)) / 4294967296.0;
        };

        const std::size_t max_feat = std::max<std::size_t>(
            1, static_cast<std::size_t>(std::floor(std::sqrt(static_cast<double>(n_feat)))));
        const std::size_t n_classes = classes_.size();

        auto majority_label = [&](const std::vector<std::size_t>& idx) -> std::int32_t {
            std::vector<std::size_t> counts(n_classes, 0);
            for (auto s : idx) ++counts[y_idx[s]];
            const auto best = static_cast<std::size_t>(
                std::max_element(counts.begin(), counts.end()) - counts.begin());
            return classes_[best];
        };

        auto is_pure = [&](const std::vector<std::size_t>& idx) -> bool {
            if (idx.size() <= 1) return true;
            const auto first = y_idx[idx.front()];
            for (std::size_t k = 1; k < idx.size(); ++k) {
                if (y_idx[idx[k]] != first) return false;
            }
            return true;
        };

        auto build = [&](auto& self, std::vector<TreeNode>& nodes,
                         const std::vector<std::size_t>& idx, int depth) -> std::size_t {
            const std::size_t node_idx = nodes.size();
            nodes.push_back({});
            if (idx.size() < min_samples_split_ || depth >= max_depth_ || is_pure(idx)) {
                nodes[node_idx].leaf = true;
                nodes[node_idx].label = majority_label(idx);
                return node_idx;
            }

            std::vector<std::size_t> feat_pool(n_feat);
            std::iota(feat_pool.begin(), feat_pool.end(), std::size_t{0});
            for (std::size_t i = 0; i < max_feat; ++i) {
                const auto j = i + static_cast<std::size_t>(next_rand() * static_cast<double>(n_feat - i));
                std::swap(feat_pool[i], feat_pool[std::min(j, n_feat - 1)]);
            }

            double best_gini = std::numeric_limits<double>::infinity();
            std::size_t best_feat = 0;
            double best_thresh = 0.0;
            std::vector<std::size_t> best_left, best_right;
            std::vector<std::size_t> left_counts(n_classes), right_counts(n_classes), total_counts(n_classes);
            for (auto s : idx) ++total_counts[y_idx[s]];

            std::vector<std::size_t> sorted = idx;
            for (std::size_t fi = 0; fi < max_feat; ++fi) {
                const auto feat = feat_pool[fi];
                std::sort(sorted.begin(), sorted.end(), [&](std::size_t a, std::size_t b_idx) {
                    return x_ptr[a * n_feat + feat] < x_ptr[b_idx * n_feat + feat];
                });
                std::fill(left_counts.begin(), left_counts.end(), std::size_t{0});
                std::copy(total_counts.begin(), total_counts.end(), right_counts.begin());

                for (std::size_t i = 0; i + 1 < sorted.size(); ++i) {
                    const auto c = y_idx[sorted[i]];
                    ++left_counts[c];
                    --right_counts[c];
                    const double v0 = x_ptr[sorted[i] * n_feat + feat];
                    const double v1 = x_ptr[sorted[i + 1] * n_feat + feat];
                    if (v1 - v0 <= 1e-12) continue;

                    const double n_l = static_cast<double>(i + 1);
                    const double n_r = static_cast<double>(sorted.size() - i - 1);
                    double g_l = 1.0, g_r = 1.0;
                    for (std::size_t k = 0; k < n_classes; ++k) {
                        const double pl = static_cast<double>(left_counts[k]) / n_l;
                        const double pr = static_cast<double>(right_counts[k]) / n_r;
                        g_l -= pl * pl;
                        g_r -= pr * pr;
                    }
                    const double weighted = (n_l * g_l + n_r * g_r) / static_cast<double>(sorted.size());
                    if (weighted < best_gini) {
                        best_gini = weighted;
                        best_feat = feat;
                        best_thresh = 0.5 * (v0 + v1);
                        best_left.assign(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(i + 1));
                        best_right.assign(sorted.begin() + static_cast<std::ptrdiff_t>(i + 1), sorted.end());
                    }
                }
            }

            if (best_left.empty() || best_right.empty()) {
                nodes[node_idx].leaf = true;
                nodes[node_idx].label = majority_label(idx);
                return node_idx;
            }
            nodes[node_idx].leaf = false;
            nodes[node_idx].feature = best_feat;
            nodes[node_idx].threshold = best_thresh;
            const std::size_t l_idx = self(self, nodes, best_left, depth + 1);
            const std::size_t r_idx = self(self, nodes, best_right, depth + 1);
            nodes[node_idx].left = l_idx;
            nodes[node_idx].right = r_idx;
            return node_idx;
        };

        std::vector<std::size_t> boot(n_samples);
        {
            nb::gil_scoped_release release;
            for (int t = 0; t < n_estimators_; ++t) {
                for (std::size_t i = 0; i < n_samples; ++i) {
                    const auto j = static_cast<std::size_t>(next_rand() * static_cast<double>(n_samples));
                    boot[i] = std::min(j, n_samples - 1);
                }
                std::vector<TreeNode> nodes;
                build(build, nodes, boot, 0);
                trees_.push_back(std::move(nodes));
            }
        }
        fitted_ = true;
        return *this;
    }

    b::array_t<std::int32_t> predict(nb::handle x_obj) const {
        if (!fitted_) throw nb::value_error("This DefaultRandomForest instance is not fitted yet.");
        auto x = b::as_c_array<double>(x_obj, true, "Expected numeric 2D feature matrix");
        if (x.ndim() != 2) throw nb::value_error("Expected 2D feature matrix");
        const auto n_samples = static_cast<std::size_t>(x.shape(0));
        const auto n_feat = static_cast<std::size_t>(x.shape(1));
        if (n_feat != n_features_)
            throw nb::value_error("x must consist of vectors matching training feature length");

        auto out = b::alloc_c_array<std::int32_t>({static_cast<Py_ssize_t>(n_samples)});
        const double* x_ptr = x.data();
        std::int32_t* out_ptr = out.mutable_data();
        const std::size_t n_classes = classes_.size();
        {
            nb::gil_scoped_release release;
            std::vector<std::size_t> votes(n_classes);
            for (std::size_t i = 0; i < n_samples; ++i) {
                std::fill(votes.begin(), votes.end(), std::size_t{0});
                const double* row = x_ptr + i * n_feat;
                for (const auto& nodes : trees_) {
                    std::size_t cur = 0;
                    while (!nodes[cur].leaf) {
                        cur = (row[nodes[cur].feature] <= nodes[cur].threshold)
                            ? nodes[cur].left : nodes[cur].right;
                    }
                    const auto pos = static_cast<std::size_t>(
                        std::lower_bound(classes_.begin(), classes_.end(), nodes[cur].label) - classes_.begin());
                    if (pos < n_classes) ++votes[pos];
                }
                const auto best = static_cast<std::size_t>(
                    std::max_element(votes.begin(), votes.end()) - votes.begin());
                out_ptr[i] = classes_[best];
            }
        }
        return out;
    }

private:
    int n_estimators_;
    int max_depth_;
    std::size_t min_samples_split_;
    std::size_t n_features_ = 0;
    std::vector<std::int32_t> classes_;
    std::vector<std::vector<TreeNode>> trees_;
    bool fitted_ = false;
};

nb::object fit_segmenter_impl(nb::handle labels_obj, nb::handle features_obj, nb::object clf) {
    auto labels = b::as_array(labels_obj);
    auto features = b::as_array(features_obj);
    b::check_array_storage_with_buffers(labels);
    b::check_array_storage_with_buffers(features);

    if (labels.ndim() < 1 || features.ndim() != labels.ndim() + 1)
        throw nb::value_error("features must have one more dimension than labels");
    for (Py_ssize_t d = 0; d < labels.ndim(); ++d) {
        if (labels.shape(d) != features.shape(d))
            throw nb::value_error("labels and features spatial dimensions must match");
    }

    auto labels_c = nb::steal<b::array>(PyArray_FROM_OTF(labels.ptr(), labels.dtype().num(), NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    if (!labels_c.is_valid()) throw nb::python_error();
    auto features_c = nb::steal<b::array>(PyArray_FROM_OTF(features.ptr(), features.dtype().num(), NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    if (!features_c.is_valid()) throw nb::python_error();

    const auto kind = to_segment_label(labels_c.dtype());
    const auto count = static_cast<std::size_t>(labels_c.size());
    const Py_ssize_t width = features_c.shape(features_c.ndim() - 1);
    const auto label_bytes = static_cast<std::size_t>(labels_c.itemsize());
    const auto feature_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(features_c.itemsize());

    std::vector<std::size_t> selected;
    {
        nb::gil_scoped_release release;
        selected = slimcv::segment_positive_indices(labels_c.data(), count, kind);
    }

    const auto sel_count = static_cast<Py_ssize_t>(selected.size());
    const Py_ssize_t data_shape[2]{sel_count, width};
    const Py_ssize_t target_shape[1]{sel_count};
    auto training_data = b::empty_c_array(features_c.dtype(), data_shape, 2);
    auto training_labels = b::empty_c_array(labels_c.dtype(), target_shape, 1);

    if (!selected.empty()) {
        const void* f_src = features_c.data();
        const void* l_src = labels_c.data();
        void* f_dst = training_data.mutable_data();
        void* l_dst = training_labels.mutable_data();
        nb::gil_scoped_release release;
        slimcv::segment_gather_rows(selected, f_src, feature_bytes, l_src, label_bytes, f_dst, l_dst);
    }

    clf.attr("fit")(training_data, training_labels);
    return clf;
}

nb::object predict_segmenter_impl(nb::handle features_obj, nb::handle clf) {
    auto features = b::as_array(features_obj);
    b::check_array_storage_with_buffers(features);
    if (features.ndim() < 2)
        throw nb::value_error("features must have at least 2 dimensions");

    std::vector<Py_ssize_t> out_shape;
    Py_ssize_t n_pix = 1;
    for (Py_ssize_t d = 0; d < features.ndim() - 1; ++d) {
        out_shape.push_back(features.shape(d));
        n_pix *= features.shape(d);
    }
    const Py_ssize_t n_feat = features.shape(features.ndim() - 1);
    nb::object flat = features.ndim() == 2
        ? nb::object(features)
        : features.attr("reshape")(nb::make_tuple(n_pix, n_feat));

    nb::object pred = clf.attr("predict")(flat);
    auto pred_arr = b::as_array(pred);
    if (out_shape.size() <= 1) return pred_arr;
    nb::list shape_list;
    for (Py_ssize_t s : out_shape) shape_list.append(s);
    return pred_arr.attr("reshape")(shape_list);
}

nb::object default_features(nb::handle image) {
    return nb::module_::import_("slimcv._core").attr("feature").attr("multiscale_basic_features")(image);
}

class TrainableSegmenter {
public:
    TrainableSegmenter(nb::object clf = nb::none(), nb::object features_func = nb::none())
        : features_(nb::none()) {
        if (clf.is_none()) clf_ = nb::cast(DefaultRandomForest());
        else clf_ = std::move(clf);
        if (features_func.is_none()) features_func_ = nb::cpp_function(&default_features, "image"_a);
        else features_func_ = std::move(features_func);
    }

    nb::object clf() const { return clf_; }
    void set_clf(nb::object c) { clf_ = std::move(c); }
    nb::object features_func() const { return features_func_; }
    void set_features_func(nb::object fn) { features_func_ = std::move(fn); }
    nb::object features() const { return features_; }
    void set_features(nb::object f) { features_ = std::move(f); }

    nb::object compute_features(nb::handle image) {
        features_ = features_func_(image);
        return features_;
    }

    void fit(nb::handle image, nb::handle labels) {
        compute_features(image);
        fit_segmenter_impl(labels, features_, clf_);
    }

    nb::object predict(nb::handle image) {
        auto feats = features_func_(image);
        return predict_segmenter_impl(feats, clf_);
    }

private:
    nb::object clf_;
    nb::object features_func_;
    nb::object features_;
};

void stamp_polygon_into(nb::handle poly, std::size_t h, std::size_t w, std::intptr_t label, std::intptr_t* out_ptr) {
    std::vector<double> rows, cols;
    for (auto pt : poly) {
        auto seq = nb::borrow<nb::sequence>(pt);
        if (nb::len(seq) != 2) throw nb::value_error("Polygon vertices must be (x, y) pairs");
        cols.push_back(nb::cast<double>(seq[0]));
        rows.push_back(nb::cast<double>(seq[1]));
    }
    if (rows.empty() || h == 0 || w == 0) return;

    const auto [min_r_it, max_r_it] = std::minmax_element(rows.begin(), rows.end());
    const auto [min_c_it, max_c_it] = std::minmax_element(cols.begin(), cols.end());
    const std::array<std::intptr_t, 2> first{
        static_cast<std::intptr_t>(std::max(0.0, std::floor(*min_r_it))),
        static_cast<std::intptr_t>(std::max(0.0, std::floor(*min_c_it))),
    };
    const std::array<std::intptr_t, 2> last{
        std::min(static_cast<std::intptr_t>(h - 1), static_cast<std::intptr_t>(std::ceil(*max_r_it))),
        std::min(static_cast<std::intptr_t>(w - 1), static_cast<std::intptr_t>(std::ceil(*max_c_it))),
    };

    slimcv::detail::DrawPolygonPlan plan;
    if (slimcv::detail::draw_polygon_prepare(
            {rows.data(), cols.data(), rows.size()},
            {first, last},
            plan,
            slimcv::get_num_threads())) {
        nb::gil_scoped_release release;
        slimcv::segment_stamp_polygon(plan, h, w, label, out_ptr);
        return;
    }

    const std::size_t n = rows.size();
    if (n < 3) return;
    const std::ptrdiff_t r0 = std::max<std::ptrdiff_t>(0, first[0]);
    const std::ptrdiff_t r1 = std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(h) - 1, last[0]);
    const std::ptrdiff_t c0 = std::max<std::ptrdiff_t>(0, first[1]);
    const std::ptrdiff_t c1 = std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(w) - 1, last[1]);
    for (std::ptrdiff_t r = r0; r <= r1; ++r) {
        for (std::ptrdiff_t c = c0; c <= c1; ++c) {
            bool inside = false;
            for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
                const double ri = rows[i], ci = cols[i];
                const double rj = rows[j], cj = cols[j];
                if (((ri > static_cast<double>(r)) != (rj > static_cast<double>(r)))
                    && (static_cast<double>(c) < ((cj - ci) * (static_cast<double>(r) - ri)) / (rj - ri) + ci)) {
                    inside = !inside;
                }
            }
            if (inside) out_ptr[static_cast<std::size_t>(r) * w + static_cast<std::size_t>(c)] = label;
        }
    }
}

nb::object manual_segmentation_impl(nb::handle image_obj, double /*alpha*/, bool return_all, const nb::kwargs& kw) {
    auto img = b::as_array(image_obj);
    b::check_array_storage_with_buffers(img);
    if (img.ndim() != 2 && img.ndim() != 3)
        throw nb::value_error("Only 2D grayscale or RGB images are supported.");
    const auto h = static_cast<std::size_t>(img.shape(0));
    const auto w = static_cast<std::size_t>(img.shape(1));

    nb::list polys;
    if (kw.contains("selections") && !kw["selections"].is_none()) {
        for (auto item : kw["selections"]) polys.append(item);
    }

    if (return_all) {
        if (polys.size() == 0)
            throw nb::value_error("need at least one selection when return_all=True");
        const auto count = static_cast<Py_ssize_t>(polys.size());
        auto stack = b::alloc_c_array<std::intptr_t>({count, static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)});
        std::memset(stack.mutable_data(), 0, static_cast<std::size_t>(stack.nbytes()));
        for (Py_ssize_t i = 0; i < count; ++i) {
            auto* plane = stack.mutable_data() + static_cast<std::size_t>(i) * h * w;
            stamp_polygon_into(polys[i], h, w, static_cast<std::intptr_t>(i + 1), plane);
        }
        return stack.attr("astype")(nb::module_::import_("numpy").attr("int32"));
    }

    auto out = b::alloc_c_array<std::intptr_t>({static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)});
    std::memset(out.mutable_data(), 0, static_cast<std::size_t>(out.nbytes()));
    for (Py_ssize_t i = 0; i < static_cast<Py_ssize_t>(polys.size()); ++i) {
        stamp_polygon_into(polys[i], h, w, static_cast<std::intptr_t>(i + 1), out.mutable_data());
    }
    return out.attr("astype")(nb::module_::import_("numpy").attr("int32"));
}

} // namespace

void bind_api_future(nb::module_& m) {
    auto sub = m.def_submodule("future");
    sub.attr("__file__") = nb::none();

    nb::class_<DefaultRandomForest>(m, "_DefaultRandomForest")
        .def(nb::init<int, int, std::size_t>(),
             "n_estimators"_a = 25, "max_depth"_a = 12, "min_samples_split"_a = 2)
        .def("fit", &DefaultRandomForest::fit, "x"_a, "y"_a, nb::rv_policy::reference_internal)
        .def("predict", &DefaultRandomForest::predict, "x"_a);

    nb::class_<TrainableSegmenter>(sub, "TrainableSegmenter")
        .def(nb::init<nb::object, nb::object>(), "clf"_a = nb::none(), "features_func"_a = nb::none())
        .def_prop_rw("clf", &TrainableSegmenter::clf, &TrainableSegmenter::set_clf)
        .def_prop_rw("features_func", &TrainableSegmenter::features_func, &TrainableSegmenter::set_features_func)
        .def_prop_rw("features", &TrainableSegmenter::features, &TrainableSegmenter::set_features)
        .def("compute_features", &TrainableSegmenter::compute_features, "image"_a)
        .def("fit", &TrainableSegmenter::fit, "image"_a, "labels"_a)
        .def("predict", &TrainableSegmenter::predict, "image"_a);

    sub.def("fit_segmenter", &fit_segmenter_impl, "labels"_a, "features"_a, "clf"_a);
    sub.def("predict_segmenter", &predict_segmenter_impl, "features"_a, "clf"_a);
    sub.def("manual_lasso_segmentation", &manual_segmentation_impl,
            "image"_a, "alpha"_a = 0.4, "return_all"_a = false, "kwargs"_a);
    sub.def("manual_polygon_segmentation", &manual_segmentation_impl,
            "image"_a, "alpha"_a = 0.4, "return_all"_a = false, "kwargs"_a);

    sub.attr("__all__") = nb::make_tuple(
        "TrainableSegmenter", "fit_segmenter",
        "manual_lasso_segmentation", "manual_polygon_segmentation", "predict_segmenter");
}
