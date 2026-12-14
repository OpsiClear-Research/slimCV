#include "bind_api_common.hpp"

#include "slimcv/draw_polygon.hpp"
#include "slimcv/future_filters.hpp"
#include "execution.hpp"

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
    double threshold = 0.0;
    std::uint32_t feature = 0;  // internal: feature index; leaf: class index
    std::uint32_t right = 0;    // 0 => leaf; >0 => right child index (left child is cur + 1)
};

class DefaultRandomForest {
    struct Model {
        std::size_t n_features;
        std::vector<std::int32_t> classes;
        std::vector<std::vector<TreeNode>> trees;
    };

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
        if (n_feat > std::numeric_limits<std::uint32_t>::max())
            throw nb::value_error("Feature count exceeds supported limit");

        const double* x_ptr = x.data();
        const std::int64_t* y_ptr = y.data();

        // Publish only a complete forest. Predictions may still be using the old
        // trees while either operation has released the GIL.
        auto next = std::make_shared<Model>();
        next->n_features = n_feat;
        auto& classes = next->classes;
        classes.reserve(n_samples);
        for (std::size_t i = 0; i < n_samples; ++i) {
            classes.push_back(static_cast<std::int32_t>(y_ptr[i]));
        }
        std::sort(classes.begin(), classes.end());
        classes.erase(std::unique(classes.begin(), classes.end()), classes.end());

        std::vector<std::uint32_t> y_idx(n_samples);
        for (std::size_t i = 0; i < n_samples; ++i) {
            const auto cls = static_cast<std::int32_t>(y_ptr[i]);
            y_idx[i] = static_cast<std::uint32_t>(
                std::lower_bound(classes.begin(), classes.end(), cls) - classes.begin());
        }

        next->trees.reserve(static_cast<std::size_t>(std::max(0, n_estimators_)));
        std::uint32_t rng_state = 0x9e3779b9u;
        auto next_rand = [&]() -> double {
            rng_state += 0x6d2b79f5u;
            std::uint32_t t = (rng_state ^ (rng_state >> 15)) * (1u | rng_state);
            t = (t + (t ^ (t >> 7)) * (61u | t)) ^ t;
            return static_cast<double>(t ^ (t >> 14)) / 4294967296.0;
        };

        const std::size_t max_feat = std::max<std::size_t>(
            1, static_cast<std::size_t>(std::floor(std::sqrt(static_cast<double>(n_feat)))));
        const std::size_t n_classes = classes.size();

        struct SampleVal {
            double val;
            std::uint32_t cls;
        };

        std::vector<std::size_t> boot(n_samples);
        std::vector<std::size_t> feat_pool(n_feat);
        std::vector<std::size_t> left_counts(n_classes), right_counts(n_classes), total_counts(n_classes);
        std::vector<SampleVal> scratch(n_samples);

        auto build = [&](auto& self, std::vector<TreeNode>& nodes,
                         std::size_t begin, std::size_t end, int depth) -> std::size_t {
            const std::size_t node_idx = nodes.size();
            if (node_idx >= std::numeric_limits<std::uint32_t>::max())
                throw std::overflow_error("Decision tree node count overflow");
            nodes.push_back({});
            const std::size_t len = end - begin;

            std::fill(total_counts.begin(), total_counts.end(), std::size_t{0});
            for (std::size_t k = begin; k < end; ++k) ++total_counts[y_idx[boot[k]]];

            std::uint32_t majority_cls = 0;
            std::size_t majority_count = total_counts[0];
            std::uint64_t total_sum_sq = static_cast<std::uint64_t>(majority_count) * majority_count;
            for (std::size_t c = 1; c < n_classes; ++c) {
                const std::size_t cnt = total_counts[c];
                total_sum_sq += static_cast<std::uint64_t>(cnt) * cnt;
                if (cnt > majority_count) {
                    majority_count = cnt;
                    majority_cls = static_cast<std::uint32_t>(c);
                }
            }

            if (len < min_samples_split_ || depth >= max_depth_ || majority_count == len) {
                nodes[node_idx].feature = majority_cls;
                nodes[node_idx].right = 0;
                return node_idx;
            }

            std::iota(feat_pool.begin(), feat_pool.end(), std::size_t{0});
            for (std::size_t i = 0; i < max_feat; ++i) {
                const auto j = i + static_cast<std::size_t>(next_rand() * static_cast<double>(n_feat - i));
                std::swap(feat_pool[i], feat_pool[std::min(j, n_feat - 1)]);
            }

            bool found = false;
            double best_score = -1.0;
            std::size_t best_feat = 0;
            double best_v0 = 0.0;
            double best_thresh = 0.0;

            for (std::size_t fi = 0; fi < max_feat; ++fi) {
                const auto feat = feat_pool[fi];
                for (std::size_t k = 0; k < len; ++k) {
                    const std::size_t s = boot[begin + k];
                    scratch[k] = {x_ptr[s * n_feat + feat], y_idx[s]};
                }
                std::sort(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(len),
                          [](const SampleVal& a, const SampleVal& b_val) { return a.val < b_val.val; });
                std::fill(left_counts.begin(), left_counts.end(), std::size_t{0});
                std::copy(total_counts.begin(), total_counts.end(), right_counts.begin());
                std::uint64_t sum_l_sq = 0;
                std::uint64_t sum_r_sq = total_sum_sq;

                for (std::size_t i = 0; i + 1 < len; ++i) {
                    const auto c = scratch[i].cls;
                    const std::uint64_t lc = left_counts[c];
                    const std::uint64_t rc = right_counts[c];
                    sum_l_sq += 2 * lc + 1;
                    sum_r_sq -= 2 * rc - 1;
                    left_counts[c] = static_cast<std::size_t>(lc + 1);
                    right_counts[c] = static_cast<std::size_t>(rc - 1);

                    const double v0 = scratch[i].val;
                    const double v1 = scratch[i + 1].val;
                    if (v1 - v0 <= 1e-12) continue;

                    const double n_l = static_cast<double>(i + 1);
                    const double n_r = static_cast<double>(len - i - 1);
                    const double score = static_cast<double>(sum_l_sq) / n_l + static_cast<double>(sum_r_sq) / n_r;
                    if (score > best_score) {
                        found = true;
                        best_score = score;
                        best_feat = feat;
                        best_v0 = v0;
                        best_thresh = 0.5 * (v0 + v1);
                    }
                }
            }

            if (!found) {
                nodes[node_idx].feature = majority_cls;
                nodes[node_idx].right = 0;
                return node_idx;
            }

            auto split_it = std::partition(
                boot.begin() + static_cast<std::ptrdiff_t>(begin),
                boot.begin() + static_cast<std::ptrdiff_t>(end),
                [&](std::size_t s) { return x_ptr[s * n_feat + best_feat] <= best_v0; });
            const auto mid = static_cast<std::size_t>(split_it - boot.begin());
            if (mid == begin || mid == end) {
                nodes[node_idx].feature = majority_cls;
                nodes[node_idx].right = 0;
                return node_idx;
            }

            nodes[node_idx].feature = static_cast<std::uint32_t>(best_feat);
            nodes[node_idx].threshold = best_thresh;
            self(self, nodes, begin, mid, depth + 1);
            const std::size_t r_idx = self(self, nodes, mid, end, depth + 1);
            nodes[node_idx].right = static_cast<std::uint32_t>(r_idx);
            return node_idx;
        };

        {
            nb::gil_scoped_release release;
            for (int t = 0; t < n_estimators_; ++t) {
                for (std::size_t i = 0; i < n_samples; ++i) {
                    const auto j = static_cast<std::size_t>(next_rand() * static_cast<double>(n_samples));
                    boot[i] = std::min(j, n_samples - 1);
                }
                std::vector<TreeNode> nodes;
                build(build, nodes, 0, n_samples, 0);
                next->trees.push_back(std::move(nodes));
            }
        }
        model_ = std::move(next);
        return *this;
    }

    b::array_t<std::int32_t> predict(nb::handle x_obj) const {
        if (!model_) throw nb::value_error("This DefaultRandomForest instance is not fitted yet.");
        auto x = b::as_c_array<double>(x_obj, true, "Expected numeric 2D feature matrix");
        if (x.ndim() != 2) throw nb::value_error("Expected 2D feature matrix");
        return predict_features<double>(x);
    }

    // Traverse native floating point inputs without a reshape or intermediate
    // double matrix. Keep strides in bytes to support unaligned and reversed views.
    template<class T>
    b::array_t<std::int32_t> predict_features(const b::array& x) const {
        const auto model = model_;
        if (!model) throw nb::value_error("This DefaultRandomForest instance is not fitted yet.");
        const int rank = static_cast<int>(x.ndim()) - 1;
        if (static_cast<std::size_t>(x.shape(rank)) != model->n_features)
            throw nb::value_error("x must consist of vectors matching training feature length");

        const auto n_samples = static_cast<std::size_t>(x.size()) / model->n_features;
        auto out = b::alloc_c_array<std::int32_t>({static_cast<Py_ssize_t>(n_samples)});
        if (!n_samples) return out;
        const auto* data = static_cast<const char*>(x.data());
        auto* dst = out.mutable_data();
        const auto& classes = model->classes;
        const auto& trees = model->trees;
        const auto n_classes = classes.size();
        if (n_classes == 1 || trees.empty()) {
            b::optional_gil_release release(n_samples >= 16384);
            std::fill_n(dst, n_samples, classes.front());
            return out;
        }

        const bool dense = b::is_c_contiguous(x);
        const auto run = dense ? n_samples : static_cast<std::size_t>(x.shape(rank - 1));
        const Py_ssize_t step = dense ? static_cast<Py_ssize_t>(model->n_features * sizeof(T)) : x.strides(rank - 1);
        const Py_ssize_t feature_stride = x.strides(rank);
        Py_ssize_t strides[b::numpy_max_rank], shape[b::numpy_max_rank];
        if (!dense) {
            std::copy_n(x.strides(), rank, strides);
            std::copy_n(x.shape(), rank, shape);
        }
        const auto work = n_samples * trees.size();
        const int workers = work >= 16384 && n_samples >= 256 ? slimcv::detail::worker_limit() : 1;
        constexpr std::size_t inline_count = 16;
        std::vector<std::uint32_t> scratch;
        if (n_classes > inline_count) scratch.resize(n_classes * workers);

        b::optional_gil_release release(work >= 4096);
        slimcv::detail::partition(n_samples, workers, [&](std::size_t begin, std::size_t end, std::size_t id) {
            std::uint32_t local[inline_count];
            auto* votes = n_classes <= inline_count ? local : scratch.data() + id * n_classes;
            while (begin < end) {
                const char* base = data;
                auto length = end - begin;
                if (dense) {
                    base += static_cast<Py_ssize_t>(begin) * step;
                } else {
                    length = std::min(length, run - begin % run);
                    auto offset = static_cast<Py_ssize_t>(begin);
                    for (int d = rank - 1; d >= 0; --d) {
                        base += (offset % shape[d]) * strides[d];
                        offset /= shape[d];
                    }
                }
                for (std::size_t i = 0; i < length; ++i) {
                    const char* row = base + static_cast<Py_ssize_t>(i) * step;
                    auto classify = [&](const TreeNode* nodes) {
                        std::uint32_t cur = 0;
                        while (const std::uint32_t right = nodes[cur].right) {
                            T value;
                            std::memcpy(&value, row + static_cast<Py_ssize_t>(nodes[cur].feature) * feature_stride, sizeof(T));
                            cur = static_cast<double>(value) <= nodes[cur].threshold ? cur + 1 : right;
                        }
                        return nodes[cur].feature;
                    };
                    std::size_t best = 0;
                    if (n_classes == 2) {
                        // A tie goes to the first sorted class. Stop as soon as
                        // no remaining tree can change that decision.
                        auto zeros = (trees.size() + 1) / 2;
                        auto ones = trees.size() / 2 + 1;
                        for (const auto& tree : trees) {
                            const auto label = classify(tree.data());
                            auto& remaining = label ? ones : zeros;
                            if (--remaining == 0) {
                                best = label;
                                break;
                            }
                        }
                    } else {
                        std::fill_n(votes, n_classes, std::uint32_t{0});
                        for (const auto& tree : trees) ++votes[classify(tree.data())];
                        best = static_cast<std::size_t>(std::max_element(votes, votes + n_classes) - votes);
                    }
                    dst[begin + i] = classes[best];
                }
                begin += length;
            }
        });
        return out;
    }

private:
    int n_estimators_;
    int max_depth_;
    std::size_t min_samples_split_;
    std::shared_ptr<const Model> model_;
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

nb::object predict_segmenter_impl(nb::handle features_obj, nb::handle clf,
                                  nb::handle predict_name, nb::handle forest_type, nb::handle forest_predict) {
    auto features = b::as_array(features_obj);
    b::check_array_storage_with_buffers(features);
    const int ndim = static_cast<int>(features.ndim());
    if (ndim < 2)
        throw nb::value_error("features must have at least 2 dimensions");

    // Snapshot spatial dimensions before calling user code, which can retain,
    // return, or mutate the flattened view. Keep NumPy's output view semantics.
    const int out_ndim = ndim - 1;
    npy_intp out_shape[b::numpy_max_rank];
    if (ndim > 2) std::copy_n(PyArray_DIMS(features.array_ptr()), out_ndim, out_shape);
    auto restore_shape = [&](nb::object pred) {
        if (ndim == 2) return pred;
        PyArray_Dims dims{out_shape, out_ndim};
        PyObject* reshaped = PyArray_Newshape(reinterpret_cast<PyArrayObject*>(pred.ptr()), &dims, NPY_CORDER);
        if (!reshaped) throw nb::python_error();
        return nb::steal<nb::object>(reshaped);
    };

    // Subclasses, replaced methods, and ndarray subclasses must see the same
    // Python call and NumPy reshape as any other custom classifier.
    if (Py_TYPE(clf.ptr()) == reinterpret_cast<PyTypeObject*>(forest_type.ptr()) &&
        b::is_exact_ndarray(features) && PyArray_ISNOTSWAPPED(features.array_ptr()) &&
        forest_type.attr(predict_name).is(forest_predict)) {
        const auto type = PyArray_TYPE(features.array_ptr());
        if (type == NPY_FLOAT || type == NPY_DOUBLE) {
            const auto& forest = nb::cast<const DefaultRandomForest&>(clf);
            if (type == NPY_FLOAT) return restore_shape(forest.predict_features<float>(features));
            return restore_shape(forest.predict_features<double>(features));
        }
    }

    nb::object flat;
    if (ndim > 2) {
        const auto n_pix = PyArray_MultiplyList(out_shape, out_ndim);
        npy_intp flat_shape[2]{n_pix, features.shape(out_ndim)};
        PyArray_Dims flat_dims{flat_shape, 2};
        flat = nb::steal<nb::object>(PyArray_Newshape(features.array_ptr(), &flat_dims, NPY_CORDER));
        if (!flat.is_valid()) throw nb::python_error();
    }

    auto pred = nb::steal<nb::object>(PyObject_CallMethodOneArg(
        clf.ptr(), predict_name.ptr(), ndim == 2 ? features.ptr() : flat.ptr()));
    if (!pred.is_valid()) throw nb::python_error();
    if (!PyArray_Check(pred.ptr())) pred = b::as_array(pred);
    return restore_shape(std::move(pred));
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

    const auto count = static_cast<npy_intp>(polys.size());
    if (return_all && !count)
        throw nb::value_error("need at least one selection when return_all=True");

    // NumPy's dtype=int is intp except on legacy runtimes with a narrower long.
#ifdef NPY_DEFAULT_INT
    const int label_type = NPY_DEFAULT_INT;
#else
    const int label_type = NPY_LONG;
#endif
    npy_intp shape[]{count, static_cast<npy_intp>(h), static_cast<npy_intp>(w)};
    const int storage_type = count ? NPY_INTP : label_type;
    auto out = nb::steal<b::array>(PyArray_ZEROS(
        return_all ? 3 : 2, return_all ? shape : shape + 1, storage_type, 0));
    if (!out.is_valid()) throw nb::python_error();
    for (npy_intp i = 0; i < count; ++i) {
        auto* plane = static_cast<std::intptr_t*>(out.mutable_data());
        if (return_all) plane += static_cast<std::size_t>(i) * h * w;
        stamp_polygon_into(polys[i], h, w, i + 1, plane);
    }
    if (storage_type == label_type) return out;
    auto* converted = PyArray_Cast(out.array_ptr(), label_type);
    if (!converted) throw nb::python_error();
    return nb::steal<nb::object>(converted);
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

    auto predict_name = nb::steal<nb::str>(PyUnicode_InternFromString("predict"));
    if (!predict_name.is_valid()) throw nb::python_error();
    auto predict = [name = std::move(predict_name), forest = nb::borrow<nb::object>(nb::type<DefaultRandomForest>()),
                    method = nb::object(nb::type<DefaultRandomForest>().attr("predict"))]
                   (nb::handle features, nb::handle clf) {
        return predict_segmenter_impl(features, clf, name, forest, method);
    };

    nb::class_<TrainableSegmenter>(sub, "TrainableSegmenter")
        .def(nb::init<nb::object, nb::object>(), "clf"_a = nb::none(), "features_func"_a = nb::none())
        .def_prop_rw("clf", &TrainableSegmenter::clf, &TrainableSegmenter::set_clf)
        .def_prop_rw("features_func", &TrainableSegmenter::features_func, &TrainableSegmenter::set_features_func)
        .def_prop_rw("features", &TrainableSegmenter::features, &TrainableSegmenter::set_features)
        .def("compute_features", &TrainableSegmenter::compute_features, "image"_a)
        .def("fit", &TrainableSegmenter::fit, "image"_a, "labels"_a)
        .def("predict", [predict](const TrainableSegmenter& self, nb::handle image) {
            auto features = self.features_func()(image);
            return predict(features, self.clf());
        }, "image"_a);

    sub.def("fit_segmenter", &fit_segmenter_impl, "labels"_a, "features"_a, "clf"_a);
    sub.def("predict_segmenter", predict, "features"_a, "clf"_a);
    sub.def("manual_lasso_segmentation", &manual_segmentation_impl,
            "image"_a, "alpha"_a = 0.4, "return_all"_a = false, "kwargs"_a);
    sub.def("manual_polygon_segmentation", &manual_segmentation_impl,
            "image"_a, "alpha"_a = 0.4, "return_all"_a = false, "kwargs"_a);

    sub.attr("__all__") = nb::make_tuple(
        "TrainableSegmenter", "fit_segmenter",
        "manual_lasso_segmentation", "manual_polygon_segmentation", "predict_segmenter");
}
