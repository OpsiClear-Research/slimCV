#include "bind_api_feature.hpp"
#include "slimcv/kmeans.hpp"

namespace slimcv::feature_api {
namespace {
array doubles(object a) {
    return contiguous(image_array(a), NPY_DOUBLE);
}
object log_probabilities(object a, object weights, object means, object precision) {
    auto n = np();
    auto joint = n.attr("empty")(nb::make_tuple(nb::len(a), nb::len(weights)));
    auto log_weights = n.attr("log")(weights), precision_log = n.attr("log")(precision).attr("sum")(1);
    double offset = nb::cast<int>(at(a.attr("shape"), 1)) * std::log(2 * std::acos(-1.));
    for (Py_ssize_t k = 0; k < Py_ssize_t(nb::len(weights)); ++k) {
        auto residual = (a - at(means, k)) * at(precision, k);
        joint[nb::make_tuple(all(), k)] =
            at(log_weights, k) + at(precision_log, k) -
            nb::float_(.5) * ((residual * residual).attr("sum")(1) + nb::float_(offset));
    }
    auto density = n.attr("logaddexp").attr("reduce")(joint, "axis"_a = 1);
    return nb::make_tuple(density, joint - density[nb::make_tuple(all(), nb::none())]);
}
object maximize(array data, object log_resp, double reg) {
    auto result = core().attr("_diagonal_gmm_maximization")(data, log_resp, reg);
    if (!result.is_none())
        return result;
    auto n = np();
    auto resp = n.attr("exp")(log_resp);
    auto mass = resp.attr("sum")(0) + nb::float_(10 * std::numeric_limits<double>::epsilon());
    auto means = resp.attr("T").attr("dot")(data) / mass[nb::make_tuple(all(), nb::none())];
    auto cov = n.attr("empty_like")(means);
    for (Py_ssize_t k = 0; k < Py_ssize_t(nb::len(mass)); ++k) {
        auto d = data - at(means, k);
        cov[k] = column(resp, k).attr("dot")(d * d) / at(mass, k) + nb::float_(reg);
    }
    if (truth(n.attr("any")(n.attr("less_equal")(cov, 0))))
        throw nb::value_error(
            "Fitting the mixture model failed because some components have ill-defined empirical covariance");
    return nb::make_tuple(mass / mass.attr("sum")(), means, cov, nb::int_(1) / n.attr("sqrt")(cov));
}
struct Mixture {
    int n_components, n_features_in_ = 0, n_iter_ = 0;
    bool converged_ = false;
    double lower_bound_ = -infinity;
    object weights_, means_, covariances_, precisions_cholesky_, precisions_, lower_bounds_;
    nb::dict params;
    explicit Mixture(int modes) : n_components(modes) {}
    void update(object result) {
        weights_ = at(result, 0);
        means_ = at(result, 1);
        covariances_ = at(result, 2);
        precisions_cholesky_ = at(result, 3);
        precisions_ = precisions_cholesky_ * precisions_cholesky_;
    }
    object expectation(object data) const {
        auto a = doubles(data);
        if (a.ndim() != 2 || a.shape(1) != n_features_in_)
            throw nb::value_error("Unexpected number of descriptor features");
        auto result = core().attr("_diagonal_gmm_expectation")(a, weights_, means_, precisions_cholesky_);
        if (!result.is_none())
            return result;
        return log_probabilities(a, weights_, means_, precisions_cholesky_);
    }
    object probabilities(object data) const {
        return np().attr("exp")(at(expectation(data), 1));
    }
};
object initialize(array a, int modes, object rng, std::string init) {
    auto n = np();
    auto rows = a.shape(0);
    auto shape = nb::make_tuple(rows, modes);
    if (init == "random") {
        auto resp = rng.attr("uniform")("size"_a = shape);
        return resp / resp.attr("sum")(1, "keepdims"_a = true);
    }
    auto resp = n.attr("zeros")(shape);
    if (init == "random_from_data") {
        auto indices = rng.attr("choice")(rows, "size"_a = modes, "replace"_a = false);
        resp[nb::make_tuple(indices, n.attr("arange")(modes))] = nb::float_(1);
        return resp;
    }
    if (init != "kmeans" && init != "k-means++")
        throw nb::value_error("invalid Gaussian mixture initialization");
    auto centers = sb::alloc_c_array<double>({modes, a.shape(1)});
    object closest;
    for (int j = 0; j < modes; ++j) {
        Py_ssize_t idx;
        if (!j)
            idx = nb::cast<Py_ssize_t>(rng.attr("choice")(rows, "p"_a = n.attr("full")(rows, 1. / rows)));
        else {
            int trials = 2 + int(std::log(double(modes)));
            auto samples = rng.attr("uniform")("size"_a = trials) * closest.attr("sum")();
            auto candidates =
                n.attr("clip")(n.attr("searchsorted")(closest.attr("cumsum")(), samples), 0, rows - 1);
            double minimum = infinity;
            idx = 0;
            for (auto candidate : candidates) {
                auto diff = a - a[candidate];
                auto cost = n.attr("minimum")(closest, (diff * diff).attr("sum")(1));
                double potential = real(cost.attr("sum")());
                if (potential < minimum) {
                    idx = nb::cast<Py_ssize_t>(candidate);
                    minimum = potential;
                }
            }
        }
        centers[j] = a[nb::int_(idx)];
        resp[nb::make_tuple(idx, j)] = nb::float_(1);
        auto delta = a - centers[j], sq = (delta * delta).attr("sum")(1);
        closest = j ? n.attr("minimum")(closest, sq) : sq;
    }
    if (init == "k-means++")
        return resp;
    auto labels = sb::alloc_c_array<std::int64_t>({rows});
    {
        auto cols = static_cast<std::size_t>(a.shape(1));
        auto n_samples = static_cast<std::size_t>(rows);
        auto k = static_cast<std::size_t>(modes);
        const double* data_ptr = static_cast<const double*>(a.data());
        double* centers_ptr = centers.mutable_data();
        std::int64_t* labels_ptr = labels.mutable_data();
        sb::optional_gil_release release(n_samples * cols >= 4096);
        slimcv::KMeansOptions km_opts;
        km_opts.max_iter = 300;
        km_opts.tol = 0.0;
        km_opts.stop_on_unchanged_labels = true;
        slimcv::kmeans_elkan(data_ptr, n_samples, cols, k, centers_ptr, labels_ptr, km_opts);
    }
    auto resp_arr = sb::alloc_c_array<double>({rows, modes});
    double* resp_ptr = resp_arr.mutable_data();
    std::fill_n(resp_ptr, static_cast<std::size_t>(rows) * static_cast<std::size_t>(modes), 0.0);
    const std::int64_t* lbl_ptr = labels.data();
    for (Py_ssize_t i = 0; i < rows; ++i)
        resp_ptr[i * modes + lbl_ptr[i]] = 1.0;
    return resp_arr;
}
object learn(object descriptors, int modes, object gm_args) {
    auto n = np();
    if (PyList_Check(descriptors.ptr())) {
        auto first = at(descriptors, 0);
        if (!PyArray_Check(first.ptr()))
            throw nb::value_error("Please ensure descriptors are a list of NumPy arrays.");
        auto dims = image_array(first);
        for (auto part : descriptors) {
            auto a = image_array(part);
            if (a.ndim() != 2 || dims.ndim() != 2)
                throw nb::value_error("Please ensure all elements of your descriptor list are of rank 2.");
            if (a.shape(1) != dims.shape(1))
                throw nb::value_error("Please ensure all descriptors are of the same dimensionality.");
        }
        descriptors = n.attr("vstack")(descriptors);
    }
    auto data = doubles(descriptors);
    rank(data, 2, "descriptors");
    if (modes <= 0 || modes > data.shape(0))
        throw nb::value_error("n_modes must be positive and no larger than the number of descriptors");
    if (!truth(n.attr("isfinite")(data).attr("all")()))
        throw nb::value_error("Input X contains NaN or infinity.");
    auto opts = gm_args.is_none() ? nb::dict() : nb::cast<nb::dict>(gm_args);
    for (auto [key, value] : opts) {
        std::string name = nb::cast<std::string>(key);
        static const std::vector<std::string> accepted{
            "covariance_type", "reg_covar",        "tol",          "max_iter",   "n_init",
            "random_state",    "init_params",      "weights_init", "means_init", "precisions_init",
            "verbose",         "verbose_interval", "warm_start"};
        if (std::find(accepted.begin(), accepted.end(), name) == accepted.end())
            throw nb::type_error(
                ("GaussianMixture.__init__() got an unexpected keyword argument '" + name + "'").c_str());
    }
    if (nb::len(opts) && nb::cast<std::string>(opts["covariance_type"]) != "diag")
        throw nb::value_error("Covariance type must be \"diag\".");
    double reg = real(opts.attr("get")("reg_covar", 1e-6)), tol = real(opts.attr("get")("tol", .001));
    int max_iter = nb::cast<int>(opts.attr("get")("max_iter", 100)),
        restarts = nb::cast<int>(opts.attr("get")("n_init", 1));
    if (restarts < 1 || max_iter < 0 || reg < 0 || tol < 0)
        throw nb::value_error("invalid Gaussian mixture fitting parameters");
    object seed = opts.attr("get")("random_state"), random = n.attr("random");
    auto rng = seed.is_none() ? object(random.attr("mtrand").attr("_rand"))
               : nb::isinstance(seed, random.attr("RandomState")) ? seed
                                                                  : random.attr("RandomState")(seed);
    std::string init = nb::cast<std::string>(opts.attr("get")("init_params", "kmeans"));
    auto model = nb::cast(Mixture(modes));
    auto &g = nb::cast<Mixture &>(model);
    g.n_features_in_ = int(data.shape(1));
    g.params.attr("update")("n_components"_a = modes, "covariance_type"_a = "diag", "tol"_a = tol,
                        "reg_covar"_a = reg, "max_iter"_a = max_iter, "n_init"_a = restarts,
                        "init_params"_a = init, "random_state"_a = seed, "weights_init"_a = nb::none(),
                        "means_init"_a = nb::none(), "precisions_init"_a = nb::none(), "warm_start"_a = false,
                        "verbose"_a = 0, "verbose_interval"_a = 10);
    g.params.attr("update")(opts);
    object best;
    double best_bound = -infinity;
    for (int start = 0; start < restarts; ++start) {
        auto resp = initialize(data, modes, rng, init);
        auto log = n.attr("full_like")(resp, -infinity);
        n.attr("log")(resp, "out"_a = log, "where"_a = n.attr("greater")(resp, 0));
        auto step = [&](object lr) { return maximize(data, lr, reg); };
        g.update(step(log));
        for (auto name : {"weights", "means", "precisions"}) {
            auto supplied = opts.attr("get")((std::string(name) + "_init").c_str());
            if (supplied.is_none())
                continue;
            if (std::string(name) == "weights")
                g.weights_ = doubles(supplied);
            else if (std::string(name) == "means")
                g.means_ = doubles(supplied);
            else {
                g.precisions_ = doubles(supplied);
                g.precisions_cholesky_ = n.attr("sqrt")(g.precisions_);
                g.covariances_ = nb::int_(1) / g.precisions_;
            }
        }
        double bound = -infinity;
        list history;
        bool converged = false;
        for (int i = 0; i < max_iter; ++i) {
            auto est = g.expectation(data);
            double next = real(at(est, 0).attr("mean")());
            history.append(next);
            g.update(step(at(est, 1)));
            converged = std::abs(next - bound) < tol;
            bound = next;
            if (converged)
                break;
        }
        if (!best.is_valid() || bound > best_bound) {
            best = nb::make_tuple(g.weights_, g.means_, g.covariances_, g.precisions_cholesky_);
            best_bound = bound;
            g.n_iter_ = int(nb::len(history));
            g.lower_bounds_ = history;
            g.converged_ = converged;
        }
    }
    g.update(best);
    g.lower_bound_ = best_bound;
    if (image_array(descriptors).dtype().num() == NPY_FLOAT) {
        g.update(nb::make_tuple(g.weights_.attr("astype")("float32"), g.means_.attr("astype")("float32"),
                                g.covariances_.attr("astype")("float32"),
                                g.precisions_cholesky_.attr("astype")("float32")));
    }
    return model;
}
object fisher(object descriptors, object model, bool improved, object alpha) {
    auto a = doubles(descriptors);
    rank(a, 2, "descriptors");
    auto w = doubles(model.attr("weights_")), means = doubles(model.attr("means_")),
         cov = doubles(model.attr("covariances_")), prec = doubles(model.attr("precisions_cholesky_"));
    if (means.ndim() != 2 || a.shape(1) != means.shape(1))
        throw nb::value_error("Unexpected number of descriptor features");
    if (improved && !PyFloat_Check(alpha.ptr()))
        throw nb::value_error("Please ensure that the alpha parameter is a float.");
    auto finish = [&](object value) -> object {
        if (image_array(descriptors).dtype().num() == NPY_FLOAT &&
            image_array(model.attr("means_")).dtype().num() == NPY_FLOAT)
            return value.attr("astype")("float32", "copy"_a = false);
        return value;
    };
    if (improved && real(alpha) >= .5 && real(alpha) <= 1.) {
        auto value = core().attr("_diagonal_fisher_vector")(a, w, means, prec, cov, true, real(alpha));
        if (!value.is_none())
            return finish(value);
    }
    auto raw = core().attr("_diagonal_fisher_vector")(a, w, means, prec, cov, false, .5);
    if (raw.is_none()) {
        auto n = np();
        auto resp = n.attr("exp")(at(log_probabilities(a, w, means, prec), 1));
        auto probabilities = resp.attr("mean")(0);
        auto mass = probabilities[nb::make_tuple(all(), nb::none())];
        auto first = resp.attr("T").attr("dot")(a) / nb::int_(a.shape(0));
        auto second = resp.attr("T").attr("dot")(a * a) / nb::int_(a.shape(0));
        auto normalizer = n.attr("sqrt")(w);
        object column_norm = normalizer[nb::make_tuple(all(), nb::none())];
        auto mu = (first - mass * means) / (column_norm * n.attr("sqrt")(cov));
        auto variance = (-second - mass * means * means + mass * cov + nb::int_(2) * first * means) /
                        (nb::float_(std::sqrt(2.)) * column_norm * cov);
        raw = n.attr("hstack")(
            nb::make_tuple((probabilities - w) / normalizer, mu.attr("ravel")(), variance.attr("ravel")()));
    }
    if (!improved)
        return finish(raw);
    auto n = np();
    auto value = n.attr("sign")(raw) * n.attr("power")(n.attr("abs")(raw), alpha);
    return finish(value / n.attr("linalg").attr("norm")(value));
}
} // namespace
void bind_fisher(nb::module_ &f) {
    auto type = nb::class_<Mixture>(f, "_DiagonalGaussianMixture");
    type.def_ro("n_components", &Mixture::n_components)
        .def_ro("n_features_in_", &Mixture::n_features_in_)
        .def_ro("n_iter_", &Mixture::n_iter_)
        .def_ro("converged_", &Mixture::converged_)
        .def_ro("lower_bound_", &Mixture::lower_bound_)
        .def_ro("lower_bounds_", &Mixture::lower_bounds_)
        .def_rw("weights_", &Mixture::weights_)
        .def_rw("means_", &Mixture::means_)
        .def_rw("covariances_", &Mixture::covariances_)
        .def_rw("precisions_", &Mixture::precisions_)
        .def_rw("precisions_cholesky_", &Mixture::precisions_cholesky_)
        .def_prop_ro("covariance_type", [](const Mixture &) { return "diag"; })
        .def(
            "predict", [](const Mixture &g, object x) { return at(g.expectation(x), 1).attr("argmax")(1); },
            "X"_a)
        .def(
            "score", [](const Mixture &g, object x) { return at(g.expectation(x), 0).attr("mean")(); }, "X"_a)
        .def(
            "score_samples", [](const Mixture &g, object x) { return at(g.expectation(x), 0); }, "X"_a)
        .def("predict_proba", &Mixture::probabilities, "X"_a)
        .def("get_params", [](const Mixture &g, bool) { return g.params.attr("copy")(); }, "deep"_a = true);
    for (auto key : {"reg_covar", "tol", "max_iter", "n_init", "init_params", "random_state", "weights_init",
                     "means_init", "precisions_init", "warm_start", "verbose", "verbose_interval"})
        type.def_prop_ro(key, [key](const Mixture &g) -> object { return g.params[key]; });
    f.def("learn_gmm", &learn, "descriptors"_a, nb::kw_only(), "n_modes"_a = 32, "gm_args"_a = nb::none());
    f.def("fisher_vector", &fisher, "descriptors"_a, "gmm"_a, nb::kw_only(), "improved"_a = false,
          "alpha"_a = .5);
}
} // namespace slimcv::feature_api
