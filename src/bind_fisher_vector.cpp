#ifdef SLIMCV_PRIVATE_FISHER_MODULE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif

#include "slimcv/fisher_vector.hpp"
#include "bind_array_storage.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

namespace nb = nanobind;
namespace {

using Array = slimcv::bindings::array_t<double, slimcv::bindings::array::c_style>;

bool bounded(const slimcv::bindings::array& array, Py_ssize_t rank) {
    if (!Array::check_(array) || array.ndim() != rank ||
        reinterpret_cast<std::uintptr_t>(array.data()) % alignof(double) != 0)
        return false;
    try {
        slimcv::bindings::check_array_storage(array);
        return true;
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
}

bool descriptors_supported(const slimcv::bindings::array& descriptors) {
    return bounded(descriptors, 2) && descriptors.shape(0) > 0 &&
           descriptors.shape(1) > 0 && descriptors.shape(1) <= 2048;
}

bool matrix(const slimcv::bindings::array& array, Py_ssize_t rows, Py_ssize_t cols) {
    return bounded(array, 2) && array.shape(0) == rows && array.shape(1) == cols;
}

bool mixture_supported(const slimcv::bindings::array& weights, const slimcv::bindings::array& means,
                       const slimcv::bindings::array& precision, Py_ssize_t dimensions) {
    if (!bounded(weights, 1)) return false;
    const auto count = weights.shape(0);
    return count > 0 && count <= 256 && matrix(means, count, dimensions) &&
           matrix(precision, count, dimensions);
}

const double* values(const slimcv::bindings::array& array) {
    return static_cast<const double*>(array.data());
}

slimcv::DiagonalMixtureView mixture(const slimcv::bindings::array& weights, const slimcv::bindings::array& means,
                                      const slimcv::bindings::array& precision) {
    return {values(weights), values(means), values(precision),
            static_cast<std::size_t>(means.shape(0)), static_cast<std::size_t>(means.shape(1))};
}

nb::object expectation(const slimcv::bindings::array& data, const slimcv::bindings::array& weights,
                       const slimcv::bindings::array& means, const slimcv::bindings::array& precision) {
    if (!descriptors_supported(data) ||
        !mixture_supported(weights, means, precision, data.shape(1))) return nb::none();
    const auto rows = data.shape(0), dims = data.shape(1), components = weights.shape(0);
    slimcv::bindings::array_t<double> density(rows);
    slimcv::bindings::array_t<double> log_resp({rows, components});
    if (!descriptors_supported(data) || !mixture_supported(weights, means, precision, dims) ||
        data.shape(0) != rows || data.shape(1) != dims || weights.shape(0) != components)
        throw nb::value_error("fisher_vector input changed during allocation");
    const auto* input = values(data);
    const auto model = mixture(weights, means, precision);
    auto* densities = density.mutable_data();
    auto* responsibilities = log_resp.mutable_data();
    bool supported;
    {
        nb::gil_scoped_release release;
        supported = slimcv::diagonal_gmm_expectation(input, std::size_t(rows),
            model, densities, responsibilities);
    }
    if (!supported) return nb::none();
    return nb::make_tuple(std::move(density), std::move(log_resp));
}

nb::object maximization(const slimcv::bindings::array& data, const slimcv::bindings::array& log_resp, double reg) {
    if (!descriptors_supported(data) || !bounded(log_resp, 2)) return nb::none();
    const auto rows = data.shape(0), dimensions = data.shape(1), components = log_resp.shape(1);
    if (log_resp.shape(0) != rows || components <= 0 || components > 256) return nb::none();
    slimcv::bindings::array_t<double> weights(components);
    slimcv::bindings::array_t<double> means({components, dimensions}), covars({components, dimensions}),
                        precision({components, dimensions});
    if (!descriptors_supported(data) || !bounded(log_resp, 2) ||
        data.shape(0) != rows || data.shape(1) != dimensions ||
        log_resp.shape(0) != rows || log_resp.shape(1) != components)
        throw nb::value_error("fisher_vector input changed during allocation");
    const auto* input = values(data);
    const auto* responsibilities = values(log_resp);
    auto* out_weights = weights.mutable_data();
    auto* out_means = means.mutable_data();
    auto* out_covars = covars.mutable_data();
    auto* out_precision = precision.mutable_data();
    bool supported;
    {
        nb::gil_scoped_release release;
        supported = slimcv::diagonal_gmm_maximization(input, std::size_t(rows),
            std::size_t(dimensions), std::size_t(components), responsibilities, reg,
            out_weights, out_means, out_covars, out_precision);
    }
    if (!supported) return nb::none();
    return nb::make_tuple(std::move(weights), std::move(means), std::move(covars),
                          std::move(precision));
}

nb::object fisher(const slimcv::bindings::array& data, const slimcv::bindings::array& weights, const slimcv::bindings::array& means,
                  const slimcv::bindings::array& precision, const slimcv::bindings::array& covars, bool improved,
                  double alpha) {
    if (!descriptors_supported(data) ||
        !mixture_supported(weights, means, precision, data.shape(1)) ||
        !matrix(covars, weights.shape(0), data.shape(1))) return nb::none();
    const auto rows_ssize = data.shape(0), dims = data.shape(1), components = weights.shape(0);
    slimcv::bindings::array_t<double> result(components * (1 + 2 * dims));
    if (!descriptors_supported(data) || !mixture_supported(weights, means, precision, dims) ||
        !matrix(covars, components, dims) || data.shape(0) != rows_ssize ||
        data.shape(1) != dims || weights.shape(0) != components)
        throw nb::value_error("fisher_vector input changed during allocation");
    const auto* input = values(data);
    const auto rows = std::size_t(rows_ssize);
    const auto model = mixture(weights, means, precision);
    const auto* covariance = values(covars);
    auto* output = result.mutable_data();
    bool supported;
    {
        nb::gil_scoped_release release;
        supported = slimcv::fisher_vector(input, rows, model, covariance, improved, alpha, output);
    }
    if (!supported) return nb::none();
    return result;
}

} // namespace

void bind_fisher_vector(nb::module_& module) {
    module.def("_diagonal_gmm_expectation", &expectation);
    module.def("_diagonal_gmm_maximization", &maximization);
    module.def("_diagonal_fisher_vector", &fisher);
}

#ifdef SLIMCV_PRIVATE_FISHER_MODULE
NB_MODULE(_wave18_fisher, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_fisher_vector(module);
}
#endif
