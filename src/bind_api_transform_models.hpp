#pragma once
#include "bind_api_transform.hpp"

namespace transform_api {
inline Obj product(nb::handle a, nb::handle b) {
    auto result = PyNumber_MatrixMultiply(a.ptr(), b.ptr());
    if (!result)
        throw nb::python_error();
    return nb::steal<Obj>(result);
}
inline nb::slice first(Py_ssize_t count) { return nb::slice(nb::none(), nb::int_(count), nb::none()); }
inline nb::slice all() { return nb::slice(nb::none(), nb::none(), nb::none()); }
inline Obj eye(Py_ssize_t n) {
    if (n < 1 || n > INT_MAX)
        throw nb::value_error("invalid transformation dimensionality");
    auto a = alloc_c_array<double>({n, n});
    std::fill_n(a.mutable_data(), a.size(), 0.);
    for (Py_ssize_t i = 0; i < n; ++i)
        *a.mutable_data(i, i) = 1.;
    return a;
}
inline Obj square(Obj matrix, Obj dim, bool planar = false) {
    auto d = dim.is_none() ? 2 : index(dim);
    if (d < 2 || d >= INT_MAX)
        throw nb::value_error("expected a transform of at least two dimensions");
    auto a = input(matrix.is_none() ? eye(d + 1) : matrix);
    if (a.ndim() != 2 || a.shape(0) != a.shape(1) || a.shape(0) < 3)
        throw nb::value_error("Invalid shape of transformation matrix");
    if ((!dim.is_none() && a.shape(0) != d + 1) || (planar && a.shape(0) != 3))
        throw nb::value_error("Transformation dimensionality does not match matrix");
    return a;
}
inline void paired(array a, array b, int dimensions = 0, int minimum = 1) {
    if (a.ndim() != 2 || b.ndim() != 2 || (dimensions && a.shape(1) != dimensions) || a.shape(1) < 2)
        throw nb::value_error("expected two-dimensional coordinate arrays");
    if (shape_of(a) != shape_of(b))
        throw nb::value_error("Shape of `src` and `dst` didn't match");
    if (a.shape(0) < minimum)
        throw nb::value_error("insufficient control points");
}
inline Obj residual(Obj mapped, Obj dst) {
    Obj diff = mapped - input(dst);
    return (diff * diff).attr("sum")(1).attr("__pow__")(.5);
}
struct Failure {
    std::string message;
};
inline Obj failed(std::string name, std::string message) {
    return nb::cast(Failure{name + ": " + message});
}
inline void deprecated(const char* name) {
    warn(("`estimate` is deprecated since version 0.26 and will be removed in version 2.2. Please use `" +
          std::string(name) + ".from_estimate` class constructor instead.")
             .c_str(),
         PyExc_FutureWarning);
}
} // namespace transform_api
