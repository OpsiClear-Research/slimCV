#include "bind_api_common.hpp"
#include "slimcv/tracking.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
namespace b = slimcv::bindings;
namespace tr = slimcv::tracking;
namespace sp = slimcv::spatial;

namespace {

b::array make_writable_view(nb::handle owner, double* ptr, const std::vector<Py_ssize_t>& shape) {
    std::vector<npy_intp> dims(shape.begin(), shape.end());
    PyObject* raw = PyArray_SimpleNewFromData(
        static_cast<int>(dims.size()), dims.data(), NPY_DOUBLE, ptr);
    if (!raw) throw nb::python_error();
    auto arr = nb::steal<b::array>(raw);
    if (PyArray_SetBaseObject(arr.array_ptr(), owner.inc_ref().ptr()) < 0) {
        throw nb::python_error();
    }
    return arr;
}

b::array_t<double> copy_vec_f64(const std::vector<double>& v) {
    auto out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return out;
}

b::array_t<double, b::array::c_style> as_vector_f64(nb::handle obj, std::size_t expected_len, const char* name) {
    auto raw = b::as_array(obj, 1);
    if (raw.ndim() == 2 && raw.shape(1) == 1 && static_cast<std::size_t>(raw.shape(0)) == expected_len) {
        // Accept (n, 1) column vector seamlessly
    } else if (raw.ndim() != 1 || static_cast<std::size_t>(raw.shape(0)) != expected_len) {
        throw nb::value_error(
            (std::string(name) + " must have shape (" + std::to_string(expected_len) + ",)").c_str());
    }
    const char kind = raw.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw nb::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }
    return b::as_c_array<double>(raw);
}

b::array_t<double, b::array::c_style> as_matrix_f64(nb::handle obj, std::size_t rows, std::size_t cols, const char* name) {
    auto raw = b::as_array(obj, 2);
    if (raw.ndim() != 2 ||
        static_cast<std::size_t>(raw.shape(0)) != rows ||
        static_cast<std::size_t>(raw.shape(1)) != cols) {
        throw nb::value_error(
            (std::string(name) + " must have shape (" + std::to_string(rows) + ", " + std::to_string(cols) + ")").c_str());
    }
    const char kind = raw.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw nb::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }
    return b::as_c_array<double>(raw);
}

void assign_vec_f64(std::vector<double>& dst, nb::handle obj, const char* name) {
    auto arr = as_vector_f64(obj, dst.size(), name);
    std::memcpy(dst.data(), arr.data(), dst.size() * sizeof(double));
}

void assign_mat_f64(std::vector<double>& dst, std::size_t rows, std::size_t cols, nb::handle obj, const char* name) {
    auto arr = as_matrix_f64(obj, rows, cols, name);
    std::memcpy(dst.data(), arr.data(), dst.size() * sizeof(double));
}

template <typename BgSub>
b::array_t<std::uint8_t> py_bgsub_apply(BgSub& self, nb::handle image_obj, double learning_rate) {
    auto raw = b::as_array(image_obj, 2);
    if (raw.ndim() != 2 && raw.ndim() != 3) {
        throw nb::value_error("image must be a 2D (H, W) or 3D (H, W, C) array");
    }
    const char kind = raw.dtype().kind();
    if (kind != 'u' && kind != 'i' && kind != 'f') {
        throw nb::type_error("image must have a real numeric dtype (uint8, float32, float64, ...)");
    }
    const auto h = static_cast<std::size_t>(raw.shape(0));
    const auto w = static_cast<std::size_t>(raw.shape(1));
    const auto c = raw.ndim() == 2 ? std::size_t{1} : static_cast<std::size_t>(raw.shape(2));
    if (h == 0 || w == 0 || c == 0) {
        throw nb::value_error("image dimensions must be positive");
    }

    auto out = b::alloc_c_array<std::uint8_t>({static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)});
    auto* out_ptr = out.mutable_data();

    if (raw.dtype().num() == NPY_UBYTE) {
        auto arr = b::as_c_array<std::uint8_t>(raw);
        const auto* ptr = arr.data();
        nb::gil_scoped_release release;
        self.apply(ptr, h, w, c, out_ptr, learning_rate);
    } else if (raw.dtype().num() == NPY_FLOAT) {
        auto arr = b::as_c_array<float>(raw);
        const auto* ptr = arr.data();
        nb::gil_scoped_release release;
        self.apply(ptr, h, w, c, out_ptr, learning_rate);
    } else {
        auto arr = b::as_c_array<double>(raw);
        const auto* ptr = arr.data();
        nb::gil_scoped_release release;
        self.apply(ptr, h, w, c, out_ptr, learning_rate);
    }
    return out;
}

template <typename BgSub>
b::array_t<std::uint8_t> py_bgsub_get_bg(const BgSub& self) {
    if (!self.initialized()) {
        throw nb::value_error("background model has not processed any frames yet");
    }
    const auto h = static_cast<Py_ssize_t>(self.height());
    const auto w = static_cast<Py_ssize_t>(self.width());
    const auto c = static_cast<Py_ssize_t>(self.channels());
    auto out = (c == 1)
        ? b::alloc_c_array<std::uint8_t>({h, w})
        : b::alloc_c_array<std::uint8_t>({h, w, c});
    auto* ptr = out.mutable_data();
    {
        nb::gil_scoped_release release;
        self.get_background_image(ptr);
    }
    return out;
}

nb::tuple py_linear_sum_assignment(nb::handle cost_obj, bool maximize) {
    auto raw = b::as_array(cost_obj, 2);
    if (raw.ndim() != 2) {
        throw nb::value_error("cost_matrix must be a 2D array");
    }
    const char kind = raw.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw nb::type_error("cost_matrix must have a real numeric dtype");
    }
    const auto nr = static_cast<std::size_t>(raw.shape(0));
    const auto nc = static_cast<std::size_t>(raw.shape(1));

    sp::LinearSumAssignmentResult res;
    if (raw.dtype().num() == NPY_FLOAT) {
        auto arr = b::as_c_array<float>(raw);
        const auto* ptr = arr.data();
        nb::gil_scoped_release release;
        res = sp::linear_sum_assignment(ptr, nr, nc, maximize);
    } else {
        auto arr = b::as_c_array<double>(raw);
        const auto* ptr = arr.data();
        nb::gil_scoped_release release;
        res = sp::linear_sum_assignment(ptr, nr, nc, maximize);
    }

    const auto k = static_cast<Py_ssize_t>(res.row_ind.size());
    auto row_arr = b::alloc_c_array<std::int64_t>({k});
    auto col_arr = b::alloc_c_array<std::int64_t>({k});
    if (k > 0) {
        std::memcpy(row_arr.mutable_data(), res.row_ind.data(), static_cast<std::size_t>(k) * sizeof(std::int64_t));
        std::memcpy(col_arr.mutable_data(), res.col_ind.data(), static_cast<std::size_t>(k) * sizeof(std::int64_t));
    }
    return nb::make_tuple(std::move(row_arr), std::move(col_arr));
}

} // namespace

void bind_api_tracking(nb::module_& m) {
    auto sub = m.def_submodule("tracking", "State estimation (Kalman, EKF, UKF) and background subtraction (MOG2, KNN).");

    // 1. KalmanFilter
    nb::class_<tr::KalmanFilter>(sub, "KalmanFilter")
        .def(nb::new_([](Py_ssize_t dim_x, Py_ssize_t dim_z) {
            if (dim_x <= 0 || dim_z <= 0) {
                throw nb::value_error("dim_x and dim_z must be positive");
            }
            return std::make_unique<tr::KalmanFilter>(
                static_cast<std::size_t>(dim_x), static_cast<std::size_t>(dim_z));
        }), "dim_x"_a, "dim_z"_a)
        .def_prop_ro("dim_x", &tr::KalmanFilter::dim_x)
        .def_prop_ro("dim_z", &tr::KalmanFilter::dim_z)
        .def_prop_rw(
            "x",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::KalmanFilter&>(self_h);
                return make_writable_view(self_h, self.x().data(), {static_cast<Py_ssize_t>(self.dim_x())});
            },
            [](tr::KalmanFilter& self, nb::handle val) { assign_vec_f64(self.x(), val, "x"); })
        .def_prop_rw(
            "P",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::KalmanFilter&>(self_h);
                const auto nx = static_cast<Py_ssize_t>(self.dim_x());
                return make_writable_view(self_h, self.P().data(), {nx, nx});
            },
            [](tr::KalmanFilter& self, nb::handle val) {
                assign_mat_f64(self.P(), self.dim_x(), self.dim_x(), val, "P");
            })
        .def_prop_rw(
            "F",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::KalmanFilter&>(self_h);
                const auto nx = static_cast<Py_ssize_t>(self.dim_x());
                return make_writable_view(self_h, self.F().data(), {nx, nx});
            },
            [](tr::KalmanFilter& self, nb::handle val) {
                assign_mat_f64(self.F(), self.dim_x(), self.dim_x(), val, "F");
            })
        .def_prop_rw(
            "H",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::KalmanFilter&>(self_h);
                return make_writable_view(
                    self_h, self.H().data(),
                    {static_cast<Py_ssize_t>(self.dim_z()), static_cast<Py_ssize_t>(self.dim_x())});
            },
            [](tr::KalmanFilter& self, nb::handle val) {
                assign_mat_f64(self.H(), self.dim_z(), self.dim_x(), val, "H");
            })
        .def_prop_rw(
            "Q",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::KalmanFilter&>(self_h);
                const auto nx = static_cast<Py_ssize_t>(self.dim_x());
                return make_writable_view(self_h, self.Q().data(), {nx, nx});
            },
            [](tr::KalmanFilter& self, nb::handle val) {
                assign_mat_f64(self.Q(), self.dim_x(), self.dim_x(), val, "Q");
            })
        .def_prop_rw(
            "R",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::KalmanFilter&>(self_h);
                const auto nz = static_cast<Py_ssize_t>(self.dim_z());
                return make_writable_view(self_h, self.R().data(), {nz, nz});
            },
            [](tr::KalmanFilter& self, nb::handle val) {
                assign_mat_f64(self.R(), self.dim_z(), self.dim_z(), val, "R");
            })
        .def("predict", [](tr::KalmanFilter& self, nb::object F_obj, nb::object Q_obj) {
            b::array_t<double, b::array::c_style> f_arr, q_arr;
            const double* f_ptr = nullptr;
            const double* q_ptr = nullptr;
            if (!F_obj.is_none()) {
                f_arr = as_matrix_f64(F_obj, self.dim_x(), self.dim_x(), "F");
                f_ptr = f_arr.data();
            }
            if (!Q_obj.is_none()) {
                q_arr = as_matrix_f64(Q_obj, self.dim_x(), self.dim_x(), "Q");
                q_ptr = q_arr.data();
            }
            {
                nb::gil_scoped_release release;
                self.predict(f_ptr, q_ptr);
            }
            return copy_vec_f64(self.x());
        }, "F"_a = nb::none(), "Q"_a = nb::none())
        .def("update", [](tr::KalmanFilter& self, nb::handle z_obj, nb::object H_obj, nb::object R_obj) {
            auto z_arr = as_vector_f64(z_obj, self.dim_z(), "z");
            b::array_t<double, b::array::c_style> h_arr, r_arr;
            const double* h_ptr = nullptr;
            const double* r_ptr = nullptr;
            if (!H_obj.is_none()) {
                h_arr = as_matrix_f64(H_obj, self.dim_z(), self.dim_x(), "H");
                h_ptr = h_arr.data();
            }
            if (!R_obj.is_none()) {
                r_arr = as_matrix_f64(R_obj, self.dim_z(), self.dim_z(), "R");
                r_ptr = r_arr.data();
            }
            const double* z_ptr = z_arr.data();
            {
                nb::gil_scoped_release release;
                self.update(z_ptr, h_ptr, r_ptr);
            }
            return copy_vec_f64(self.x());
        }, "z"_a, "H"_a = nb::none(), "R"_a = nb::none());

    // 2. ExtendedKalmanFilter
    nb::class_<tr::ExtendedKalmanFilter>(sub, "ExtendedKalmanFilter")
        .def(nb::new_([](Py_ssize_t dim_x, Py_ssize_t dim_z) {
            if (dim_x <= 0 || dim_z <= 0) {
                throw nb::value_error("dim_x and dim_z must be positive");
            }
            return std::make_unique<tr::ExtendedKalmanFilter>(
                static_cast<std::size_t>(dim_x), static_cast<std::size_t>(dim_z));
        }), "dim_x"_a, "dim_z"_a)
        .def_prop_ro("dim_x", &tr::ExtendedKalmanFilter::dim_x)
        .def_prop_ro("dim_z", &tr::ExtendedKalmanFilter::dim_z)
        .def_prop_rw(
            "x",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::ExtendedKalmanFilter&>(self_h);
                return make_writable_view(self_h, self.x().data(), {static_cast<Py_ssize_t>(self.dim_x())});
            },
            [](tr::ExtendedKalmanFilter& self, nb::handle val) { assign_vec_f64(self.x(), val, "x"); })
        .def_prop_rw(
            "P",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::ExtendedKalmanFilter&>(self_h);
                const auto nx = static_cast<Py_ssize_t>(self.dim_x());
                return make_writable_view(self_h, self.P().data(), {nx, nx});
            },
            [](tr::ExtendedKalmanFilter& self, nb::handle val) {
                assign_mat_f64(self.P(), self.dim_x(), self.dim_x(), val, "P");
            })
        .def_prop_rw(
            "Q",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::ExtendedKalmanFilter&>(self_h);
                const auto nx = static_cast<Py_ssize_t>(self.dim_x());
                return make_writable_view(self_h, self.Q().data(), {nx, nx});
            },
            [](tr::ExtendedKalmanFilter& self, nb::handle val) {
                assign_mat_f64(self.Q(), self.dim_x(), self.dim_x(), val, "Q");
            })
        .def_prop_rw(
            "R",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::ExtendedKalmanFilter&>(self_h);
                const auto nz = static_cast<Py_ssize_t>(self.dim_z());
                return make_writable_view(self_h, self.R().data(), {nz, nz});
            },
            [](tr::ExtendedKalmanFilter& self, nb::handle val) {
                assign_mat_f64(self.R(), self.dim_z(), self.dim_z(), val, "R");
            })
        .def("predict", [](tr::ExtendedKalmanFilter& self, nb::object x_next_obj, nb::object F_obj, nb::object Q_obj) {
            nb::object x_val = x_next_obj;
            nb::object F_val = F_obj;
            if (PyCallable_Check(x_next_obj.ptr())) {
                auto x_cur = copy_vec_f64(self.x());
                nb::object res = x_next_obj(x_cur);
                if (F_val.is_none() && nb::isinstance<nb::tuple>(res)) {
                    auto tup = nb::cast<nb::tuple>(res);
                    if (tup.size() != 2) {
                        throw nb::value_error("callable returning tuple must return (x_next, F)");
                    }
                    x_val = tup[0];
                    F_val = tup[1];
                } else {
                    x_val = res;
                }
            }
            if (F_val.is_none()) {
                throw nb::value_error("F must be provided to ExtendedKalmanFilter.predict");
            }
            if (PyCallable_Check(F_val.ptr())) {
                auto x_cur = copy_vec_f64(self.x());
                F_val = F_val(x_cur);
            }
            auto x_arr = as_vector_f64(x_val, self.dim_x(), "x_next");
            auto F_arr = as_matrix_f64(F_val, self.dim_x(), self.dim_x(), "F");
            b::array_t<double, b::array::c_style> q_arr;
            const double* q_ptr = nullptr;
            if (!Q_obj.is_none()) {
                q_arr = as_matrix_f64(Q_obj, self.dim_x(), self.dim_x(), "Q");
                q_ptr = q_arr.data();
            }
            const double* x_ptr = x_arr.data();
            const double* F_ptr = F_arr.data();
            {
                nb::gil_scoped_release release;
                self.predict(x_ptr, F_ptr, q_ptr);
            }
            return copy_vec_f64(self.x());
        }, "x_next"_a, "F"_a = nb::none(), "Q"_a = nb::none())
        .def("update", [](tr::ExtendedKalmanFilter& self, nb::handle z_obj, nb::object h_z_obj, nb::object H_obj, nb::object R_obj) {
            auto z_arr = as_vector_f64(z_obj, self.dim_z(), "z");
            nb::object h_val = h_z_obj;
            nb::object H_val = H_obj;
            if (PyCallable_Check(h_z_obj.ptr())) {
                auto x_cur = copy_vec_f64(self.x());
                nb::object res = h_z_obj(x_cur);
                if (H_val.is_none() && nb::isinstance<nb::tuple>(res)) {
                    auto tup = nb::cast<nb::tuple>(res);
                    if (tup.size() != 2) {
                        throw nb::value_error("callable returning tuple must return (h_z, H)");
                    }
                    h_val = tup[0];
                    H_val = tup[1];
                } else {
                    h_val = res;
                }
            }
            if (H_val.is_none()) {
                throw nb::value_error("H must be provided to ExtendedKalmanFilter.update");
            }
            if (PyCallable_Check(H_val.ptr())) {
                auto x_cur = copy_vec_f64(self.x());
                H_val = H_val(x_cur);
            }
            auto h_arr = as_vector_f64(h_val, self.dim_z(), "h_z");
            auto H_arr = as_matrix_f64(H_val, self.dim_z(), self.dim_x(), "H");
            b::array_t<double, b::array::c_style> r_arr;
            const double* r_ptr = nullptr;
            if (!R_obj.is_none()) {
                r_arr = as_matrix_f64(R_obj, self.dim_z(), self.dim_z(), "R");
                r_ptr = r_arr.data();
            }
            const double* z_ptr = z_arr.data();
            const double* hz_ptr = h_arr.data();
            const double* H_ptr = H_arr.data();
            {
                nb::gil_scoped_release release;
                self.update(z_ptr, hz_ptr, H_ptr, r_ptr);
            }
            return copy_vec_f64(self.x());
        }, "z"_a, "h_z"_a, "H"_a = nb::none(), "R"_a = nb::none());

    // 3. UnscentedKalmanFilter
    nb::class_<tr::UnscentedKalmanFilter>(sub, "UnscentedKalmanFilter")
        .def(nb::new_([](Py_ssize_t dim_x, Py_ssize_t dim_z, double alpha, double beta, double kappa) {
            if (dim_x <= 0 || dim_z <= 0) {
                throw nb::value_error("dim_x and dim_z must be positive");
            }
            return std::make_unique<tr::UnscentedKalmanFilter>(
                static_cast<std::size_t>(dim_x), static_cast<std::size_t>(dim_z), alpha, beta, kappa);
        }), "dim_x"_a, "dim_z"_a, "alpha"_a = 1e-3, "beta"_a = 2.0, "kappa"_a = 0.0)
        .def_prop_ro("dim_x", &tr::UnscentedKalmanFilter::dim_x)
        .def_prop_ro("dim_z", &tr::UnscentedKalmanFilter::dim_z)
        .def_prop_ro("alpha", &tr::UnscentedKalmanFilter::alpha)
        .def_prop_ro("beta", &tr::UnscentedKalmanFilter::beta)
        .def_prop_ro("kappa", &tr::UnscentedKalmanFilter::kappa)
        .def_prop_ro("Wm", [](const tr::UnscentedKalmanFilter& self) { return copy_vec_f64(self.Wm()); })
        .def_prop_ro("Wc", [](const tr::UnscentedKalmanFilter& self) { return copy_vec_f64(self.Wc()); })
        .def_prop_rw(
            "x",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::UnscentedKalmanFilter&>(self_h);
                return make_writable_view(self_h, self.x().data(), {static_cast<Py_ssize_t>(self.dim_x())});
            },
            [](tr::UnscentedKalmanFilter& self, nb::handle val) { assign_vec_f64(self.x(), val, "x"); })
        .def_prop_rw(
            "P",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::UnscentedKalmanFilter&>(self_h);
                const auto nx = static_cast<Py_ssize_t>(self.dim_x());
                return make_writable_view(self_h, self.P().data(), {nx, nx});
            },
            [](tr::UnscentedKalmanFilter& self, nb::handle val) {
                assign_mat_f64(self.P(), self.dim_x(), self.dim_x(), val, "P");
            })
        .def_prop_rw(
            "Q",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::UnscentedKalmanFilter&>(self_h);
                const auto nx = static_cast<Py_ssize_t>(self.dim_x());
                return make_writable_view(self_h, self.Q().data(), {nx, nx});
            },
            [](tr::UnscentedKalmanFilter& self, nb::handle val) {
                assign_mat_f64(self.Q(), self.dim_x(), self.dim_x(), val, "Q");
            })
        .def_prop_rw(
            "R",
            [](nb::handle self_h) {
                auto& self = nb::cast<tr::UnscentedKalmanFilter&>(self_h);
                const auto nz = static_cast<Py_ssize_t>(self.dim_z());
                return make_writable_view(self_h, self.R().data(), {nz, nz});
            },
            [](tr::UnscentedKalmanFilter& self, nb::handle val) {
                assign_mat_f64(self.R(), self.dim_z(), self.dim_z(), val, "R");
            })
        .def("sigma_points", [](const tr::UnscentedKalmanFilter& self) {
            std::vector<double> sigmas;
            {
                nb::gil_scoped_release release;
                sigmas = self.sigma_points();
            }
            const auto ns = static_cast<Py_ssize_t>(self.num_sigma_points());
            const auto nx = static_cast<Py_ssize_t>(self.dim_x());
            auto out = b::alloc_c_array<double>({ns, nx});
            std::memcpy(out.mutable_data(), sigmas.data(), sigmas.size() * sizeof(double));
            return out;
        })
        .def("predict_from_sigma_points", [](tr::UnscentedKalmanFilter& self, nb::handle sigmas_f_obj, nb::object Q_obj) {
            auto sf_arr = as_matrix_f64(sigmas_f_obj, self.num_sigma_points(), self.dim_x(), "sigmas_f");
            b::array_t<double, b::array::c_style> q_arr;
            const double* q_ptr = nullptr;
            if (!Q_obj.is_none()) {
                q_arr = as_matrix_f64(Q_obj, self.dim_x(), self.dim_x(), "Q");
                q_ptr = q_arr.data();
            }
            const double* sf_ptr = sf_arr.data();
            {
                nb::gil_scoped_release release;
                self.predict_from_sigma_points(sf_ptr, q_ptr);
            }
            return copy_vec_f64(self.x());
        }, "sigmas_f"_a, "Q"_a = nb::none())
        .def("update_from_sigma_points", [](tr::UnscentedKalmanFilter& self, nb::handle z_obj,
                                            nb::handle sigmas_h_obj, nb::object R_obj, nb::object sigmas_x_obj) {
            auto z_arr = as_vector_f64(z_obj, self.dim_z(), "z");
            auto sh_arr = as_matrix_f64(sigmas_h_obj, self.num_sigma_points(), self.dim_z(), "sigmas_h");
            b::array_t<double, b::array::c_style> r_arr, sx_arr;
            const double* r_ptr = nullptr;
            const double* sx_ptr = nullptr;
            if (!R_obj.is_none()) {
                r_arr = as_matrix_f64(R_obj, self.dim_z(), self.dim_z(), "R");
                r_ptr = r_arr.data();
            }
            if (!sigmas_x_obj.is_none()) {
                sx_arr = as_matrix_f64(sigmas_x_obj, self.num_sigma_points(), self.dim_x(), "sigmas_x");
                sx_ptr = sx_arr.data();
            }
            const double* z_ptr = z_arr.data();
            const double* sh_ptr = sh_arr.data();
            {
                nb::gil_scoped_release release;
                self.update_from_sigma_points(z_ptr, sh_ptr, r_ptr, sx_ptr);
            }
            return copy_vec_f64(self.x());
        }, "z"_a, "sigmas_h"_a, "R"_a = nb::none(), "sigmas_x"_a = nb::none())
        .def("predict", [](tr::UnscentedKalmanFilter& self, nb::object fx, nb::object Q_obj) {
            if (!PyCallable_Check(fx.ptr())) {
                throw nb::type_error("fx must be a callable mapping state vector (dim_x,) -> (dim_x,)");
            }
            std::vector<double> sigmas;
            {
                nb::gil_scoped_release release;
                sigmas = self.sigma_points();
            }
            const std::size_t ns = self.num_sigma_points();
            const std::size_t nx = self.dim_x();
            std::vector<double> sigmas_f(ns * nx);
            for (std::size_t i = 0; i < ns; ++i) {
                auto s_in = b::alloc_c_array<double>({static_cast<Py_ssize_t>(nx)});
                std::memcpy(s_in.mutable_data(), sigmas.data() + i * nx, nx * sizeof(double));
                nb::object res = fx(s_in);
                auto s_out = as_vector_f64(res, nx, "fx(sigma)");
                std::memcpy(sigmas_f.data() + i * nx, s_out.data(), nx * sizeof(double));
            }
            b::array_t<double, b::array::c_style> q_arr;
            const double* q_ptr = nullptr;
            if (!Q_obj.is_none()) {
                q_arr = as_matrix_f64(Q_obj, nx, nx, "Q");
                q_ptr = q_arr.data();
            }
            {
                nb::gil_scoped_release release;
                self.predict_from_sigma_points(sigmas_f.data(), q_ptr);
            }
            return copy_vec_f64(self.x());
        }, "fx"_a, "Q"_a = nb::none())
        .def("update", [](tr::UnscentedKalmanFilter& self, nb::handle z_obj, nb::object hx, nb::object R_obj) {
            if (!PyCallable_Check(hx.ptr())) {
                throw nb::type_error("hx must be a callable mapping state vector (dim_x,) -> (dim_z,)");
            }
            auto z_arr = as_vector_f64(z_obj, self.dim_z(), "z");
            std::vector<double> sigmas;
            {
                nb::gil_scoped_release release;
                sigmas = self.sigma_points();
            }
            const std::size_t ns = self.num_sigma_points();
            const std::size_t nx = self.dim_x();
            const std::size_t nz = self.dim_z();
            std::vector<double> sigmas_h(ns * nz);
            for (std::size_t i = 0; i < ns; ++i) {
                auto s_in = b::alloc_c_array<double>({static_cast<Py_ssize_t>(nx)});
                std::memcpy(s_in.mutable_data(), sigmas.data() + i * nx, nx * sizeof(double));
                nb::object res = hx(s_in);
                auto h_out = as_vector_f64(res, nz, "hx(sigma)");
                std::memcpy(sigmas_h.data() + i * nz, h_out.data(), nz * sizeof(double));
            }
            b::array_t<double, b::array::c_style> r_arr;
            const double* r_ptr = nullptr;
            if (!R_obj.is_none()) {
                r_arr = as_matrix_f64(R_obj, nz, nz, "R");
                r_ptr = r_arr.data();
            }
            const double* z_ptr = z_arr.data();
            {
                nb::gil_scoped_release release;
                self.update_from_sigma_points(z_ptr, sigmas_h.data(), r_ptr, sigmas.data());
            }
            return copy_vec_f64(self.x());
        }, "z"_a, "hx"_a, "R"_a = nb::none());

    // 4. BackgroundSubtractorMOG2
    nb::class_<tr::BackgroundSubtractorMOG2>(sub, "BackgroundSubtractorMOG2")
        .def(nb::new_([](int history, double var_threshold, bool detect_shadows) {
            return std::make_unique<tr::BackgroundSubtractorMOG2>(history, var_threshold, detect_shadows);
        }), "history"_a = 500, "var_threshold"_a = 16.0, "detect_shadows"_a = true)
        .def_prop_ro("history", &tr::BackgroundSubtractorMOG2::history)
        .def_prop_ro("var_threshold", &tr::BackgroundSubtractorMOG2::var_threshold)
        .def_prop_ro("detect_shadows", &tr::BackgroundSubtractorMOG2::detect_shadows)
        .def("apply", [](tr::BackgroundSubtractorMOG2& self, nb::handle image, double learning_rate) {
            return py_bgsub_apply(self, image, learning_rate);
        }, "image"_a, "learning_rate"_a = -1.0)
        .def("get_background_image", [](const tr::BackgroundSubtractorMOG2& self) {
            return py_bgsub_get_bg(self);
        });

    // 5. BackgroundSubtractorKNN
    nb::class_<tr::BackgroundSubtractorKNN>(sub, "BackgroundSubtractorKNN")
        .def(nb::new_([](int history, double dist2_threshold, bool detect_shadows, int n_samples, int knn_samples) {
            return std::make_unique<tr::BackgroundSubtractorKNN>(
                history, dist2_threshold, detect_shadows, n_samples, knn_samples);
        }), "history"_a = 500, "dist2_threshold"_a = 400.0, "detect_shadows"_a = true,
            "n_samples"_a = 20, "knn_samples"_a = 2)
        .def_prop_ro("history", &tr::BackgroundSubtractorKNN::history)
        .def_prop_ro("dist2_threshold", &tr::BackgroundSubtractorKNN::dist2_threshold)
        .def_prop_ro("detect_shadows", &tr::BackgroundSubtractorKNN::detect_shadows)
        .def_prop_ro("n_samples", &tr::BackgroundSubtractorKNN::n_samples)
        .def_prop_ro("knn_samples", &tr::BackgroundSubtractorKNN::knn_samples)
        .def("apply", [](tr::BackgroundSubtractorKNN& self, nb::handle image, double learning_rate) {
            return py_bgsub_apply(self, image, learning_rate);
        }, "image"_a, "learning_rate"_a = -1.0)
        .def("get_background_image", [](const tr::BackgroundSubtractorKNN& self) {
            return py_bgsub_get_bg(self);
        });

    nb::list all;
    for (const char* name : {
             "KalmanFilter",
             "ExtendedKalmanFilter",
             "UnscentedKalmanFilter",
             "BackgroundSubtractorMOG2",
             "BackgroundSubtractorKNN"}) {
        all.append(name);
    }
    bind_corr_tracking(sub, all);
    bind_mot_video_tracking(sub, all);
    sub.attr("__all__") = all;
}

void bind_spatial_assignment(nb::module_& sub, nb::list& names) {
    sub.def("linear_sum_assignment", &py_linear_sum_assignment,
            "cost_matrix"_a, "maximize"_a = false);
    names.append("linear_sum_assignment");
}
