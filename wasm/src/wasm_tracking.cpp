#include "wasm_ndarray.hpp"
#include "slimcv/tracking.hpp"

#include <emscripten/bind.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::wasm::tracking {
namespace tr = slimcv::tracking;
namespace sp = slimcv::spatial;

namespace {

WasmArray vec_to_wasm(const std::vector<double>& v) {
    WasmArray out = WasmArray::create<double>({v.size()});
    if (!v.empty()) {
        std::memcpy(out.mut_ptr<double>(), v.data(), v.size() * sizeof(double));
    }
    return out;
}

WasmArray mat_to_wasm(const std::vector<double>& m, std::size_t rows, std::size_t cols) {
    WasmArray out = WasmArray::create<double>({rows, cols});
    if (!m.empty()) {
        std::memcpy(out.mut_ptr<double>(), m.data(), m.size() * sizeof(double));
    }
    return out;
}

void ensure_real_numeric(const WasmInputView& v, const char* name) {
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument(std::string(name) + " must have a real numeric dtype");
    }
}

std::vector<double> read_vec_f64(std::uintptr_t ptr, int dt, const std::vector<double>& sh,
                                 std::size_t expected_len, const char* name) {
    auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    ensure_real_numeric(v, name);
    const bool ok_1d = (v.shape.size() == 1 && v.shape[0] == expected_len);
    const bool ok_col = (v.shape.size() == 2 && v.shape[0] == expected_len && v.shape[1] == 1);
    if (!ok_1d && !ok_col) {
        throw std::invalid_argument(std::string(name) + " has unexpected vector shape");
    }
    auto out = view_as_const<double>(v);
    return std::vector<double>(out.begin(), out.end());
}

std::vector<double> read_mat_f64(std::uintptr_t ptr, int dt, const std::vector<double>& sh,
                                 std::size_t rows, std::size_t cols, const char* name) {
    auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    ensure_real_numeric(v, name);
    if (v.shape.size() != 2 || v.shape[0] != rows || v.shape[1] != cols) {
        throw std::invalid_argument(std::string(name) + " has unexpected matrix shape");
    }
    auto out = view_as_const<double>(v);
    return std::vector<double>(out.begin(), out.end());
}

template <typename BgSub>
WasmArray wasm_bgsub_apply(BgSub& self, std::uintptr_t ptr, int dt, const std::vector<double>& sh,
                           double learning_rate) {
    auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    ensure_real_numeric(v, "image");
    if (v.shape.size() != 2 && v.shape.size() != 3) {
        throw std::invalid_argument("image must be a 2D (H, W) or 3D (H, W, C) array");
    }
    const std::size_t h = v.shape[0];
    const std::size_t w = v.shape[1];
    const std::size_t c = v.shape.size() == 2 ? std::size_t{1} : v.shape[2];
    if (h == 0 || w == 0 || c == 0) {
        throw std::invalid_argument("image dimensions must be positive");
    }

    WasmArray out = WasmArray::create<std::uint8_t>({h, w});
    std::uint8_t* out_ptr = out.mut_ptr<std::uint8_t>();

    if (v.dtype == WasmDType::UInt8) {
        self.apply(v.as_typed<std::uint8_t>(), h, w, c, out_ptr, learning_rate);
    } else if (v.dtype == WasmDType::Float32) {
        self.apply(v.as_typed<float>(), h, w, c, out_ptr, learning_rate);
    } else {
        auto f64 = view_as_const<double>(v);
        self.apply(f64.data(), h, w, c, out_ptr, learning_rate);
    }
    return out;
}

template <typename BgSub>
WasmArray wasm_bgsub_get_bg(const BgSub& self) {
    if (!self.initialized()) {
        throw std::runtime_error("background model has not processed any frames yet");
    }
    const std::size_t h = self.height();
    const std::size_t w = self.width();
    const std::size_t c = self.channels();
    WasmArray out = (c == 1)
        ? WasmArray::create<std::uint8_t>({h, w})
        : WasmArray::create<std::uint8_t>({h, w, c});
    self.get_background_image(out.mut_ptr<std::uint8_t>());
    return out;
}

} // namespace

class WasmKalmanFilter {
public:
    WasmKalmanFilter(int dim_x, int dim_z) {
        if (dim_x <= 0 || dim_z <= 0) {
            throw std::invalid_argument("dim_x and dim_z must be positive");
        }
        kf_ = std::make_unique<tr::KalmanFilter>(
            static_cast<std::size_t>(dim_x), static_cast<std::size_t>(dim_z));
    }

    int dim_x() const { return static_cast<int>(kf_->dim_x()); }
    int dim_z() const { return static_cast<int>(kf_->dim_z()); }

    WasmArray get_x() const { return vec_to_wasm(kf_->x()); }
    void set_x(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        kf_->x() = read_vec_f64(ptr, dt, sh, kf_->dim_x(), "x");
    }

    WasmArray get_P() const { return mat_to_wasm(kf_->P(), kf_->dim_x(), kf_->dim_x()); }
    void set_P(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        kf_->P() = read_mat_f64(ptr, dt, sh, kf_->dim_x(), kf_->dim_x(), "P");
    }

    WasmArray get_F() const { return mat_to_wasm(kf_->F(), kf_->dim_x(), kf_->dim_x()); }
    void set_F(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        kf_->F() = read_mat_f64(ptr, dt, sh, kf_->dim_x(), kf_->dim_x(), "F");
    }

    WasmArray get_H() const { return mat_to_wasm(kf_->H(), kf_->dim_z(), kf_->dim_x()); }
    void set_H(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        kf_->H() = read_mat_f64(ptr, dt, sh, kf_->dim_z(), kf_->dim_x(), "H");
    }

    WasmArray get_Q() const { return mat_to_wasm(kf_->Q(), kf_->dim_x(), kf_->dim_x()); }
    void set_Q(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        kf_->Q() = read_mat_f64(ptr, dt, sh, kf_->dim_x(), kf_->dim_x(), "Q");
    }

    WasmArray get_R() const { return mat_to_wasm(kf_->R(), kf_->dim_z(), kf_->dim_z()); }
    void set_R(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        kf_->R() = read_mat_f64(ptr, dt, sh, kf_->dim_z(), kf_->dim_z(), "R");
    }

    WasmArray predict(std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh,
                      std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh) {
        std::vector<double> f_vec, q_vec;
        const double* fp = nullptr;
        const double* qp = nullptr;
        if (f_dt >= 0) {
            f_vec = read_mat_f64(f_ptr, f_dt, f_sh, kf_->dim_x(), kf_->dim_x(), "F");
            fp = f_vec.data();
        }
        if (q_dt >= 0) {
            q_vec = read_mat_f64(q_ptr, q_dt, q_sh, kf_->dim_x(), kf_->dim_x(), "Q");
            qp = q_vec.data();
        }
        kf_->predict(fp, qp);
        return vec_to_wasm(kf_->x());
    }

    WasmArray update(std::uintptr_t z_ptr, int z_dt, const std::vector<double>& z_sh,
                     std::uintptr_t h_ptr, int h_dt, const std::vector<double>& h_sh,
                     std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh) {
        auto z_vec = read_vec_f64(z_ptr, z_dt, z_sh, kf_->dim_z(), "z");
        std::vector<double> h_vec, r_vec;
        const double* hp = nullptr;
        const double* rp = nullptr;
        if (h_dt >= 0) {
            h_vec = read_mat_f64(h_ptr, h_dt, h_sh, kf_->dim_z(), kf_->dim_x(), "H");
            hp = h_vec.data();
        }
        if (r_dt >= 0) {
            r_vec = read_mat_f64(r_ptr, r_dt, r_sh, kf_->dim_z(), kf_->dim_z(), "R");
            rp = r_vec.data();
        }
        kf_->update(z_vec.data(), hp, rp);
        return vec_to_wasm(kf_->x());
    }

private:
    std::unique_ptr<tr::KalmanFilter> kf_;
};

class WasmExtendedKalmanFilter {
public:
    WasmExtendedKalmanFilter(int dim_x, int dim_z) {
        if (dim_x <= 0 || dim_z <= 0) {
            throw std::invalid_argument("dim_x and dim_z must be positive");
        }
        ekf_ = std::make_unique<tr::ExtendedKalmanFilter>(
            static_cast<std::size_t>(dim_x), static_cast<std::size_t>(dim_z));
    }

    int dim_x() const { return static_cast<int>(ekf_->dim_x()); }
    int dim_z() const { return static_cast<int>(ekf_->dim_z()); }

    WasmArray get_x() const { return vec_to_wasm(ekf_->x()); }
    void set_x(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        ekf_->x() = read_vec_f64(ptr, dt, sh, ekf_->dim_x(), "x");
    }

    WasmArray get_P() const { return mat_to_wasm(ekf_->P(), ekf_->dim_x(), ekf_->dim_x()); }
    void set_P(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        ekf_->P() = read_mat_f64(ptr, dt, sh, ekf_->dim_x(), ekf_->dim_x(), "P");
    }

    WasmArray get_Q() const { return mat_to_wasm(ekf_->Q(), ekf_->dim_x(), ekf_->dim_x()); }
    void set_Q(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        ekf_->Q() = read_mat_f64(ptr, dt, sh, ekf_->dim_x(), ekf_->dim_x(), "Q");
    }

    WasmArray get_R() const { return mat_to_wasm(ekf_->R(), ekf_->dim_z(), ekf_->dim_z()); }
    void set_R(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        ekf_->R() = read_mat_f64(ptr, dt, sh, ekf_->dim_z(), ekf_->dim_z(), "R");
    }

    WasmArray predict(std::uintptr_t x_ptr, int x_dt, const std::vector<double>& x_sh,
                      std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh,
                      std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh) {
        auto x_vec = read_vec_f64(x_ptr, x_dt, x_sh, ekf_->dim_x(), "x_next");
        auto f_vec = read_mat_f64(f_ptr, f_dt, f_sh, ekf_->dim_x(), ekf_->dim_x(), "F");
        std::vector<double> q_vec;
        const double* qp = nullptr;
        if (q_dt >= 0) {
            q_vec = read_mat_f64(q_ptr, q_dt, q_sh, ekf_->dim_x(), ekf_->dim_x(), "Q");
            qp = q_vec.data();
        }
        ekf_->predict(x_vec.data(), f_vec.data(), qp);
        return vec_to_wasm(ekf_->x());
    }

    WasmArray update(std::uintptr_t z_ptr, int z_dt, const std::vector<double>& z_sh,
                     std::uintptr_t hz_ptr, int hz_dt, const std::vector<double>& hz_sh,
                     std::uintptr_t h_ptr, int h_dt, const std::vector<double>& h_sh,
                     std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh) {
        auto z_vec = read_vec_f64(z_ptr, z_dt, z_sh, ekf_->dim_z(), "z");
        auto hz_vec = read_vec_f64(hz_ptr, hz_dt, hz_sh, ekf_->dim_z(), "h_z");
        auto h_vec = read_mat_f64(h_ptr, h_dt, h_sh, ekf_->dim_z(), ekf_->dim_x(), "H");
        std::vector<double> r_vec;
        const double* rp = nullptr;
        if (r_dt >= 0) {
            r_vec = read_mat_f64(r_ptr, r_dt, r_sh, ekf_->dim_z(), ekf_->dim_z(), "R");
            rp = r_vec.data();
        }
        ekf_->update(z_vec.data(), hz_vec.data(), h_vec.data(), rp);
        return vec_to_wasm(ekf_->x());
    }

private:
    std::unique_ptr<tr::ExtendedKalmanFilter> ekf_;
};

class WasmUnscentedKalmanFilter {
public:
    WasmUnscentedKalmanFilter(int dim_x, int dim_z, double alpha, double beta, double kappa) {
        if (dim_x <= 0 || dim_z <= 0) {
            throw std::invalid_argument("dim_x and dim_z must be positive");
        }
        ukf_ = std::make_unique<tr::UnscentedKalmanFilter>(
            static_cast<std::size_t>(dim_x), static_cast<std::size_t>(dim_z), alpha, beta, kappa);
    }

    int dim_x() const { return static_cast<int>(ukf_->dim_x()); }
    int dim_z() const { return static_cast<int>(ukf_->dim_z()); }
    double alpha() const { return ukf_->alpha(); }
    double beta() const { return ukf_->beta(); }
    double kappa() const { return ukf_->kappa(); }
    WasmArray get_Wm() const { return vec_to_wasm(ukf_->Wm()); }
    WasmArray get_Wc() const { return vec_to_wasm(ukf_->Wc()); }

    WasmArray get_x() const { return vec_to_wasm(ukf_->x()); }
    void set_x(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        ukf_->x() = read_vec_f64(ptr, dt, sh, ukf_->dim_x(), "x");
    }

    WasmArray get_P() const { return mat_to_wasm(ukf_->P(), ukf_->dim_x(), ukf_->dim_x()); }
    void set_P(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        ukf_->P() = read_mat_f64(ptr, dt, sh, ukf_->dim_x(), ukf_->dim_x(), "P");
    }

    WasmArray get_Q() const { return mat_to_wasm(ukf_->Q(), ukf_->dim_x(), ukf_->dim_x()); }
    void set_Q(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        ukf_->Q() = read_mat_f64(ptr, dt, sh, ukf_->dim_x(), ukf_->dim_x(), "Q");
    }

    WasmArray get_R() const { return mat_to_wasm(ukf_->R(), ukf_->dim_z(), ukf_->dim_z()); }
    void set_R(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        ukf_->R() = read_mat_f64(ptr, dt, sh, ukf_->dim_z(), ukf_->dim_z(), "R");
    }

    WasmArray sigma_points() const {
        const auto s = ukf_->sigma_points();
        return mat_to_wasm(s, ukf_->num_sigma_points(), ukf_->dim_x());
    }

    WasmArray predict_from_sigma_points(
        std::uintptr_t sf_ptr, int sf_dt, const std::vector<double>& sf_sh,
        std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh) {
        auto sf = read_mat_f64(sf_ptr, sf_dt, sf_sh, ukf_->num_sigma_points(), ukf_->dim_x(), "sigmas_f");
        std::vector<double> q_vec;
        const double* qp = nullptr;
        if (q_dt >= 0) {
            q_vec = read_mat_f64(q_ptr, q_dt, q_sh, ukf_->dim_x(), ukf_->dim_x(), "Q");
            qp = q_vec.data();
        }
        ukf_->predict_from_sigma_points(sf.data(), qp);
        return vec_to_wasm(ukf_->x());
    }

    WasmArray update_from_sigma_points(
        std::uintptr_t z_ptr, int z_dt, const std::vector<double>& z_sh,
        std::uintptr_t sh_ptr, int sh_dt, const std::vector<double>& sh_sh,
        std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh,
        std::uintptr_t sx_ptr, int sx_dt, const std::vector<double>& sx_sh) {
        auto z_vec = read_vec_f64(z_ptr, z_dt, z_sh, ukf_->dim_z(), "z");
        auto sh_vec = read_mat_f64(sh_ptr, sh_dt, sh_sh, ukf_->num_sigma_points(), ukf_->dim_z(), "sigmas_h");
        std::vector<double> r_vec, sx_vec;
        const double* rp = nullptr;
        const double* sxp = nullptr;
        if (r_dt >= 0) {
            r_vec = read_mat_f64(r_ptr, r_dt, r_sh, ukf_->dim_z(), ukf_->dim_z(), "R");
            rp = r_vec.data();
        }
        if (sx_dt >= 0) {
            sx_vec = read_mat_f64(sx_ptr, sx_dt, sx_sh, ukf_->num_sigma_points(), ukf_->dim_x(), "sigmas_x");
            sxp = sx_vec.data();
        }
        ukf_->update_from_sigma_points(z_vec.data(), sh_vec.data(), rp, sxp);
        return vec_to_wasm(ukf_->x());
    }

private:
    std::unique_ptr<tr::UnscentedKalmanFilter> ukf_;
};

class WasmBackgroundSubtractorMOG2 {
public:
    WasmBackgroundSubtractorMOG2(int history, double var_threshold, bool detect_shadows)
        : mog2_(std::make_unique<tr::BackgroundSubtractorMOG2>(history, var_threshold, detect_shadows)) {}

    int history() const { return mog2_->history(); }
    double var_threshold() const { return mog2_->var_threshold(); }
    bool detect_shadows() const { return mog2_->detect_shadows(); }

    WasmArray apply(std::uintptr_t ptr, int dt, const std::vector<double>& sh, double learning_rate) {
        return wasm_bgsub_apply(*mog2_, ptr, dt, sh, learning_rate);
    }

    WasmArray get_background_image() const {
        return wasm_bgsub_get_bg(*mog2_);
    }

private:
    std::unique_ptr<tr::BackgroundSubtractorMOG2> mog2_;
};

class WasmBackgroundSubtractorKNN {
public:
    WasmBackgroundSubtractorKNN(int history, double dist2_threshold, bool detect_shadows,
                                int n_samples, int knn_samples)
        : knn_(std::make_unique<tr::BackgroundSubtractorKNN>(
              history, dist2_threshold, detect_shadows, n_samples, knn_samples)) {}

    int history() const { return knn_->history(); }
    double dist2_threshold() const { return knn_->dist2_threshold(); }
    bool detect_shadows() const { return knn_->detect_shadows(); }
    int n_samples() const { return knn_->n_samples(); }
    int knn_samples() const { return knn_->knn_samples(); }

    WasmArray apply(std::uintptr_t ptr, int dt, const std::vector<double>& sh, double learning_rate) {
        return wasm_bgsub_apply(*knn_, ptr, dt, sh, learning_rate);
    }

    WasmArray get_background_image() const {
        return wasm_bgsub_get_bg(*knn_);
    }

private:
    std::unique_ptr<tr::BackgroundSubtractorKNN> knn_;
};

std::vector<WasmArray> spatial_linear_sum_assignment(
    std::uintptr_t cost_ptr, int cost_dt, const std::vector<double>& cost_sh, bool maximize) {
    auto v = WasmInputView::from_wasm_heap(cost_ptr, cost_dt, cost_sh);
    ensure_real_numeric(v, "cost_matrix");
    if (v.shape.size() != 2) {
        throw std::invalid_argument("cost_matrix must be a 2D array");
    }
    const std::size_t nr = v.shape[0];
    const std::size_t nc = v.shape[1];

    sp::LinearSumAssignmentResult res;
    if (v.dtype == WasmDType::Float32) {
        res = sp::linear_sum_assignment(v.as_typed<float>(), nr, nc, maximize);
    } else {
        auto f64 = view_as_const<double>(v);
        res = sp::linear_sum_assignment(f64.data(), nr, nc, maximize);
    }

    const std::size_t k = res.row_ind.size();
    WasmArray row_out = WasmArray::create<std::int32_t>({k});
    WasmArray col_out = WasmArray::create<std::int32_t>({k});
    auto* rp = row_out.mut_ptr<std::int32_t>();
    auto* cp = col_out.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < k; ++i) {
        rp[i] = static_cast<std::int32_t>(res.row_ind[i]);
        cp[i] = static_cast<std::int32_t>(res.col_ind[i]);
    }
    std::vector<WasmArray> out;
    out.push_back(std::move(row_out));
    out.push_back(std::move(col_out));
    return out;
}

} // namespace slimcv::wasm::tracking

EMSCRIPTEN_BINDINGS(slimcv_tracking) {
    using namespace emscripten;
    using namespace slimcv::wasm::tracking;

    class_<WasmKalmanFilter>("TrackingKalmanFilter")
        .constructor<int, int>()
        .function("dimX", &WasmKalmanFilter::dim_x)
        .function("dimZ", &WasmKalmanFilter::dim_z)
        .function("getX", &WasmKalmanFilter::get_x)
        .function("setX", &WasmKalmanFilter::set_x)
        .function("getP", &WasmKalmanFilter::get_P)
        .function("setP", &WasmKalmanFilter::set_P)
        .function("getF", &WasmKalmanFilter::get_F)
        .function("setF", &WasmKalmanFilter::set_F)
        .function("getH", &WasmKalmanFilter::get_H)
        .function("setH", &WasmKalmanFilter::set_H)
        .function("getQ", &WasmKalmanFilter::get_Q)
        .function("setQ", &WasmKalmanFilter::set_Q)
        .function("getR", &WasmKalmanFilter::get_R)
        .function("setR", &WasmKalmanFilter::set_R)
        .function("predict", &WasmKalmanFilter::predict)
        .function("update", &WasmKalmanFilter::update);

    class_<WasmExtendedKalmanFilter>("TrackingExtendedKalmanFilter")
        .constructor<int, int>()
        .function("dimX", &WasmExtendedKalmanFilter::dim_x)
        .function("dimZ", &WasmExtendedKalmanFilter::dim_z)
        .function("getX", &WasmExtendedKalmanFilter::get_x)
        .function("setX", &WasmExtendedKalmanFilter::set_x)
        .function("getP", &WasmExtendedKalmanFilter::get_P)
        .function("setP", &WasmExtendedKalmanFilter::set_P)
        .function("getQ", &WasmExtendedKalmanFilter::get_Q)
        .function("setQ", &WasmExtendedKalmanFilter::set_Q)
        .function("getR", &WasmExtendedKalmanFilter::get_R)
        .function("setR", &WasmExtendedKalmanFilter::set_R)
        .function("predict", &WasmExtendedKalmanFilter::predict)
        .function("update", &WasmExtendedKalmanFilter::update);

    class_<WasmUnscentedKalmanFilter>("TrackingUnscentedKalmanFilter")
        .constructor<int, int, double, double, double>()
        .function("dimX", &WasmUnscentedKalmanFilter::dim_x)
        .function("dimZ", &WasmUnscentedKalmanFilter::dim_z)
        .function("alpha", &WasmUnscentedKalmanFilter::alpha)
        .function("beta", &WasmUnscentedKalmanFilter::beta)
        .function("kappa", &WasmUnscentedKalmanFilter::kappa)
        .function("getWm", &WasmUnscentedKalmanFilter::get_Wm)
        .function("getWc", &WasmUnscentedKalmanFilter::get_Wc)
        .function("getX", &WasmUnscentedKalmanFilter::get_x)
        .function("setX", &WasmUnscentedKalmanFilter::set_x)
        .function("getP", &WasmUnscentedKalmanFilter::get_P)
        .function("setP", &WasmUnscentedKalmanFilter::set_P)
        .function("getQ", &WasmUnscentedKalmanFilter::get_Q)
        .function("setQ", &WasmUnscentedKalmanFilter::set_Q)
        .function("getR", &WasmUnscentedKalmanFilter::get_R)
        .function("setR", &WasmUnscentedKalmanFilter::set_R)
        .function("sigmaPoints", &WasmUnscentedKalmanFilter::sigma_points)
        .function("predictFromSigmaPoints", &WasmUnscentedKalmanFilter::predict_from_sigma_points)
        .function("updateFromSigmaPoints", &WasmUnscentedKalmanFilter::update_from_sigma_points);

    class_<WasmBackgroundSubtractorMOG2>("TrackingBackgroundSubtractorMOG2")
        .constructor<int, double, bool>()
        .function("history", &WasmBackgroundSubtractorMOG2::history)
        .function("varThreshold", &WasmBackgroundSubtractorMOG2::var_threshold)
        .function("detectShadows", &WasmBackgroundSubtractorMOG2::detect_shadows)
        .function("apply", &WasmBackgroundSubtractorMOG2::apply)
        .function("getBackgroundImage", &WasmBackgroundSubtractorMOG2::get_background_image);

    class_<WasmBackgroundSubtractorKNN>("TrackingBackgroundSubtractorKNN")
        .constructor<int, double, bool, int, int>()
        .function("history", &WasmBackgroundSubtractorKNN::history)
        .function("dist2Threshold", &WasmBackgroundSubtractorKNN::dist2_threshold)
        .function("detectShadows", &WasmBackgroundSubtractorKNN::detect_shadows)
        .function("nSamples", &WasmBackgroundSubtractorKNN::n_samples)
        .function("knnSamples", &WasmBackgroundSubtractorKNN::knn_samples)
        .function("apply", &WasmBackgroundSubtractorKNN::apply)
        .function("getBackgroundImage", &WasmBackgroundSubtractorKNN::get_background_image);

    function("spatial_linear_sum_assignment", &spatial_linear_sum_assignment);
}
