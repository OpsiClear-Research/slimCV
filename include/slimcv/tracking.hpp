#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv::tracking {

class KalmanFilter {
public:
    KalmanFilter(std::size_t dim_x, std::size_t dim_z);

    std::size_t dim_x() const noexcept { return dim_x_; }
    std::size_t dim_z() const noexcept { return dim_z_; }

    std::vector<double>& x() noexcept { return x_; }
    const std::vector<double>& x() const noexcept { return x_; }

    std::vector<double>& P() noexcept { return P_; }
    const std::vector<double>& P() const noexcept { return P_; }

    std::vector<double>& F() noexcept { return F_; }
    const std::vector<double>& F() const noexcept { return F_; }

    std::vector<double>& H() noexcept { return H_; }
    const std::vector<double>& H() const noexcept { return H_; }

    std::vector<double>& Q() noexcept { return Q_; }
    const std::vector<double>& Q() const noexcept { return Q_; }

    std::vector<double>& R() noexcept { return R_; }
    const std::vector<double>& R() const noexcept { return R_; }

    void predict(const double* F_override = nullptr, const double* Q_override = nullptr);
    void update(const double* z, const double* H_override = nullptr, const double* R_override = nullptr);

private:
    std::size_t dim_x_;
    std::size_t dim_z_;
    std::vector<double> x_;
    std::vector<double> P_;
    std::vector<double> F_;
    std::vector<double> H_;
    std::vector<double> Q_;
    std::vector<double> R_;
};

class ExtendedKalmanFilter {
public:
    ExtendedKalmanFilter(std::size_t dim_x, std::size_t dim_z);

    std::size_t dim_x() const noexcept { return dim_x_; }
    std::size_t dim_z() const noexcept { return dim_z_; }

    std::vector<double>& x() noexcept { return x_; }
    const std::vector<double>& x() const noexcept { return x_; }

    std::vector<double>& P() noexcept { return P_; }
    const std::vector<double>& P() const noexcept { return P_; }

    std::vector<double>& Q() noexcept { return Q_; }
    const std::vector<double>& Q() const noexcept { return Q_; }

    std::vector<double>& R() noexcept { return R_; }
    const std::vector<double>& R() const noexcept { return R_; }

    void predict(const double* x_next, const double* F, const double* Q_override = nullptr);
    void update(const double* z, const double* h_z, const double* H, const double* R_override = nullptr);

private:
    std::size_t dim_x_;
    std::size_t dim_z_;
    std::vector<double> x_;
    std::vector<double> P_;
    std::vector<double> Q_;
    std::vector<double> R_;
};

class UnscentedKalmanFilter {
public:
    UnscentedKalmanFilter(
        std::size_t dim_x,
        std::size_t dim_z,
        double alpha = 1e-3,
        double beta = 2.0,
        double kappa = 0.0);

    std::size_t dim_x() const noexcept { return dim_x_; }
    std::size_t dim_z() const noexcept { return dim_z_; }
    double alpha() const noexcept { return alpha_; }
    double beta() const noexcept { return beta_; }
    double kappa() const noexcept { return kappa_; }
    std::size_t num_sigma_points() const noexcept { return 2 * dim_x_ + 1; }

    std::vector<double>& x() noexcept { return x_; }
    const std::vector<double>& x() const noexcept { return x_; }

    std::vector<double>& P() noexcept { return P_; }
    const std::vector<double>& P() const noexcept { return P_; }

    std::vector<double>& Q() noexcept { return Q_; }
    const std::vector<double>& Q() const noexcept { return Q_; }

    std::vector<double>& R() noexcept { return R_; }
    const std::vector<double>& R() const noexcept { return R_; }

    const std::vector<double>& Wm() const noexcept { return wm_; }
    const std::vector<double>& Wc() const noexcept { return wc_; }

    // Returns row-major (2*dim_x + 1) x dim_x sigma points from current (x, P).
    std::vector<double> sigma_points() const;

    // sigmas_f: row-major (2*dim_x + 1) x dim_x transformed sigma points.
    void predict_from_sigma_points(const double* sigmas_f, const double* Q_override = nullptr);

    // sigmas_h: row-major (2*dim_x + 1) x dim_z measurement sigma points.
    // If sigmas_x_override is nullptr, sigma points are drawn from current (x, P).
    void update_from_sigma_points(
        const double* z,
        const double* sigmas_h,
        const double* R_override = nullptr,
        const double* sigmas_x_override = nullptr);

private:
    std::size_t dim_x_;
    std::size_t dim_z_;
    double alpha_;
    double beta_;
    double kappa_;
    double lambda_;
    std::vector<double> x_;
    std::vector<double> P_;
    std::vector<double> Q_;
    std::vector<double> R_;
    std::vector<double> wm_;
    std::vector<double> wc_;
};

class BackgroundSubtractorMOG2 {
public:
    BackgroundSubtractorMOG2(int history = 500, double var_threshold = 16.0, bool detect_shadows = true);

    int history() const noexcept { return history_; }
    double var_threshold() const noexcept { return var_threshold_; }
    bool detect_shadows() const noexcept { return detect_shadows_; }
    std::size_t height() const noexcept { return height_; }
    std::size_t width() const noexcept { return width_; }
    std::size_t channels() const noexcept { return channels_; }
    bool initialized() const noexcept { return initialized_; }

    void apply(const std::uint8_t* image, std::size_t height, std::size_t width, std::size_t channels,
               std::uint8_t* out_mask, double learning_rate = -1.0);
    void apply(const float* image, std::size_t height, std::size_t width, std::size_t channels,
               std::uint8_t* out_mask, double learning_rate = -1.0);
    void apply(const double* image, std::size_t height, std::size_t width, std::size_t channels,
               std::uint8_t* out_mask, double learning_rate = -1.0);

    // out_bg must hold height() * width() * channels() uint8 elements.
    void get_background_image(std::uint8_t* out_bg) const;

private:
    static constexpr std::size_t kMaxModes = 5;

    void ensure_initialized(std::size_t height, std::size_t width, std::size_t channels);

    int history_;
    double var_threshold_;
    bool detect_shadows_;
    bool initialized_ = false;
    std::size_t height_ = 0;
    std::size_t width_ = 0;
    std::size_t channels_ = 0;
    std::size_t nframes_ = 0;

    // SoA layout over N = height * width pixels:
    // weights_[k * N + p], vars_[k * N + p], means_[(k * C + c) * N + p]
    std::vector<float> weights_;
    std::vector<float> vars_;
    std::vector<float> means_;
    std::vector<std::uint8_t> nmodes_;
};

class BackgroundSubtractorKNN {
public:
    BackgroundSubtractorKNN(
        int history = 500,
        double dist2_threshold = 400.0,
        bool detect_shadows = true,
        int n_samples = 20,
        int knn_samples = 2);

    int history() const noexcept { return history_; }
    double dist2_threshold() const noexcept { return dist2_threshold_; }
    bool detect_shadows() const noexcept { return detect_shadows_; }
    int n_samples() const noexcept { return n_samples_; }
    int knn_samples() const noexcept { return knn_samples_; }
    std::size_t height() const noexcept { return height_; }
    std::size_t width() const noexcept { return width_; }
    std::size_t channels() const noexcept { return channels_; }
    bool initialized() const noexcept { return initialized_; }

    void apply(const std::uint8_t* image, std::size_t height, std::size_t width, std::size_t channels,
               std::uint8_t* out_mask, double learning_rate = -1.0);
    void apply(const float* image, std::size_t height, std::size_t width, std::size_t channels,
               std::uint8_t* out_mask, double learning_rate = -1.0);
    void apply(const double* image, std::size_t height, std::size_t width, std::size_t channels,
               std::uint8_t* out_mask, double learning_rate = -1.0);

    // out_bg must hold height() * width() * channels() uint8 elements.
    void get_background_image(std::uint8_t* out_bg) const;

private:
    void ensure_initialized(std::size_t height, std::size_t width, std::size_t channels);

    int history_;
    double dist2_threshold_;
    bool detect_shadows_;
    int n_samples_;
    int knn_samples_;
    bool initialized_ = false;
    std::size_t height_ = 0;
    std::size_t width_ = 0;
    std::size_t channels_ = 0;
    std::size_t nframes_ = 0;

    // SoA layout over N = height * width pixels:
    // samples_[(s * C + c) * N + p], is_bg_[s * N + p]
    std::vector<float> samples_;
    std::vector<std::uint8_t> is_bg_;
    std::vector<std::uint8_t> sample_count_;
    std::vector<std::uint8_t> next_slot_;
};

} // namespace slimcv::tracking

namespace slimcv::spatial {

struct LinearSumAssignmentResult {
    std::vector<std::int64_t> row_ind;
    std::vector<std::int64_t> col_ind;
};

LinearSumAssignmentResult linear_sum_assignment(
    const double* cost_matrix,
    std::size_t n_rows,
    std::size_t n_cols,
    bool maximize = false);

LinearSumAssignmentResult linear_sum_assignment(
    const float* cost_matrix,
    std::size_t n_rows,
    std::size_t n_cols,
    bool maximize = false);

} // namespace slimcv::spatial
