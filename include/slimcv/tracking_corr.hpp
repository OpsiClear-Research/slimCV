#pragma once

#include <cstddef>
#include <cstdint>
#include <complex>
#include <string>
#include <vector>

namespace slimcv::tracking {

struct BBox {
    double x = 0.0;
    double y = 0.0;
    double w = 0.0;
    double h = 0.0;
};

struct MeanShiftResult {
    BBox window{};
    int iters = 0;
};

struct RotatedRect {
    double cx = 0.0;
    double cy = 0.0;
    double w = 0.0;
    double h = 0.0;
    double angle_deg = 0.0;
};

struct CamShiftResult {
    RotatedRect ellipse{};
    BBox window{};
};

class TrackerMOSSE {
public:
    TrackerMOSSE() = default;

    bool init(const std::uint8_t* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);
    bool init(const float* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);
    bool init(const double* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);

    bool update(const std::uint8_t* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);
    bool update(const float* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);
    bool update(const double* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);

    bool initialized() const noexcept { return initialized_; }
    BBox bbox() const noexcept { return bbox_; }

private:
    template <class T>
    bool init_impl(const T* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);

    template <class T>
    bool update_impl(const T* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);

    bool initialized_ = false;
    BBox bbox_{};
    double cx_ = 0.0;
    double cy_ = 0.0;
    std::size_t win_h_ = 0;
    std::size_t win_w_ = 0;
    std::vector<double> hann_;
    std::vector<std::complex<double>> g_spec_;
    std::vector<std::complex<double>> num_a_;
    std::vector<double> den_b_;
};

class TrackerKCF {
public:
    TrackerKCF(
        std::string feature = "hog",
        double interp_factor = 0.012,
        double sigma = 0.6,
        double lam = 1e-4);

    const std::string& feature() const noexcept { return feature_; }
    double interp_factor() const noexcept { return interp_factor_; }
    double sigma() const noexcept { return sigma_; }
    double lam() const noexcept { return lam_; }
    bool initialized() const noexcept { return initialized_; }
    BBox bbox() const noexcept { return bbox_; }

    bool init(const std::uint8_t* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);
    bool init(const float* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);
    bool init(const double* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);

    bool update(const std::uint8_t* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);
    bool update(const float* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);
    bool update(const double* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);

private:
    template <class T>
    bool init_impl(const T* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);

    template <class T>
    bool update_impl(const T* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);

    std::vector<std::complex<double>> gaussian_kernel_correlation(
        const std::vector<std::complex<double>>& xf,
        const std::vector<std::complex<double>>& zf,
        double xx,
        double zz) const;

    std::string feature_;
    double interp_factor_;
    double sigma_;
    double lam_;
    bool use_hog_ = true;
    bool initialized_ = false;
    BBox bbox_{};
    double cx_ = 0.0;
    double cy_ = 0.0;
    std::size_t cell_size_ = 4;
    std::size_t grid_h_ = 0;
    std::size_t grid_w_ = 0;
    std::size_t feat_ch_ = 0;
    double z_norm2_ = 0.0;
    std::vector<double> hann_;
    std::vector<double> z_spatial_;
    std::vector<std::complex<double>> z_spec_;
    std::vector<std::complex<double>> y_spec_;
    std::vector<std::complex<double>> alpha_f_;
};

class TrackerCSRT {
public:
    TrackerCSRT(int num_hog_bins = 9, double padding = 3.0);

    int num_hog_bins() const noexcept { return num_hog_bins_; }
    double padding() const noexcept { return padding_; }
    bool initialized() const noexcept { return initialized_; }
    BBox bbox() const noexcept { return bbox_; }

    bool init(const std::uint8_t* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);
    bool init(const float* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);
    bool init(const double* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);

    bool update(const std::uint8_t* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);
    bool update(const float* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);
    bool update(const double* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);

private:
    template <class T>
    bool init_impl(const T* image, std::size_t height, std::size_t width, std::size_t channels, BBox bbox);

    template <class T>
    bool update_impl(const T* image, std::size_t height, std::size_t width, std::size_t channels, BBox& out_bbox);

    void solve_admm_filters(
        const std::vector<std::complex<double>>& f_spec,
        const std::vector<double>& mask,
        std::vector<std::complex<double>>& h_spec) const;

    int num_hog_bins_;
    double padding_;
    bool initialized_ = false;
    BBox bbox_{};
    double init_w_ = 0.0;
    double init_h_ = 0.0;
    double cx_ = 0.0;
    double cy_ = 0.0;
    double scale_factor_ = 1.0;
    std::size_t cell_size_ = 4;
    std::size_t grid_h_ = 0;
    std::size_t grid_w_ = 0;
    std::size_t feat_ch_ = 0;
    std::vector<double> hann_;
    std::vector<double> mask_;
    std::vector<double> ch_weights_;
    std::vector<std::complex<double>> y_spec_;
    std::vector<std::complex<double>> h_spec_;
};

MeanShiftResult mean_shift_track(
    const std::uint8_t* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters = 10, double eps = 1.0);
MeanShiftResult mean_shift_track(
    const float* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters = 10, double eps = 1.0);
MeanShiftResult mean_shift_track(
    const double* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters = 10, double eps = 1.0);

CamShiftResult camshift(
    const std::uint8_t* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters = 10, double eps = 1.0);
CamShiftResult camshift(
    const float* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters = 10, double eps = 1.0);
CamShiftResult camshift(
    const double* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters = 10, double eps = 1.0);

} // namespace slimcv::tracking
