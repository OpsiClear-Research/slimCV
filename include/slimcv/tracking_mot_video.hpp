#pragma once

#include "slimcv/convert.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/tracking.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace slimcv::tracking {

/**
 * Configuration parameters for two-stage ByteTrack/SORT multi-object tracking.
 */
struct MotOptions {
    int max_age = 30;
    int min_hits = 3;
    double iou_threshold = 0.3;
    double high_thresh = 0.5;
    double low_thresh = 0.1;
    double appearance_weight = 0.0;
    double gate_mahalanobis = 9.488;
};

/**
 * Multi-object tracker combining an 8-state constant-velocity Kalman filter
 * [cx, cy, aspect, h, vx, vy, va, vh] with two-stage ByteTrack/SORT association,
 * Mahalanobis chi-square gating, optional appearance cosine distance, and
 * Jonker-Volgenant linear sum assignment.
 */
class MultiObjectTracker {
public:
    MultiObjectTracker(
        int max_age = 30,
        int min_hits = 3,
        double iou_threshold = 0.3,
        double high_thresh = 0.5,
        double low_thresh = 0.1,
        double appearance_weight = 0.0,
        double gate_mahalanobis = 9.488);

    explicit MultiObjectTracker(const MotOptions& options);

    /**
     * Advance tracker state by one frame and associate detections.
     *
     * @param detections Row-major (n_dets, 4) bounding boxes [x1, y1, x2, y2].
     * @param n_dets Number of detections.
     * @param scores Optional detection confidence scores of length n_dets (nullptr -> 1.0).
     * @param embeddings Optional row-major (n_dets, emb_dim) appearance embeddings.
     * @param emb_dim Embedding dimensionality when embeddings != nullptr.
     * @param class_ids Optional class identifiers of length n_dets (nullptr -> 0).
     * @return Flat row-major (K, 6) [x1, y1, x2, y2, track_id, score] for confirmed tracks
     *         matched on the current frame, sorted by track_id ascending.
     */
    std::vector<double> update(
        const double* detections,
        std::size_t n_dets,
        const double* scores = nullptr,
        const double* embeddings = nullptr,
        std::size_t emb_dim = 0,
        const std::int64_t* class_ids = nullptr);

    /**
     * Return all currently alive confirmed tracks as flat row-major (M, 6)
     * [x1, y1, x2, y2, track_id, score], sorted by track_id ascending.
     */
    std::vector<double> active_tracks() const;

    /**
     * Clear all tracks and reset frame counter and next track ID to initial state.
     */
    void reset() noexcept;

    std::size_t frame_count() const noexcept { return frame_count_; }
    std::int64_t next_id() const noexcept { return next_id_; }
    int max_age() const noexcept { return opts_.max_age; }
    int min_hits() const noexcept { return opts_.min_hits; }
    double iou_threshold() const noexcept { return opts_.iou_threshold; }
    double high_thresh() const noexcept { return opts_.high_thresh; }
    double low_thresh() const noexcept { return opts_.low_thresh; }
    double appearance_weight() const noexcept { return opts_.appearance_weight; }
    double gate_mahalanobis() const noexcept { return opts_.gate_mahalanobis; }

private:
    struct Track {
        std::int64_t id = 0;
        std::int64_t class_id = 0;
        double score = 1.0;
        int hits = 0;
        int hit_streak = 0;
        int time_since_update = 0;
        bool has_embedding = false;
        std::vector<double> embedding;
        KalmanFilter kf{8, 4};

        void init_kalman(const double z[4]);
        void predict();
        void update_kalman(const double z[4]);
        void bbox(double out_box[4]) const noexcept;
        double mahalanobis_sq(const double z[4]) const noexcept;
    };

    MotOptions opts_{};
    std::size_t frame_count_ = 0;
    std::int64_t next_id_ = 1;
    std::vector<Track> tracks_;
};

/**
 * Motion model used for inter-frame camera trajectory estimation.
 */
enum class CameraMotionModel {
    translation = 0,
    rigid = 1,
    affine = 2,
    homography = 3,
};

CameraMotionModel parse_camera_motion_model(const std::string& name);

/**
 * Temporal smoothing kernel used on decomposed camera trajectory parameters.
 */
enum class TrajectorySmoothMode {
    gaussian = 0,
    box = 1,
};

TrajectorySmoothMode parse_trajectory_smooth_mode(const std::string& name);

/**
 * Non-owning view of a row-major float32 grayscale frame of shape (height, width).
 */
struct GrayFrameView {
    const float* data = nullptr;
};

/**
 * Estimate cumulative per-frame 3x3 camera warp transforms (frame 0 -> frame t)
 * using Shi-Tomasi corner detection, pyramidal Lucas-Kanade tracking, and USAC/RANSAC.
 *
 * Returns T * 9 row-major float64 values (identity at frame 0).
 */
std::vector<double> estimate_camera_trajectory(
    std::span<const GrayFrameView> frames,
    std::size_t height,
    std::size_t width,
    CameraMotionModel motion_model = CameraMotionModel::affine,
    int max_corners = 300,
    double ransac_thresh = 3.0);

/**
 * Smooth a sequence of 3x3 camera transforms (T * 9 row-major float64) by decomposing
 * translation, unwrapped rotation angle, log-scale/shear, and projective terms in
 * tangent/Lie parameter space and recomposing cleanly.
 */
std::vector<double> smooth_camera_trajectory(
    const double* transforms,
    std::size_t n_frames,
    int radius = 15,
    TrajectorySmoothMode mode = TrajectorySmoothMode::gaussian,
    double sigma = 0.0);

/**
 * Stabilize a sequence of frames using estimated + smoothed camera trajectories and
 * `slimcv::remap_2d_into`. `src_frames`, `dst_frames`, and `gray_frames` all have
 * length n_frames. Each frame has shape (height, width, channels) of `pixel_type`.
 */
bool stabilize_frame_sequence_into(
    std::span<const void* const> src_frames,
    std::span<void* const> dst_frames,
    std::span<const GrayFrameView> gray_frames,
    PixelType pixel_type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int radius = 15,
    CameraMotionModel motion_model = CameraMotionModel::affine,
    GaussianBorder border_mode = GaussianBorder::reflect,
    double crop_ratio = 0.0);

/**
 * Backward dense optical-flow warp: dst[y, x] = src[y + flow_y[y, x], x + flow_x[y, x]].
 * Uses bilinear interpolation via `slimcv::remap_2d_into`.
 */
bool warp_flow_into(
    const void* src,
    void* dst,
    PixelType pixel_type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const double* flow_y,
    const double* flow_x,
    GaussianBorder border_mode = GaussianBorder::nearest,
    double cval = 0.0);

/**
 * Occlusion-aware bidirectional flow-based frame interpolation at t in [0, 1].
 * `frame0_f64`, `frame1_f64`, and `out_f64` are row-major (height, width, channels).
 * If `flow01` or `flow10` is nullptr, `optical_flow_dis_into` is computed internally
 * from `gray0` and `gray1` (required when either flow is omitted).
 * Non-null `flow01`/`flow10` use SlimCV planar layout: [0..H*W-1]=dy, [H*W..2*H*W-1]=dx.
 */
bool interpolate_frame_flow_f64(
    const double* frame0_f64,
    const double* frame1_f64,
    const float* gray0,
    const float* gray1,
    const float* flow01,
    const float* flow10,
    double* out_f64,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double t = 0.5);

} // namespace slimcv::tracking
