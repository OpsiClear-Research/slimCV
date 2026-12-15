#include "slimcv/tracking_mot_video.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv::tracking {
namespace {

constexpr double kStdPos = 0.05;
constexpr double kStdVel = 0.00625;
constexpr double kInvalidEdgeCost = 1e6;
constexpr double kEmbEmaAlpha = 0.2;

void bbox_to_z(const double box[4], double z[4]) noexcept {
    const double w = std::max(0.0, box[2] - box[0]);
    const double h = std::max(1e-6, box[3] - box[1]);
    z[0] = 0.5 * (box[0] + box[2]);
    z[1] = 0.5 * (box[1] + box[3]);
    z[2] = w / h;
    z[3] = h;
}

double box_iou(const double a[4], const double b[4]) noexcept {
    const double ix1 = std::max(a[0], b[0]);
    const double iy1 = std::max(a[1], b[1]);
    const double ix2 = std::min(a[2], b[2]);
    const double iy2 = std::min(a[3], b[3]);
    const double iw = std::max(0.0, ix2 - ix1);
    const double ih = std::max(0.0, iy2 - iy1);
    const double inter = iw * ih;
    if (inter <= 0.0) {
        return 0.0;
    }
    const double area_a = std::max(0.0, a[2] - a[0]) * std::max(0.0, a[3] - a[1]);
    const double area_b = std::max(0.0, b[2] - b[0]) * std::max(0.0, b[3] - b[1]);
    const double uni = area_a + area_b - inter;
    return (uni > 0.0) ? (inter / uni) : 0.0;
}

std::vector<double> normalize_embedding(const double* raw, std::size_t dim) {
    std::vector<double> out(dim, 0.0);
    double norm2 = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double v = raw[i];
        if (!std::isfinite(v)) {
            throw std::invalid_argument("embeddings must contain only finite values");
        }
        out[i] = v;
        norm2 += v * v;
    }
    if (norm2 > 1e-24) {
        const double inv = 1.0 / std::sqrt(norm2);
        for (std::size_t i = 0; i < dim; ++i) {
            out[i] *= inv;
        }
    } else {
        std::fill(out.begin(), out.end(), 0.0);
    }
    return out;
}

double cosine_distance(const std::vector<double>& a, const std::vector<double>& b) noexcept {
    if (a.size() != b.size() || a.empty()) {
        return 1.0;
    }
    double na = 0.0;
    double nb = 0.0;
    double dot = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        na += a[i] * a[i];
        nb += b[i] * b[i];
        dot += a[i] * b[i];
    }
    if (na <= 1e-24 || nb <= 1e-24) {
        return 1.0;
    }
    const double sim = std::clamp(dot / std::sqrt(na * nb), -1.0, 1.0);
    return std::clamp(1.0 - sim, 0.0, 2.0);
}

void validate_options(const MotOptions& opts) {
    if (opts.max_age < 0) {
        throw std::invalid_argument("max_age must be non-negative");
    }
    if (opts.min_hits < 1) {
        throw std::invalid_argument("min_hits must be at least 1");
    }
    if (!std::isfinite(opts.iou_threshold) || opts.iou_threshold < 0.0 || opts.iou_threshold > 1.0) {
        throw std::invalid_argument("iou_threshold must be in [0, 1]");
    }
    if (!std::isfinite(opts.high_thresh) || !std::isfinite(opts.low_thresh) ||
        opts.low_thresh < 0.0 || opts.low_thresh > opts.high_thresh) {
        throw std::invalid_argument("thresholds must satisfy 0 <= low_thresh <= high_thresh");
    }
    if (!std::isfinite(opts.appearance_weight) || opts.appearance_weight < 0.0) {
        throw std::invalid_argument("appearance_weight must be finite and non-negative");
    }
    if (std::isnan(opts.gate_mahalanobis) || opts.gate_mahalanobis <= 0.0) {
        throw std::invalid_argument("gate_mahalanobis must be positive");
    }
}

void format_track_row(
    const double box[4],
    std::int64_t track_id,
    double score,
    double out_row[6]) noexcept {
    out_row[0] = box[0];
    out_row[1] = box[1];
    out_row[2] = box[2];
    out_row[3] = box[3];
    out_row[4] = static_cast<double>(track_id);
    out_row[5] = score;
}

} // namespace

void MultiObjectTracker::Track::init_kalman(const double z[4]) {
    auto& F = kf.F();
    std::fill(F.begin(), F.end(), 0.0);
    for (std::size_t i = 0; i < 8; ++i) {
        F[i * 8 + i] = 1.0;
    }
    F[0 * 8 + 4] = 1.0;
    F[1 * 8 + 5] = 1.0;
    F[2 * 8 + 6] = 1.0;
    F[3 * 8 + 7] = 1.0;

    auto& H = kf.H();
    std::fill(H.begin(), H.end(), 0.0);
    for (std::size_t i = 0; i < 4; ++i) {
        H[i * 8 + i] = 1.0;
    }

    auto& x = kf.x();
    x[0] = z[0];
    x[1] = z[1];
    x[2] = std::max(z[2], 1e-3);
    x[3] = std::max(z[3], 1e-3);
    x[4] = 0.0;
    x[5] = 0.0;
    x[6] = 0.0;
    x[7] = 0.0;

    const double h = std::max(z[3], 1e-3);
    const double sp = 2.0 * kStdPos * h;
    const double sv = 2.0 * kStdPos * h; // Generous initial velocity variance for fast lock-on
    const double diag_p[8] = {
        sp * sp, sp * sp, 1e-4, sp * sp,
        sv * sv, sv * sv, 1e-8, sv * sv
    };
    auto& P = kf.P();
    std::fill(P.begin(), P.end(), 0.0);
    for (std::size_t i = 0; i < 8; ++i) {
        P[i * 8 + i] = diag_p[i];
    }
}

void MultiObjectTracker::Track::predict() {
    const double h = std::max(kf.x()[3], 1e-3);
    const double sp = kStdPos * h;
    const double sv = kStdVel * h;
    const double diag_q[8] = {
        sp * sp, sp * sp, 1e-4, sp * sp,
        sv * sv, sv * sv, 1e-10, sv * sv
    };
    auto& Q = kf.Q();
    std::fill(Q.begin(), Q.end(), 0.0);
    for (std::size_t i = 0; i < 8; ++i) {
        Q[i * 8 + i] = diag_q[i];
    }
    kf.predict();
    kf.x()[2] = std::max(kf.x()[2], 1e-3);
    kf.x()[3] = std::max(kf.x()[3], 1e-3);
}

void MultiObjectTracker::Track::update_kalman(const double z[4]) {
    const double h = std::max(kf.x()[3], 1e-3);
    const double sr = kStdPos * h;
    const double diag_r[4] = {sr * sr, sr * sr, 1e-2, sr * sr};
    auto& R = kf.R();
    std::fill(R.begin(), R.end(), 0.0);
    for (std::size_t i = 0; i < 4; ++i) {
        R[i * 4 + i] = diag_r[i];
    }
    kf.update(z);
    kf.x()[2] = std::max(kf.x()[2], 1e-3);
    kf.x()[3] = std::max(kf.x()[3], 1e-3);
}

void MultiObjectTracker::Track::bbox(double out_box[4]) const noexcept {
    const auto& x = kf.x();
    const double h = std::max(x[3], 1e-3);
    const double w = std::max(x[2] * h, 1e-3);
    out_box[0] = x[0] - 0.5 * w;
    out_box[1] = x[1] - 0.5 * h;
    out_box[2] = x[0] + 0.5 * w;
    out_box[3] = x[1] + 0.5 * h;
}

// FORMAL_PIN_START:MOT_KALMAN_PSD
double MultiObjectTracker::Track::mahalanobis_sq(const double z[4]) const noexcept {
    const auto& x = kf.x();
    const auto& P = kf.P();
    const double h = std::max(x[3], 1e-3);
    const double sr = kStdPos * h;
    const double r_diag[4] = {sr * sr, sr * sr, 1e-2, sr * sr};

    // Innovation covariance S = P[0:4, 0:4] + R (symmetrized)
    double S[4][4]{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            S[i][j] = 0.5 * (P[static_cast<std::size_t>(i) * 8 + static_cast<std::size_t>(j)] +
                             P[static_cast<std::size_t>(j) * 8 + static_cast<std::size_t>(i)]);
        }
        S[i][i] += r_diag[i];
    }

    // 4x4 Cholesky L * L^T = S
    double L[4][4]{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = S[i][j];
            for (int k = 0; k < j; ++k) {
                sum -= L[i][k] * L[j][k];
            }
            if (i == j) {
                if (!(sum > 1e-18)) {
                    return std::numeric_limits<double>::infinity();
                }
                L[i][j] = std::sqrt(sum);
            } else {
                L[i][j] = sum / L[j][j];
            }
        }
    }

    const double y[4] = {z[0] - x[0], z[1] - x[1], z[2] - x[2], z[3] - x[3]};
    double u[4]{};
    double d2 = 0.0;
    for (int i = 0; i < 4; ++i) {
        double sum = y[i];
        for (int k = 0; k < i; ++k) {
            sum -= L[i][k] * u[k];
        }
        u[i] = sum / L[i][i];
        d2 += u[i] * u[i];
    }
    return d2;
}
// FORMAL_PIN_END:MOT_KALMAN_PSD

MultiObjectTracker::MultiObjectTracker(
    int max_age,
    int min_hits,
    double iou_threshold,
    double high_thresh,
    double low_thresh,
    double appearance_weight,
    double gate_mahalanobis)
    : opts_{max_age, min_hits, iou_threshold, high_thresh, low_thresh, appearance_weight, gate_mahalanobis} {
    validate_options(opts_);
}

MultiObjectTracker::MultiObjectTracker(const MotOptions& options)
    : opts_(options) {
    validate_options(opts_);
}

void MultiObjectTracker::reset() noexcept {
    tracks_.clear();
    frame_count_ = 0;
    next_id_ = 1;
}

std::vector<double> MultiObjectTracker::update(
    const double* detections,
    std::size_t n_dets,
    const double* scores,
    const double* embeddings,
    std::size_t emb_dim,
    const std::int64_t* class_ids) {
    if (n_dets > 0 && !detections) {
        throw std::invalid_argument("detections pointer must not be null when n_dets > 0");
    }
    if (embeddings != nullptr && emb_dim == 0) {
        throw std::invalid_argument("emb_dim must be positive when embeddings are provided");
    }

    // Validate detections & optional inputs upfront before mutating state
    struct DetItem {
        std::array<double, 4> box{};
        std::array<double, 4> z{};
        double score = 1.0;
        std::int64_t class_id = 0;
        std::vector<double> emb;
    };

    std::vector<DetItem> high_dets;
    std::vector<DetItem> low_dets;
    high_dets.reserve(n_dets);

    for (std::size_t i = 0; i < n_dets; ++i) {
        const double* b = detections + i * 4;
        for (int k = 0; k < 4; ++k) {
            if (!std::isfinite(b[k])) {
                throw std::invalid_argument("detections must contain only finite coordinates");
            }
        }
        if (b[2] < b[0] || b[3] < b[1]) {
            throw std::invalid_argument("detections must satisfy x2 >= x1 and y2 >= y1");
        }
        const double sc = scores ? scores[i] : 1.0;
        if (!std::isfinite(sc)) {
            throw std::invalid_argument("scores must contain only finite values");
        }

        if (scores && sc < opts_.low_thresh) {
            continue;
        }

        DetItem item;
        item.box = {b[0], b[1], b[2], b[3]};
        bbox_to_z(item.box.data(), item.z.data());
        item.score = sc;
        item.class_id = class_ids ? class_ids[i] : 0;
        if (embeddings && emb_dim > 0) {
            item.emb = normalize_embedding(embeddings + i * emb_dim, emb_dim);
        }

        if (!scores || sc >= opts_.high_thresh) {
            high_dets.push_back(std::move(item));
        } else {
            low_dets.push_back(std::move(item));
        }
    }

    ++frame_count_;

    // Step 1: Predict all existing tracks forward one step
    std::vector<std::array<double, 4>> pred_boxes(tracks_.size());
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        tracks_[i].predict();
        tracks_[i].time_since_update += 1;
        tracks_[i].bbox(pred_boxes[i].data());
    }

    std::vector<std::uint8_t> track_matched(tracks_.size(), 0);
    std::vector<std::uint8_t> high_matched(high_dets.size(), 0);

    // Step 2: Stage 1 association (all tracks vs high-confidence detections)
    if (!tracks_.empty() && !high_dets.empty()) {
        const std::size_t nr = tracks_.size();
        const std::size_t nc = high_dets.size();
        std::vector<double> cost(nr * nc, kInvalidEdgeCost);
        std::vector<std::uint8_t> valid(nr * nc, 0);

        for (std::size_t i = 0; i < nr; ++i) {
            for (std::size_t j = 0; j < nc; ++j) {
                if (class_ids && tracks_[i].class_id != high_dets[j].class_id) {
                    continue;
                }
                const double iou = box_iou(pred_boxes[i].data(), high_dets[j].box.data());
                if (iou < opts_.iou_threshold) {
                    continue;
                }
                const double maha2 = tracks_[i].mahalanobis_sq(high_dets[j].z.data());
                if (maha2 > opts_.gate_mahalanobis) {
                    continue;
                }
                double c = 1.0 - iou;
                if (opts_.appearance_weight > 0.0 && tracks_[i].has_embedding && !high_dets[j].emb.empty()) {
                    c += opts_.appearance_weight * cosine_distance(tracks_[i].embedding, high_dets[j].emb);
                }
                // Cascade preference: active/recently seen and confirmed tracks win ties over coasting/tentative tracks
                c += std::min(0.1, 0.01 * static_cast<double>(tracks_[i].time_since_update - 1));
                if (tracks_[i].hits < opts_.min_hits) {
                    c += 0.02;
                }
                cost[i * nc + j] = c;
                valid[i * nc + j] = 1;
            }
        }

        const auto assign = slimcv::spatial::linear_sum_assignment(cost.data(), nr, nc, false);
        for (std::size_t k = 0; k < assign.row_ind.size(); ++k) {
            const std::size_t r = static_cast<std::size_t>(assign.row_ind[k]);
            const std::size_t c = static_cast<std::size_t>(assign.col_ind[k]);
            if (valid[r * nc + c]) {
                track_matched[r] = 1;
                high_matched[c] = 1;
                auto& trk = tracks_[r];
                const auto& det = high_dets[c];
                trk.update_kalman(det.z.data());
                trk.time_since_update = 0;
                trk.hits += 1;
                trk.hit_streak += 1;
                trk.score = det.score;
                trk.class_id = det.class_id;
                if (!det.emb.empty()) {
                    if (!trk.has_embedding || trk.embedding.size() != det.emb.size()) {
                        trk.embedding = det.emb;
                        trk.has_embedding = true;
                    } else {
                        for (std::size_t d = 0; d < det.emb.size(); ++d) {
                            trk.embedding[d] = (1.0 - kEmbEmaAlpha) * trk.embedding[d] +
                                               kEmbEmaAlpha * det.emb[d];
                        }
                        trk.embedding = normalize_embedding(trk.embedding.data(), trk.embedding.size());
                    }
                }
            }
        }
    }

    // Step 3: Stage 2 ByteTrack recovery (remaining unmatched tracks vs low-confidence detections)
    std::vector<std::size_t> rem_tracks;
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        if (!track_matched[i]) {
            rem_tracks.push_back(i);
        }
    }
    if (!rem_tracks.empty() && !low_dets.empty()) {
        const std::size_t nr = rem_tracks.size();
        const std::size_t nc = low_dets.size();
        std::vector<double> cost(nr * nc, kInvalidEdgeCost);
        std::vector<std::uint8_t> valid(nr * nc, 0);

        for (std::size_t ri = 0; ri < nr; ++ri) {
            const std::size_t ti = rem_tracks[ri];
            for (std::size_t j = 0; j < nc; ++j) {
                if (class_ids && tracks_[ti].class_id != low_dets[j].class_id) {
                    continue;
                }
                const double iou = box_iou(pred_boxes[ti].data(), low_dets[j].box.data());
                if (iou < opts_.iou_threshold) {
                    continue;
                }
                double c = 1.0 - iou;
                c += std::min(0.1, 0.01 * static_cast<double>(tracks_[ti].time_since_update - 1));
                if (tracks_[ti].hits < opts_.min_hits) {
                    c += 0.02;
                }
                cost[ri * nc + j] = c;
                valid[ri * nc + j] = 1;
            }
        }

        const auto assign = slimcv::spatial::linear_sum_assignment(cost.data(), nr, nc, false);
        for (std::size_t k = 0; k < assign.row_ind.size(); ++k) {
            const std::size_t ri = static_cast<std::size_t>(assign.row_ind[k]);
            const std::size_t c = static_cast<std::size_t>(assign.col_ind[k]);
            if (valid[ri * nc + c]) {
                const std::size_t ti = rem_tracks[ri];
                track_matched[ti] = 1;
                auto& trk = tracks_[ti];
                const auto& det = low_dets[c];
                trk.update_kalman(det.z.data());
                trk.time_since_update = 0;
                trk.hits += 1;
                trk.hit_streak += 1;
                trk.score = det.score;
                trk.class_id = det.class_id;
            }
        }
    }

    // Reset hit_streak for still-unmatched tracks
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        if (!track_matched[i]) {
            tracks_[i].hit_streak = 0;
        }
    }

    // Step 4: Initialize new tracks from unmatched high-confidence detections
    for (std::size_t j = 0; j < high_dets.size(); ++j) {
        if (high_matched[j]) {
            continue;
        }
        Track trk;
        trk.id = next_id_++;
        trk.class_id = high_dets[j].class_id;
        trk.score = high_dets[j].score;
        trk.hits = 1;
        trk.hit_streak = 1;
        trk.time_since_update = 0;
        if (!high_dets[j].emb.empty()) {
            trk.embedding = high_dets[j].emb;
            trk.has_embedding = true;
        }
        trk.init_kalman(high_dets[j].z.data());
        tracks_.push_back(std::move(trk));
    }

    // Step 5: Remove expired tracks (time_since_update > max_age)
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(), [this](const Track& trk) {
            return trk.time_since_update > opts_.max_age;
        }),
        tracks_.end());

    // Step 6: Collect confirmed tracks matched on this frame, sorted by track_id
    std::vector<std::size_t> out_indices;
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        if (tracks_[i].time_since_update == 0 && tracks_[i].hits >= opts_.min_hits) {
            out_indices.push_back(i);
        }
    }
    std::sort(out_indices.begin(), out_indices.end(), [this](std::size_t a, std::size_t b) {
        return tracks_[a].id < tracks_[b].id;
    });

    std::vector<double> out(out_indices.size() * 6);
    for (std::size_t k = 0; k < out_indices.size(); ++k) {
        const auto& trk = tracks_[out_indices[k]];
        double box[4]{};
        trk.bbox(box);
        format_track_row(box, trk.id, trk.score, out.data() + k * 6);
    }
    return out;
}

std::vector<double> MultiObjectTracker::active_tracks() const {
    std::vector<std::size_t> out_indices;
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        if (tracks_[i].hits >= opts_.min_hits) {
            out_indices.push_back(i);
        }
    }
    std::sort(out_indices.begin(), out_indices.end(), [this](std::size_t a, std::size_t b) {
        return tracks_[a].id < tracks_[b].id;
    });

    std::vector<double> out(out_indices.size() * 6);
    for (std::size_t k = 0; k < out_indices.size(); ++k) {
        const auto& trk = tracks_[out_indices[k]];
        double box[4]{};
        trk.bbox(box);
        format_track_row(box, trk.id, trk.score, out.data() + k * 6);
    }
    return out;
}

} // namespace slimcv::tracking
