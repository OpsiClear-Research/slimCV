#include "slimcv/distance_transform.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_kernels.hpp"
#include "parabolic_envelope_detail.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv {
namespace {

constexpr std::uint64_t kAbsentFeature = std::numeric_limits<std::uint64_t>::max();

std::size_t validate_shape_product(std::span<const std::size_t> shape, const char* caller) {
    if (shape.empty()) {
        throw std::invalid_argument(std::string(caller) + " requires rank >= 1");
    }
    std::size_t count = 1;
    for (std::size_t extent : shape) {
        if (extent == 0) {
            return 0;
        }
        if (count > std::numeric_limits<std::size_t>::max() / extent) {
            throw std::overflow_error(std::string(caller) + " shape product overflow");
        }
        count *= extent;
    }
    return count;
}

std::vector<double> resolve_sampling(
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    const char* caller) {
    if (sampling.empty()) {
        return std::vector<double>(shape.size(), 1.0);
    }
    if (sampling.size() != shape.size()) {
        throw std::invalid_argument(std::string(caller) + " sampling length must match shape rank");
    }
    std::vector<double> out(shape.size());
    for (std::size_t d = 0; d < shape.size(); ++d) {
        const double s = sampling[d];
        if (!std::isfinite(s) || s < 0.0) {
            throw std::invalid_argument(std::string(caller) + " sampling factors must be finite and non-negative");
        }
        out[d] = s;
    }
    return out;
}

int resolve_workers(std::size_t count, int requested) {
    if (requested < 0) {
        throw std::invalid_argument("workers must be >= 0");
    }
    if (requested == 1) {
        return 1;
    }
    if (requested > 1) {
        return count >= detail::parallel_min ? detail::WorkerScope::constrain(requested) : 1;
    }
    return detail::active_workers(count);
}

void parabolic_envelope_1d_lower(
    const double* f,
    double* out,
    std::size_t n,
    double scale,
    bool lower_envelope,
    std::ptrdiff_t* v,
    double* z) noexcept {
    if (n == 0) {
        return;
    }
    bool has_nan = false;
    bool has_neginf = false;
    for (std::size_t q = 0; q < n; ++q) {
        const double fq = f[q];
        if (std::isnan(fq)) {
            has_nan = true;
            break;
        }
        if (fq == -std::numeric_limits<double>::infinity()) {
            has_neginf = true;
        }
    }
    if (has_nan) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        for (std::size_t q = 0; q < n; ++q) {
            out[q] = qnan;
        }
        return;
    }
    if (has_neginf) {
        const double inf_val = lower_envelope ? -std::numeric_limits<double>::infinity()
                                              : std::numeric_limits<double>::infinity();
        for (std::size_t q = 0; q < n; ++q) {
            out[q] = inf_val;
        }
        return;
    }
    if (scale == 0.0) {
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t q = 0; q < n; ++q) {
            if (f[q] < best) {
                best = f[q];
            }
        }
        const double res = lower_envelope ? best : -best;
        for (std::size_t q = 0; q < n; ++q) {
            out[q] = res;
        }
        return;
    }

    /* SLIMCV_PIN_START: parabolic_envelope */
    std::size_t k = 0;
    bool has_hull = false;
    for (std::size_t q = 0; q < n; ++q) {
        const double fq = f[q];
        if (fq == std::numeric_limits<double>::infinity()) {
            continue;
        }
        if (!has_hull) {
            v[0] = static_cast<std::ptrdiff_t>(q);
            z[0] = -std::numeric_limits<double>::infinity();
            z[1] = std::numeric_limits<double>::infinity();
            has_hull = true;
            k = 0;
            continue;
        }
        double s = 0.0;
        while (true) {
            const std::ptrdiff_t p = v[k];
            s = detail::parabolic_intersection(
                p, static_cast<std::ptrdiff_t>(q),
                f[static_cast<std::size_t>(p)], fq, scale);
            if (s > z[k] || k == 0) {
                break;
            }
            --k;
        }
        if (s <= z[k]) {
            v[0] = static_cast<std::ptrdiff_t>(q);
            z[0] = -std::numeric_limits<double>::infinity();
            z[1] = std::numeric_limits<double>::infinity();
        } else {
            ++k;
            v[k] = static_cast<std::ptrdiff_t>(q);
            z[k] = s;
            z[k + 1] = std::numeric_limits<double>::infinity();
        }
    }
    if (!has_hull) {
        const double inf_val = std::numeric_limits<double>::infinity();
        for (std::size_t q = 0; q < n; ++q) {
            out[q] = inf_val;
        }
    } else {
        std::size_t idx = 0;
        for (std::size_t q = 0; q < n; ++q) {
            const double dq = static_cast<double>(q);
            while (z[idx + 1] < dq) {
                ++idx;
            }
            const std::ptrdiff_t p = v[idx];
            const double diff = dq - static_cast<double>(p);
            out[q] = f[static_cast<std::size_t>(p)] + scale * diff * diff;
        }
    }
    /* SLIMCV_PIN_END: parabolic_envelope */

    if (!lower_envelope) {
        for (std::size_t q = 0; q < n; ++q) {
            out[q] = -out[q];
        }
    }
}

void parabolic_envelope_nd_double_impl(
    const double* src,
    double* dst,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    bool lower_envelope,
    double weight_scale,
    int requested_workers) {
    const std::size_t ndim = shape.size();
    const std::size_t count = validate_shape_product(shape, "parabolic_envelope_nd_into");
    if (!std::isfinite(weight_scale) || weight_scale < 0.0) {
        throw std::invalid_argument("parabolic_envelope_nd_into weight_scale must be finite and non-negative");
    }
    const auto spacings = resolve_sampling(shape, sampling, "parabolic_envelope_nd_into");
    if (count == 0) {
        return;
    }
    if (!src || !dst) {
        throw std::invalid_argument("parabolic_envelope_nd_into requires valid input/output buffers");
    }

    const int workers = resolve_workers(count, requested_workers);
    const auto gpu_backend = slimcv::gpu::select_gpu_backend(count, 262144);
    std::size_t stride = 1;
    for (std::size_t d = ndim; d-- > 0;) {
        const std::size_t len = shape[d];
        const std::size_t span = len * stride;
        const std::size_t lines = count / len;
        const double scale = weight_scale * spacings[d] * spacings[d];
        const double* axis_src = (d == ndim - 1) ? src : dst;

        if (gpu_backend != slimcv::gpu::GpuBackend::cpu) {
            const std::size_t outer = count / span;
            const bool gpu_ok = (gpu_backend == slimcv::gpu::GpuBackend::cuda)
                ? pipeline::backend::cuda_parabolic_line(
                      axis_src, dst, pipeline::DType::f64,
                      outer, len, stride, scale, lower_envelope)
                : pipeline::backend::vulkan_parabolic_line(
                      axis_src, dst, pipeline::DType::f64,
                      outer, len, stride, scale, lower_envelope);
            if (gpu_ok) {
                stride = span;
                continue;
            }
        }

        const int team = static_cast<int>(std::min<std::size_t>(lines, static_cast<std::size_t>(workers)));

        detail::partition(lines, team, [&](std::size_t begin, std::size_t end, std::size_t) {
            std::vector<double> f(len);
            std::vector<double> line_out(len);
            std::vector<std::ptrdiff_t> v(len);
            std::vector<double> z(len + 1);
            for (std::size_t line = begin; line < end; ++line) {
                const std::size_t block = line / stride;
                const std::size_t start = block * span + (line % stride);
                if (stride == 1) {
                    const double* in_row = axis_src + start;
                    if (lower_envelope) {
                        std::copy_n(in_row, len, f.data());
                    } else {
                        for (std::size_t q = 0; q < len; ++q) {
                            f[q] = -in_row[q];
                        }
                    }
                    parabolic_envelope_1d_lower(f.data(), line_out.data(), len, scale, lower_envelope, v.data(), z.data());
                    std::copy_n(line_out.data(), len, dst + start);
                } else {
                    std::size_t idx = start;
                    if (lower_envelope) {
                        for (std::size_t q = 0; q < len; ++q, idx += stride) {
                            f[q] = axis_src[idx];
                        }
                    } else {
                        for (std::size_t q = 0; q < len; ++q, idx += stride) {
                            f[q] = -axis_src[idx];
                        }
                    }
                    parabolic_envelope_1d_lower(f.data(), line_out.data(), len, scale, lower_envelope, v.data(), z.data());
                    idx = start;
                    for (std::size_t q = 0; q < len; ++q, idx += stride) {
                        dst[idx] = line_out[q];
                    }
                }
            }
        });
        stride = span;
    }
}

template <class DistT>
void fill_edt_sentinel(
    std::span<const std::size_t> shape,
    std::span<const double> spacings,
    std::size_t count,
    DistT* distances,
    std::int64_t* coord_indices,
    std::uint64_t* flat_indices,
    int workers) {
    const std::size_t ndim = shape.size();
    if (flat_indices) {
        std::fill_n(flat_indices, count, kAbsentFeature);
    }
    if (coord_indices) {
        std::fill_n(coord_indices, count, std::int64_t{-1});
        if (ndim > 1) {
            std::fill_n(coord_indices + count, (ndim - 1) * count, std::int64_t{0});
        }
    }
    if (!distances) {
        return;
    }
    const std::size_t n0 = shape[0];
    const std::size_t slice = count / n0;
    const int team = static_cast<int>(std::min<std::size_t>(n0, static_cast<std::size_t>(workers)));
    detail::partition(n0, team, [&](std::size_t begin, std::size_t end, std::size_t) {
        std::vector<std::size_t> coord(ndim, 0);
        for (std::size_t c0 = begin; c0 < end; ++c0) {
            const double d0 = static_cast<double>(c0 + 1) * spacings[0];
            const double d0_sq = d0 * d0;
            std::fill(coord.begin() + 1, coord.end(), 0);
            const std::size_t base = c0 * slice;
            for (std::size_t j = 0; j < slice; ++j) {
                double sq = d0_sq;
                for (std::size_t d = 1; d < ndim; ++d) {
                    const double v = static_cast<double>(coord[d]) * spacings[d];
                    sq += v * v;
                }
                distances[base + j] = static_cast<DistT>(std::sqrt(sq));
                for (std::size_t d = ndim; d-- > 1;) {
                    if (++coord[d] < shape[d]) {
                        break;
                    }
                    coord[d] = 0;
                }
            }
        }
    });
}

bool edt_first_axis(
    const std::uint8_t* mask,
    std::size_t count,
    std::size_t len0,
    std::uint64_t* features,
    int workers) {
    const std::size_t lines = count / len0;
    const int team = static_cast<int>(std::min<std::size_t>(lines, static_cast<std::size_t>(workers)));
    std::vector<std::uint8_t> found_flag(static_cast<std::size_t>(team), 0);
    detail::partition(lines, team, [&](std::size_t begin, std::size_t end, std::size_t id) {
        bool any = false;
        for (std::size_t line = begin; line < end; ++line) {
            std::ptrdiff_t previous = -1;
            std::uint64_t seed = kAbsentFeature;
            std::size_t output = line;
            std::size_t index = line;
            for (std::size_t pos = 0; pos < len0; ++pos, index += lines) {
                if (mask[index] != 0) {
                    continue;
                }
                if (previous >= 0) {
                    const std::size_t prev_u = static_cast<std::size_t>(previous);
                    const std::size_t middle = prev_u + (pos - prev_u) / 2;
                    const std::size_t last = line + middle * lines;
                    for (; output <= last; output += lines) {
                        features[output] = seed;
                    }
                }
                seed = static_cast<std::uint64_t>(index);
                previous = static_cast<std::ptrdiff_t>(pos);
            }
            for (; output < count; output += lines) {
                features[output] = seed;
            }
            any |= (seed != kAbsentFeature);
        }
        if (any) {
            found_flag[id] = 1;
        }
    });
    return std::any_of(found_flag.begin(), found_flag.end(), [](std::uint8_t v) { return v != 0; });
}

template <class DistT>
void write_feature_coords(
    std::uint64_t feature,
    std::span<const std::size_t> shape,
    std::size_t count,
    std::size_t index,
    std::int64_t* coord_indices) {
    std::size_t rem = static_cast<std::size_t>(feature);
    for (std::size_t d = shape.size(); d-- > 0;) {
        coord_indices[d * count + index] = static_cast<std::int64_t>(rem % shape[d]);
        rem /= shape[d];
    }
    (void)sizeof(DistT);
}

template <class DistT>
bool edt_feature_transform_impl(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    DistT* distances,
    std::int64_t* coord_indices,
    std::uint64_t* flat_indices,
    int requested_workers,
    bool sentinel_when_empty) {
    const std::size_t ndim = shape.size();
    const std::size_t count = validate_shape_product(shape, "distance_transform_edt_into");
    const auto spacings = resolve_sampling(shape, sampling, "distance_transform_edt_into");
    if (!distances && !coord_indices && !flat_indices) {
        throw std::invalid_argument("distance_transform_edt_into requires at least one output buffer");
    }
    if (count == 0) {
        return false;
    }
    if (!mask) {
        throw std::invalid_argument("distance_transform_edt_into requires valid mask");
    }

    const int workers = resolve_workers(count, requested_workers);

    // Fast distance-only path using separable parabolic envelope (no feature storage needed).
    if (!coord_indices && !flat_indices && sentinel_when_empty) {
        std::vector<double> work_owned;
        double* work = nullptr;
        if constexpr (std::is_same_v<DistT, double>) {
            work = distances;
        } else {
            work_owned.resize(count);
            work = work_owned.data();
        }
        bool any_zero = false;
        const double inf = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < count; ++i) {
            const bool is_zero = (mask[i] == 0);
            work[i] = is_zero ? 0.0 : inf;
            any_zero |= is_zero;
        }
        if (!any_zero) {
            fill_edt_sentinel(shape, spacings, count, distances, nullptr, nullptr, workers);
            return false;
        }
        parabolic_envelope_nd_double_impl(work, work, shape, spacings, true, 1.0, workers);
        const int team = static_cast<int>(std::min<std::size_t>(count, static_cast<std::size_t>(workers)));
        detail::partition(count, team, [&](std::size_t begin, std::size_t end, std::size_t) {
            for (std::size_t i = begin; i < end; ++i) {
                distances[i] = static_cast<DistT>(std::sqrt(work[i]));
            }
        });
        return true;
    }

    std::vector<std::uint64_t> owned_features;
    std::uint64_t* features = flat_indices;
    if (!features) {
        owned_features.resize(count);
        features = owned_features.data();
    }

    if (!edt_first_axis(mask, count, shape[0], features, workers)) {
        if (sentinel_when_empty) {
            fill_edt_sentinel(shape, spacings, count, distances, coord_indices, flat_indices, workers);
        } else {
            if (flat_indices) {
                std::fill_n(flat_indices, count, kAbsentFeature);
            }
            if (coord_indices) {
                std::fill_n(coord_indices, ndim * count, std::int64_t{-1});
            }
        }
        return false;
    }

    if (ndim == 1) {
        const double sp0 = spacings[0];
        const int team = static_cast<int>(std::min<std::size_t>(count, static_cast<std::size_t>(workers)));
        detail::partition(count, team, [&](std::size_t begin, std::size_t end, std::size_t) {
            for (std::size_t pos = begin; pos < end; ++pos) {
                const std::uint64_t feat = features[pos];
                if (distances) {
                    const double diff = static_cast<double>(pos) - static_cast<double>(feat);
                    distances[pos] = static_cast<DistT>(std::abs(diff) * sp0);
                }
                if (coord_indices) {
                    coord_indices[pos] = static_cast<std::int64_t>(feat);
                }
            }
        });
        return true;
    }

    const bool unit_int_sampling = (ndim <= 8) &&
        std::all_of(spacings.begin(), spacings.end(), [](double s) { return s == 1.0; }) &&
        std::all_of(shape.begin(), shape.end(), [](std::size_t len) { return len < 65536; });

    std::size_t stride = count / shape[0];
    for (std::size_t axis = 1; axis < ndim; ++axis) {
        const std::size_t len = shape[axis];
        stride /= len;
        const std::size_t span = len * stride;
        const std::size_t lines = count / len;
        const double sp = spacings[axis];
        const bool is_final = (axis + 1 == ndim);
        const int team = static_cast<int>(std::min<std::size_t>(lines, static_cast<std::size_t>(workers)));

        if (unit_int_sampling) {
            struct IntSite {
                std::uint64_t feature;
                std::int64_t pos;
                std::int64_t ortho;
            };
            detail::partition(lines, team, [&](std::size_t begin, std::size_t end, std::size_t) {
                std::vector<IntSite> env(len);
                std::vector<std::int64_t> fixed(axis);
                std::vector<std::int64_t> cached_coords(ndim);
                for (std::size_t line = begin; line < end; ++line) {
                    std::size_t block = line / stride;
                    const std::size_t start = block * span + (line % stride);
                    {
                        std::size_t rem = block;
                        for (std::size_t e = axis; e-- > 0;) {
                            fixed[e] = static_cast<std::int64_t>(rem % shape[e]);
                            rem /= shape[e];
                        }
                    }
                    std::size_t sites = 0;
                    std::size_t idx = start;
                    for (std::size_t pos = 0; pos < len; ++pos, idx += stride) {
                        const std::uint64_t feat = features[idx];
                        if (feat == kAbsentFeature) {
                            continue;
                        }
                        std::size_t rem = static_cast<std::size_t>(feat) / span;
                        std::int64_t ortho = 0;
                        for (std::size_t e = axis; e-- > 0;) {
                            const std::int64_t c = static_cast<std::int64_t>(rem % shape[e]);
                            rem /= shape[e];
                            const std::int64_t d = c - fixed[e];
                            ortho += d * d;
                        }
                        const IntSite next{feat, static_cast<std::int64_t>(pos), ortho};
                        while (sites >= 2 && detail::parabolic_hidden_int(
                                   env[sites - 2].pos, env[sites - 1].pos, next.pos,
                                   env[sites - 2].ortho, env[sites - 1].ortho, next.ortho)) {
                            --sites;
                        }
                        env[sites++] = next;
                    }
                    if (sites == 0) {
                        continue;
                    }
                    std::size_t site = 0;
                    std::uint64_t prev_feat = kAbsentFeature;
                    idx = start;
                    for (std::size_t pos = 0; pos < len; ++pos, idx += stride) {
                        const std::int64_t ipos = static_cast<std::int64_t>(pos);
                        const auto sq_dist = [ipos](const IntSite& s) noexcept -> std::int64_t {
                            const std::int64_t d = ipos - s.pos;
                            return s.ortho + d * d;
                        };
                        std::int64_t best = sq_dist(env[site]);
                        while (site + 1 < sites) {
                            const std::int64_t nxt = sq_dist(env[site + 1]);
                            if (best <= nxt) {
                                break;
                            }
                            best = nxt;
                            ++site;
                        }
                        const std::uint64_t win_feat = env[site].feature;
                        features[idx] = win_feat;
                        if (is_final) {
                            if (distances) {
                                distances[idx] = static_cast<DistT>(std::sqrt(static_cast<double>(best)));
                            }
                            if (coord_indices) {
                                if (win_feat != prev_feat) {
                                    prev_feat = win_feat;
                                    std::size_t rem = static_cast<std::size_t>(win_feat);
                                    for (std::size_t d = ndim; d-- > 0;) {
                                        cached_coords[d] = static_cast<std::int64_t>(rem % shape[d]);
                                        rem /= shape[d];
                                    }
                                }
                                for (std::size_t d = 0; d < ndim; ++d) {
                                    coord_indices[d * count + idx] = cached_coords[d];
                                }
                            }
                        }
                    }
                }
            });
        } else {
            struct RealSite {
                std::uint64_t feature;
                std::ptrdiff_t pos;
                double ortho;
            };
            const double scale = sp * sp;
            detail::partition(lines, team, [&](std::size_t begin, std::size_t end, std::size_t) {
                std::vector<RealSite> env(len);
                std::vector<double> z(len + 1);
                std::vector<std::size_t> fixed(axis);
                std::vector<std::int64_t> cached_coords(ndim);
                for (std::size_t line = begin; line < end; ++line) {
                    const std::size_t block = line / stride;
                    const std::size_t start = block * span + (line % stride);
                    {
                        std::size_t rem = block;
                        for (std::size_t e = axis; e-- > 0;) {
                            fixed[e] = rem % shape[e];
                            rem /= shape[e];
                        }
                    }
                    std::size_t sites = 0;
                    std::size_t idx = start;
                    for (std::size_t pos = 0; pos < len; ++pos, idx += stride) {
                        const std::uint64_t feat = features[idx];
                        if (feat == kAbsentFeature) {
                            continue;
                        }
                        std::size_t rem = static_cast<std::size_t>(feat) / span;
                        double ortho = 0.0;
                        for (std::size_t e = axis; e-- > 0;) {
                            const std::size_t c = rem % shape[e];
                            rem /= shape[e];
                            const double diff = (static_cast<double>(c) - static_cast<double>(fixed[e])) * spacings[e];
                            ortho += diff * diff;
                        }
                        if (scale == 0.0) {
                            if (sites == 0 || ortho < env[0].ortho) {
                                env[0] = {feat, static_cast<std::ptrdiff_t>(pos), ortho};
                                sites = 1;
                            }
                            continue;
                        }
                        const RealSite next{feat, static_cast<std::ptrdiff_t>(pos), ortho};
                        while (sites >= 1) {
                            const double s = detail::parabolic_intersection(
                                env[sites - 1].pos, next.pos,
                                env[sites - 1].ortho, next.ortho, scale);
                            if (s > z[sites - 1] || sites == 1) {
                                if (s <= z[sites - 1]) {
                                    env[0] = next;
                                    z[0] = -std::numeric_limits<double>::infinity();
                                    z[1] = std::numeric_limits<double>::infinity();
                                    sites = 1;
                                } else {
                                    z[sites] = s;
                                    z[sites + 1] = std::numeric_limits<double>::infinity();
                                    env[sites++] = next;
                                }
                                break;
                            }
                            --sites;
                        }
                        if (sites == 0) {
                            env[0] = next;
                            z[0] = -std::numeric_limits<double>::infinity();
                            z[1] = std::numeric_limits<double>::infinity();
                            sites = 1;
                        }
                    }
                    if (sites == 0) {
                        continue;
                    }
                    std::size_t site = 0;
                    std::uint64_t prev_feat = kAbsentFeature;
                    idx = start;
                    for (std::size_t pos = 0; pos < len; ++pos, idx += stride) {
                        if (scale == 0.0) {
                            const std::uint64_t win_feat = env[0].feature;
                            features[idx] = win_feat;
                            if (is_final) {
                                if (distances) {
                                    distances[idx] = static_cast<DistT>(std::sqrt(env[0].ortho));
                                }
                                if (coord_indices) {
                                    if (win_feat != prev_feat) {
                                        prev_feat = win_feat;
                                        std::size_t rem = static_cast<std::size_t>(win_feat);
                                        for (std::size_t d = ndim; d-- > 0;) {
                                            cached_coords[d] = static_cast<std::int64_t>(rem % shape[d]);
                                            rem /= shape[d];
                                        }
                                    }
                                    for (std::size_t d = 0; d < ndim; ++d) {
                                        coord_indices[d * count + idx] = cached_coords[d];
                                    }
                                }
                            }
                            continue;
                        }
                        const double dpos = static_cast<double>(pos);
                        const auto sq_dist = [dpos, sp](const RealSite& s) noexcept -> double {
                            const double delta = (dpos - static_cast<double>(s.pos)) * sp;
                            return s.ortho + delta * delta;
                        };
                        double best = sq_dist(env[site]);
                        while (site + 1 < sites) {
                            const double nxt = sq_dist(env[site + 1]);
                            if (best <= nxt) {
                                break;
                            }
                            best = nxt;
                            ++site;
                        }
                        const std::uint64_t win_feat = env[site].feature;
                        features[idx] = win_feat;
                        if (is_final) {
                            if (distances) {
                                distances[idx] = static_cast<DistT>(std::sqrt(best));
                            }
                            if (coord_indices) {
                                if (win_feat != prev_feat) {
                                    prev_feat = win_feat;
                                    std::size_t rem = static_cast<std::size_t>(win_feat);
                                    for (std::size_t d = ndim; d-- > 0;) {
                                        cached_coords[d] = static_cast<std::int64_t>(rem % shape[d]);
                                        rem /= shape[d];
                                    }
                                }
                                for (std::size_t d = 0; d < ndim; ++d) {
                                    coord_indices[d * count + idx] = cached_coords[d];
                                }
                            }
                        }
                    }
                }
            });
        }
    }
    return true;
}

template <class DistT>
void cdt_impl(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    CdtMetric metric,
    DistT* distances,
    std::int64_t* indices) {
    const std::size_t ndim = shape.size();
    const std::size_t count = validate_shape_product(shape, "distance_transform_cdt_into");
    if (!distances && !indices) {
        throw std::invalid_argument("distance_transform_cdt_into requires at least one output buffer");
    }
    if (count == 0) {
        return;
    }
    if (!mask) {
        throw std::invalid_argument("distance_transform_cdt_into requires valid mask");
    }

    bool any_zero = false;
    for (std::size_t i = 0; i < count; ++i) {
        if (mask[i] == 0) {
            any_zero = true;
            break;
        }
    }
    if (!any_zero) {
        if (distances) {
            std::fill_n(distances, count, DistT(-1));
        }
        if (indices) {
            std::vector<std::size_t> coord(ndim, 0);
            for (std::size_t i = 0; i < count; ++i) {
                for (std::size_t d = 0; d < ndim; ++d) {
                    indices[d * count + i] = static_cast<std::int64_t>(coord[d]);
                }
                for (std::size_t d = ndim; d-- > 0;) {
                    if (++coord[d] < shape[d]) {
                        break;
                    }
                    coord[d] = 0;
                }
            }
        }
        return;
    }

    std::int64_t max_dist = 1;
    for (std::size_t extent : shape) {
        max_dist += static_cast<std::int64_t>(extent);
    }

    std::vector<std::int64_t> owned_dist;
    std::int64_t* dist = nullptr;
    if constexpr (std::is_same_v<DistT, std::int64_t>) {
        if (distances) {
            dist = distances;
        }
    }
    if (!dist) {
        owned_dist.resize(count);
        dist = owned_dist.data();
    }

    std::vector<std::uint64_t> feat;
    if (indices) {
        feat.resize(count);
    }

    if (metric == CdtMetric::cityblock) {
        std::vector<std::size_t> strides(ndim, 1);
        for (std::size_t d = ndim; d-- > 1;) {
            strides[d - 1] = strides[d] * shape[d];
        }
        std::vector<std::size_t> coord(ndim, 0);
        // Forward raster pass
        for (std::size_t i = 0; i < count; ++i) {
            if (mask[i] == 0) {
                dist[i] = 0;
                if (indices) {
                    feat[i] = static_cast<std::uint64_t>(i);
                }
            } else {
                std::int64_t best = max_dist;
                std::uint64_t best_f = kAbsentFeature;
                for (std::size_t d = 0; d < ndim; ++d) {
                    if (coord[d] > 0) {
                        const std::size_t nb = i - strides[d];
                        const std::int64_t cand = dist[nb] + 1;
                        if (cand < best) {
                            best = cand;
                            if (indices) {
                                best_f = feat[nb];
                            }
                        }
                    }
                }
                dist[i] = best;
                if (indices) {
                    feat[i] = best_f;
                }
            }
            if (i + 1 < count) {
                for (std::size_t d = ndim; d-- > 0;) {
                    if (++coord[d] < shape[d]) {
                        break;
                    }
                    coord[d] = 0;
                }
            }
        }
        // Backward raster pass
        for (std::size_t d = 0; d < ndim; ++d) {
            coord[d] = shape[d] - 1;
        }
        for (std::size_t i = count; i-- > 0;) {
            if (dist[i] > 0) {
                std::int64_t best = dist[i];
                std::uint64_t best_f = indices ? feat[i] : 0;
                for (std::size_t d = 0; d < ndim; ++d) {
                    if (coord[d] + 1 < shape[d]) {
                        const std::size_t nb = i + strides[d];
                        const std::int64_t cand = dist[nb] + 1;
                        if (cand < best) {
                            best = cand;
                            if (indices) {
                                best_f = feat[nb];
                            }
                        }
                    }
                }
                dist[i] = best;
                if (indices) {
                    feat[i] = best_f;
                }
            }
            if (i > 0) {
                for (std::size_t d = ndim; d-- > 0;) {
                    if (coord[d] > 0) {
                        --coord[d];
                        break;
                    }
                    coord[d] = shape[d] - 1;
                }
            }
        }
    } else {
        // Chessboard L_inf: exact O(DN) separable two-pass 1D transform per axis.
        for (std::size_t i = 0; i < count; ++i) {
            if (mask[i] == 0) {
                dist[i] = 0;
                if (indices) {
                    feat[i] = static_cast<std::uint64_t>(i);
                }
            } else {
                dist[i] = max_dist;
                if (indices) {
                    feat[i] = kAbsentFeature;
                }
            }
        }
        const int workers = resolve_workers(count, 0);
        std::size_t stride = 1;
        struct Node {
            std::int64_t pos;
            std::int64_t val;
            std::uint64_t feat;
        };
        for (std::size_t d = ndim; d-- > 0;) {
            const std::size_t len = shape[d];
            const std::size_t span = len * stride;
            const std::size_t lines = count / len;
            const int team = static_cast<int>(std::min<std::size_t>(lines, static_cast<std::size_t>(workers)));
            detail::partition(lines, team, [&](std::size_t begin, std::size_t end, std::size_t) {
                std::vector<std::int64_t> line_d(len);
                std::vector<std::uint64_t> line_f(indices ? len : 0);
                std::vector<std::int64_t> left_d(len);
                std::vector<std::uint64_t> left_f(indices ? len : 0);
                std::vector<Node> dq(len);
                for (std::size_t line = begin; line < end; ++line) {
                    const std::size_t block = line / stride;
                    const std::size_t start = block * span + (line % stride);
                    for (std::size_t q = 0, idx = start; q < len; ++q, idx += stride) {
                        line_d[q] = dist[idx];
                        if (indices) {
                            line_f[q] = feat[idx];
                        }
                    }
                    // Left-to-right sweep
                    std::size_t head = 0, tail = 0;
                    for (std::size_t q = 0; q < len; ++q) {
                        const std::int64_t iq = static_cast<std::int64_t>(q);
                        const std::int64_t fq = line_d[q];
                        while (tail > head && dq[tail - 1].val >= fq) {
                            --tail;
                        }
                        dq[tail++] = {iq, fq, indices ? line_f[q] : 0};
                        while (tail - head >= 2 && (iq - dq[head].pos) > dq[head + 1].val) {
                            ++head;
                        }
                        left_d[q] = std::max(dq[head].val, iq - dq[head].pos);
                        if (indices) {
                            left_f[q] = dq[head].feat;
                        }
                    }
                    // Right-to-left sweep & combine
                    head = 0;
                    tail = 0;
                    for (std::size_t q = len; q-- > 0;) {
                        const std::int64_t iq = static_cast<std::int64_t>(q);
                        const std::int64_t fq = line_d[q];
                        while (tail > head && dq[tail - 1].val >= fq) {
                            --tail;
                        }
                        dq[tail++] = {iq, fq, indices ? line_f[q] : 0};
                        while (tail - head >= 2 && (dq[head].pos - iq) > dq[head + 1].val) {
                            ++head;
                        }
                        const std::int64_t rd = std::max(dq[head].val, dq[head].pos - iq);
                        const std::size_t idx = start + q * stride;
                        if (left_d[q] <= rd) {
                            dist[idx] = left_d[q];
                            if (indices) {
                                feat[idx] = left_f[q];
                            }
                        } else {
                            dist[idx] = rd;
                            if (indices) {
                                feat[idx] = dq[head].feat;
                            }
                        }
                    }
                }
            });
            stride = span;
        }
    }

    if (distances && !std::is_same_v<DistT, std::int64_t>) {
        for (std::size_t i = 0; i < count; ++i) {
            distances[i] = static_cast<DistT>(dist[i]);
        }
    }
    if (indices) {
        for (std::size_t i = 0; i < count; ++i) {
            write_feature_coords<DistT>(feat[i], shape, count, i, indices);
        }
    }
}

template <class DistT>
void sdt_impl(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    DistT* distances,
    int workers) {
    const std::size_t count = validate_shape_product(shape, "signed_distance_transform_into");
    const auto spacings = resolve_sampling(shape, sampling, "signed_distance_transform_into");
    if (count == 0) {
        return;
    }
    if (!mask || !distances) {
        throw std::invalid_argument("signed_distance_transform_into requires valid mask and output");
    }

    std::vector<double> d_fg(count);
    std::vector<double> d_bg(count);
    std::vector<std::uint8_t> inv_mask(count);
    for (std::size_t i = 0; i < count; ++i) {
        inv_mask[i] = (mask[i] == 0) ? 1 : 0;
    }

    distance_transform_edt_into(mask, shape, spacings, d_fg.data(), nullptr, workers);
    distance_transform_edt_into(inv_mask.data(), shape, spacings, d_bg.data(), nullptr, workers);

    for (std::size_t i = 0; i < count; ++i) {
        distances[i] = static_cast<DistT>(d_fg[i] - d_bg[i]);
    }
}

} // namespace

template <class T>
void parabolic_envelope_nd_into(
    const T* src,
    T* dst,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    bool lower_envelope,
    double weight_scale) {
    if constexpr (std::is_same_v<T, double>) {
        parabolic_envelope_nd_double_impl(src, dst, shape, sampling, lower_envelope, weight_scale, 0);
    } else {
        const std::size_t count = validate_shape_product(shape, "parabolic_envelope_nd_into");
        if (!std::isfinite(weight_scale) || weight_scale < 0.0) {
            throw std::invalid_argument("parabolic_envelope_nd_into weight_scale must be finite and non-negative");
        }
        const auto spacings = resolve_sampling(shape, sampling, "parabolic_envelope_nd_into");
        if (count == 0) {
            return;
        }
        if (!src || !dst) {
            throw std::invalid_argument("parabolic_envelope_nd_into requires valid input/output buffers");
        }
        std::vector<double> buf(count);
        for (std::size_t i = 0; i < count; ++i) {
            buf[i] = static_cast<double>(src[i]);
        }
        parabolic_envelope_nd_double_impl(buf.data(), buf.data(), shape, spacings, lower_envelope, weight_scale, 0);
        for (std::size_t i = 0; i < count; ++i) {
            dst[i] = static_cast<T>(buf[i]);
        }
    }
}

template void parabolic_envelope_nd_into<float>(
    const float*, float*, std::span<const std::size_t>, std::span<const double>, bool, double);
template void parabolic_envelope_nd_into<double>(
    const double*, double*, std::span<const std::size_t>, std::span<const double>, bool, double);

void distance_transform_edt_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    double* distances,
    std::int64_t* indices,
    int workers) {
    edt_feature_transform_impl<double>(mask, shape, sampling, distances, indices, nullptr, workers, true);
}

void distance_transform_edt_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    float* distances,
    std::int64_t* indices,
    int workers) {
    edt_feature_transform_impl<float>(mask, shape, sampling, distances, indices, nullptr, workers, true);
}

bool distance_transform_edt_flat_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    double* distances,
    std::uint64_t* flat_indices,
    int workers) {
    return edt_feature_transform_impl<double>(mask, shape, sampling, distances, nullptr, flat_indices, workers, true);
}

void distance_transform_cdt_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    CdtMetric metric,
    std::int32_t* distances,
    std::int64_t* indices) {
    cdt_impl<std::int32_t>(mask, shape, metric, distances, indices);
}

void distance_transform_cdt_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    CdtMetric metric,
    std::int64_t* distances,
    std::int64_t* indices) {
    cdt_impl<std::int64_t>(mask, shape, metric, distances, indices);
}

void signed_distance_transform_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    double* distances,
    int workers) {
    sdt_impl<double>(mask, shape, sampling, distances, workers);
}

void signed_distance_transform_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    float* distances,
    int workers) {
    sdt_impl<float>(mask, shape, sampling, distances, workers);
}

} // namespace slimcv
