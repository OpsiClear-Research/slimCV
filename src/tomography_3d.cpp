#include "slimcv/tomography_3d.hpp"
#include "slimcv/fft.hpp"
#include "slimcv/worker_scope.hpp"
#include "execution.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

constexpr double kPi = 3.14159265358979323846;

void validate_geometry(const ConeBeamGeometry& geom, const double* angles) {
    if (geom.n_angles == 0 || geom.det_v == 0 || geom.det_u == 0) {
        throw std::invalid_argument("projection dimensions must be positive");
    }
    if (geom.volume_shape[0] == 0 || geom.volume_shape[1] == 0 || geom.volume_shape[2] == 0) {
        throw std::invalid_argument("volume_shape extents must be positive");
    }
    if (!std::isfinite(geom.dso) || geom.dso <= 0.0) {
        throw std::invalid_argument("dso must be finite and positive");
    }
    if (!std::isfinite(geom.dsd) || geom.dsd <= 0.0) {
        throw std::invalid_argument("dsd must be finite and positive");
    }
    if (!angles) {
        throw std::invalid_argument("angles pointer must be non-null");
    }
    for (std::size_t k = 0; k < geom.n_angles; ++k) {
        if (!std::isfinite(angles[k])) {
            throw std::invalid_argument("angles must be finite");
        }
    }
}

template <class T>
void validate_projections_finite(const T* projections, std::size_t count) {
    if (!projections) {
        throw std::invalid_argument("projections pointer must be non-null");
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(static_cast<double>(projections[i]))) {
            throw std::invalid_argument("projections must contain finite values");
        }
    }
}

inline int fast_floor(double v) noexcept {
    const int i = static_cast<int>(v);
    return i - (v < static_cast<double>(i));
}

// Frequency response matching 2D tomography ramp/windowed ramp filters (range [0, 1]).
std::vector<double> build_frequency_filter(std::size_t size, ConeBeamFilter filter) {
    const std::size_t bins = size / 2 + 1;
    std::vector<double> result(bins, 1.0);
    if (filter == ConeBeamFilter::none) {
        return result;
    }

    std::vector<double> impulse(size, 0.0);
    impulse[0] = 0.25;
    for (std::size_t index = 1; index < size; index += 2) {
        const double x = kPi * static_cast<double>(std::min(index, size - index));
        impulse[index] = -1.0 / (x * x);
    }

    std::vector<std::complex<double>> spectrum(bins);
    const std::array<std::size_t, 1> shape{size};
    const std::array<std::size_t, 1> axes{0};
    rfftn_into(impulse.data(), spectrum.data(), shape, axes);

    const double cosine_step = 2.0 * kPi / static_cast<double>(size - 1);
    for (std::size_t i = 0; i < bins; ++i) {
        const double omega = kPi * static_cast<double>(i) / static_cast<double>(size);
        const std::size_t shifted = (i + size / 2) % size;
        double window = 1.0;
        switch (filter) {
            case ConeBeamFilter::shepp_logan:
                if (i > 0) window = std::sin(omega) / omega;
                break;
            case ConeBeamFilter::cosine:
                window = std::sin(kPi * static_cast<double>(shifted) / static_cast<double>(size));
                break;
            case ConeBeamFilter::hamming:
            case ConeBeamFilter::hann: {
                const std::size_t opposite = (size / 2 + size - i) % size;
                const double mean_cosine =
                    0.5 * (std::cos(cosine_step * static_cast<double>(shifted)) +
                           std::cos(cosine_step * static_cast<double>(opposite)));
                window = (filter == ConeBeamFilter::hamming)
                    ? (0.54 - 0.46 * mean_cosine)
                    : (0.5 - 0.5 * mean_cosine);
                break;
            }
            case ConeBeamFilter::ramp:
            case ConeBeamFilter::none:
            default:
                break;
        }
        result[i] = 2.0 * spectrum[i].real() * window;
    }
    return result;
}

template <class T>
std::vector<double> preweight_and_filter_fdk(
    const T* projections,
    const ConeBeamGeometry& geom,
    ConeBeamFilter filter) {
    const std::size_t n_ang = geom.n_angles;
    const std::size_t dv = geom.det_v;
    const std::size_t du = geom.det_u;
    const double dsd = geom.dsd;
    const double dsd_sq = dsd * dsd;
    const double cu = 0.5 * static_cast<double>(du - 1);
    const double cv = 0.5 * static_cast<double>(dv - 1);
    const std::size_t plane_sz = dv * du;

    if (filter == ConeBeamFilter::none) {
        std::vector<double> weighted(n_ang * plane_sz);
        for (std::size_t k = 0; k < n_ang; ++k) {
            const T* src_plane = projections + k * plane_sz;
            double* dst_plane = weighted.data() + k * plane_sz;
            for (std::size_t iv = 0; iv < dv; ++iv) {
                const double v = static_cast<double>(iv) - cv;
                const double v_sq = v * v;
                for (std::size_t iu = 0; iu < du; ++iu) {
                    const double u = static_cast<double>(iu) - cu;
                    const double w = dsd / std::sqrt(dsd_sq + u * u + v_sq);
                    dst_plane[iv * du + iu] = static_cast<double>(src_plane[iv * du + iu]) * w;
                }
            }
        }
        return weighted;
    }

    std::size_t fft_size = 64;
    while (fft_size < 2 * du) {
        fft_size *= 2;
    }
    const auto response = build_frequency_filter(fft_size, filter);
    const std::size_t bins = response.size();
    const std::size_t n_rows = n_ang * dv;

    std::vector<double> spatial(n_rows * fft_size, 0.0);
    for (std::size_t k = 0; k < n_ang; ++k) {
        const T* src_plane = projections + k * plane_sz;
        for (std::size_t iv = 0; iv < dv; ++iv) {
            const double v = static_cast<double>(iv) - cv;
            const double v_sq = v * v;
            double* row_dst = spatial.data() + (k * dv + iv) * fft_size;
            for (std::size_t iu = 0; iu < du; ++iu) {
                const double u = static_cast<double>(iu) - cu;
                const double w = dsd / std::sqrt(dsd_sq + u * u + v_sq);
                row_dst[iu] = static_cast<double>(src_plane[iv * du + iu]) * w;
            }
        }
    }

    std::vector<std::complex<double>> spectrum(n_rows * bins);
    const std::array<std::size_t, 2> fft_shape{n_rows, fft_size};
    const std::array<std::size_t, 1> fft_axes{1};
    rfftn_into(spatial.data(), spectrum.data(), fft_shape, fft_axes);

    for (std::size_t r = 0; r < n_rows; ++r) {
        std::complex<double>* row_spec = spectrum.data() + r * bins;
        for (std::size_t f = 0; f < bins; ++f) {
            row_spec[f] *= response[f];
        }
    }

    irfftn_into(spectrum.data(), spatial.data(), fft_shape, fft_axes);

    std::vector<double> filtered(n_ang * plane_sz);
    for (std::size_t r = 0; r < n_rows; ++r) {
        std::copy_n(spatial.data() + r * fft_size, du, filtered.data() + r * du);
    }
    return filtered;
}

template <class T>
std::vector<double> iradon_fdk_impl(
    const T* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    ConeBeamFilter filter) {
    validate_geometry(geom, angles);
    const std::size_t n_ang = geom.n_angles;
    const std::size_t dv = geom.det_v;
    const std::size_t du = geom.det_u;
    validate_projections_finite(projections, n_ang * dv * du);

    const std::vector<double> filtered = preweight_and_filter_fdk(projections, geom, filter);

    const std::size_t nz = geom.volume_shape[0];
    const std::size_t ny = geom.volume_shape[1];
    const std::size_t nx = geom.volume_shape[2];
    const std::size_t plane_sz = dv * du;

    const double dso = geom.dso;
    const double dsd = geom.dsd;
    const double dso_sq = dso * dso;
    const double cu = 0.5 * static_cast<double>(du - 1);
    const double cv = 0.5 * static_cast<double>(dv - 1);
    const double cx = 0.5 * static_cast<double>(nx - 1);
    const double cy = 0.5 * static_cast<double>(ny - 1);
    const double cz = 0.5 * static_cast<double>(nz - 1);
    const double scale = (kPi / (2.0 * static_cast<double>(n_ang))) * (dsd / dso);

    std::vector<double> cos_a(n_ang), sin_a(n_ang);
    for (std::size_t k = 0; k < n_ang; ++k) {
        cos_a[k] = std::cos(angles[k]);
        sin_a[k] = std::sin(angles[k]);
    }

    std::vector<double> volume(nz * ny * nx, 0.0);
    const std::size_t total_work = nz * ny * nx * n_ang;
    const int workers = detail::active_workers(total_work);

    const int idv = static_cast<int>(dv);
    const int idu = static_cast<int>(du);

    detail::partition(nz, std::min<int>(workers, static_cast<int>(nz)),
        [&](std::size_t z_begin, std::size_t z_end, std::size_t) {
            for (std::size_t iz = z_begin; iz < z_end; ++iz) {
                const double z = static_cast<double>(iz) - cz;
                for (std::size_t iy = 0; iy < ny; ++iy) {
                    const double y = static_cast<double>(iy) - cy;
                    double* row_out = volume.data() + (iz * ny + iy) * nx;
                    for (std::size_t ix = 0; ix < nx; ++ix) {
                        const double x = static_cast<double>(ix) - cx;
                        double acc = 0.0;
                        for (std::size_t k = 0; k < n_ang; ++k) {
                            const double c = cos_a[k];
                            const double s = sin_a[k];
                            // FORMAL_PIN_START:FDK_RAY_BOUNDS
                            const double U = dso - (x * c + y * s);
                            if (U <= 1e-9) continue;

                            const double ratio = dsd / U;
                            const double u_pos = ratio * (-x * s + y * c) + cu;
                            const double v_pos = ratio * z + cv;

                            const int iv0 = fast_floor(v_pos);
                            const int iu0 = fast_floor(u_pos);
                            if (iv0 < -1 || iv0 >= idv || iu0 < -1 || iu0 >= idu) {
                                continue;
                            }

                            const double fv = v_pos - static_cast<double>(iv0);
                            const double fu = u_pos - static_cast<double>(iu0);
                            const double wv0 = 1.0 - fv;
                            const double wu0 = 1.0 - fu;
                            const double* proj = filtered.data() + k * plane_sz;

                            double val = 0.0;
                            if (iv0 >= 0 && iv0 + 1 < idv && iu0 >= 0 && iu0 + 1 < idu) {
                                const double* r0 = proj + static_cast<std::size_t>(iv0) * du + iu0;
                                const double* r1 = r0 + du;
                                const double top = wu0 * r0[0] + fu * r0[1];
                                const double bot = wu0 * r1[0] + fu * r1[1];
                                val = wv0 * top + fv * bot;
                            } else {
                                if (iv0 >= 0 && iv0 < idv) {
                                    const double* r0 = proj + static_cast<std::size_t>(iv0) * du;
                                    if (iu0 >= 0 && iu0 < idu) val += wv0 * wu0 * r0[iu0];
                                    if (iu0 + 1 >= 0 && iu0 + 1 < idu) val += wv0 * fu * r0[iu0 + 1];
                                }
                                if (iv0 + 1 >= 0 && iv0 + 1 < idv) {
                                    const double* r1 = proj + static_cast<std::size_t>(iv0 + 1) * du;
                                    if (iu0 >= 0 && iu0 < idu) val += fv * wu0 * r1[iu0];
                                    if (iu0 + 1 >= 0 && iu0 + 1 < idu) val += fv * fu * r1[iu0 + 1];
                                }
                            }
                            // FORMAL_PIN_END:FDK_RAY_BOUNDS
                            acc += (dso_sq / (U * U)) * val;
                        }
                        row_out[ix] = acc * scale;
                    }
                }
            }
        });

    return volume;
}

inline bool clip_ray_box(
    double s_idx,
    double d,
    double bmin,
    double bmax,
    double& tmin,
    double& tmax) noexcept {
    if (std::abs(d) < 1e-12) {
        return s_idx >= bmin && s_idx <= bmax;
    }
    const double inv_d = 1.0 / d;
    double t0 = (bmin - s_idx) * inv_d;
    double t1 = (bmax - s_idx) * inv_d;
    if (t0 > t1) std::swap(t0, t1);
    if (t0 > tmin) tmin = t0;
    if (t1 < tmax) tmax = t1;
    return tmin <= tmax;
}

template <bool IsForward>
void apply_cone_beam_operator(
    const double* in_buf,
    const double* angles,
    const ConeBeamGeometry& geom,
    double* out_buf) {
    validate_geometry(geom, angles);
    if (!in_buf || !out_buf) {
        throw std::invalid_argument("input and output buffers must be non-null");
    }

    const std::size_t n_ang = geom.n_angles;
    const std::size_t dv = geom.det_v;
    const std::size_t du = geom.det_u;
    const std::size_t nz = geom.volume_shape[0];
    const std::size_t ny = geom.volume_shape[1];
    const std::size_t nx = geom.volume_shape[2];
    const std::size_t plane_sz = dv * du;
    const std::size_t vol_sz = nz * ny * nx;
    const int inz = static_cast<int>(nz);
    const int iny = static_cast<int>(ny);
    const int inx = static_cast<int>(nx);

    const double dso = geom.dso;
    const double dsd = geom.dsd;
    const double d_det = dso - dsd;
    const double cu = 0.5 * static_cast<double>(du - 1);
    const double cv = 0.5 * static_cast<double>(dv - 1);
    const double cx = 0.5 * static_cast<double>(nx - 1);
    const double cy = 0.5 * static_cast<double>(ny - 1);
    const double cz = 0.5 * static_cast<double>(nz - 1);

    const double bmin_x = -0.5;
    const double bmax_x = static_cast<double>(nx) - 0.5;
    const double bmin_y = -0.5;
    const double bmax_y = static_cast<double>(ny) - 0.5;
    const double bmin_z = -0.5;
    const double bmax_z = static_cast<double>(nz) - 0.5;

    std::vector<double> cos_a(n_ang), sin_a(n_ang);
    for (std::size_t k = 0; k < n_ang; ++k) {
        cos_a[k] = std::cos(angles[k]);
        sin_a[k] = std::sin(angles[k]);
    }

    const std::size_t total_rays = n_ang * plane_sz;
    const std::size_t est_steps = std::max<std::size_t>({nz, ny, nx});
    const int workers = detail::active_workers(total_rays * est_steps);

    auto trace_angle_range = [&](std::size_t k_begin, std::size_t k_end, double* target_buf) {
        for (std::size_t k = k_begin; k < k_end; ++k) {
            const double c = cos_a[k];
            const double s = sin_a[k];
            const double sx = dso * c;
            const double sy = dso * s;
            const double sx_idx = sx + cx;
            const double sy_idx = sy + cy;
            const double sz_idx = cz;
            const double d0x = d_det * c;
            const double d0y = d_det * s;

            for (std::size_t iv = 0; iv < dv; ++iv) {
                const double v = static_cast<double>(iv) - cv;
                for (std::size_t iu = 0; iu < du; ++iu) {
                    const double u = static_cast<double>(iu) - cu;
                    const double px = d0x - u * s;
                    const double py = d0y + u * c;
                    const double pz = v;

                    const double rx = px - sx;
                    const double ry = py - sy;
                    const double rz = pz;
                    const double inv_norm = 1.0 / std::sqrt(rx * rx + ry * ry + rz * rz);
                    const double dx = rx * inv_norm;
                    const double dy = ry * inv_norm;
                    const double dz = rz * inv_norm;

                    double tmin = 0.0;
                    double tmax = std::numeric_limits<double>::infinity();
                    if (!clip_ray_box(sx_idx, dx, bmin_x, bmax_x, tmin, tmax) ||
                        !clip_ray_box(sy_idx, dy, bmin_y, bmax_y, tmin, tmax) ||
                        !clip_ray_box(sz_idx, dz, bmin_z, bmax_z, tmin, tmax) ||
                        tmax <= tmin + 1e-12) {
                        if constexpr (IsForward) {
                            target_buf[k * plane_sz + iv * du + iu] = 0.0;
                        }
                        continue;
                    }

                    const double seg_len = tmax - tmin;
                    const std::size_t n_steps = std::max<std::size_t>(
                        1, static_cast<std::size_t>(std::ceil(seg_len * 2.0)));
                    const double ds = seg_len / static_cast<double>(n_steps);

                    if constexpr (IsForward) {
                        double ray_acc = 0.0;
                        for (std::size_t step = 0; step < n_steps; ++step) {
                            const double t = tmin + (static_cast<double>(step) + 0.5) * ds;
                            const double fx = sx_idx + t * dx;
                            const double fy = sy_idx + t * dy;
                            const double fz = sz_idx + t * dz;

                            const int ix0 = fast_floor(fx);
                            const int iy0 = fast_floor(fy);
                            const int iz0 = fast_floor(fz);
                            const double wx1 = fx - static_cast<double>(ix0);
                            const double wy1 = fy - static_cast<double>(iy0);
                            const double wz1 = fz - static_cast<double>(iz0);
                            const double wx0 = 1.0 - wx1;
                            const double wy0 = 1.0 - wy1;
                            const double wz0 = 1.0 - wz1;

                            if (iz0 >= 0 && iz0 + 1 < inz &&
                                iy0 >= 0 && iy0 + 1 < iny &&
                                ix0 >= 0 && ix0 + 1 < inx) {
                                const std::size_t base =
                                    (static_cast<std::size_t>(iz0) * ny + iy0) * nx + ix0;
                                const double* p00 = in_buf + base;
                                const double* p01 = p00 + nx;
                                const double* p10 = p00 + ny * nx;
                                const double* p11 = p10 + nx;
                                const double z0 = wy0 * (wx0 * p00[0] + wx1 * p00[1]) +
                                                  wy1 * (wx0 * p01[0] + wx1 * p01[1]);
                                const double z1 = wy0 * (wx0 * p10[0] + wx1 * p10[1]) +
                                                  wy1 * (wx0 * p11[0] + wx1 * p11[1]);
                                ray_acc += wz0 * z0 + wz1 * z1;
                            } else {
                                double sample = 0.0;
                                for (int az = 0; az < 2; ++az) {
                                    const int iz = iz0 + az;
                                    if (iz < 0 || iz >= inz) continue;
                                    const double wz = (az == 0) ? wz0 : wz1;
                                    for (int ay = 0; ay < 2; ++ay) {
                                        const int iy = iy0 + ay;
                                        if (iy < 0 || iy >= iny) continue;
                                        const double wzy = wz * ((ay == 0) ? wy0 : wy1);
                                        const double* row = in_buf +
                                            (static_cast<std::size_t>(iz) * ny + iy) * nx;
                                        if (ix0 >= 0 && ix0 < inx) {
                                            sample += wzy * wx0 * row[ix0];
                                        }
                                        if (ix0 + 1 >= 0 && ix0 + 1 < inx) {
                                            sample += wzy * wx1 * row[ix0 + 1];
                                        }
                                    }
                                }
                                ray_acc += sample;
                            }
                        }
                        target_buf[k * plane_sz + iv * du + iu] = ray_acc * ds;
                    } else {
                        const double ray_val = in_buf[k * plane_sz + iv * du + iu] * ds;
                        if (ray_val == 0.0) continue;
                        for (std::size_t step = 0; step < n_steps; ++step) {
                            const double t = tmin + (static_cast<double>(step) + 0.5) * ds;
                            const double fx = sx_idx + t * dx;
                            const double fy = sy_idx + t * dy;
                            const double fz = sz_idx + t * dz;

                            const int ix0 = fast_floor(fx);
                            const int iy0 = fast_floor(fy);
                            const int iz0 = fast_floor(fz);
                            const double wx1 = fx - static_cast<double>(ix0);
                            const double wy1 = fy - static_cast<double>(iy0);
                            const double wz1 = fz - static_cast<double>(iz0);
                            const double wx0 = 1.0 - wx1;
                            const double wy0 = 1.0 - wy1;
                            const double wz0 = 1.0 - wz1;

                            if (iz0 >= 0 && iz0 + 1 < inz &&
                                iy0 >= 0 && iy0 + 1 < iny &&
                                ix0 >= 0 && ix0 + 1 < inx) {
                                const std::size_t base =
                                    (static_cast<std::size_t>(iz0) * ny + iy0) * nx + ix0;
                                double* p00 = target_buf + base;
                                double* p01 = p00 + nx;
                                double* p10 = p00 + ny * nx;
                                double* p11 = p10 + nx;

                                const double r_z0 = ray_val * wz0;
                                const double r_z1 = ray_val * wz1;
                                const double r_00 = r_z0 * wy0;
                                const double r_01 = r_z0 * wy1;
                                const double r_10 = r_z1 * wy0;
                                const double r_11 = r_z1 * wy1;

                                p00[0] += r_00 * wx0;
                                p00[1] += r_00 * wx1;
                                p01[0] += r_01 * wx0;
                                p01[1] += r_01 * wx1;
                                p10[0] += r_10 * wx0;
                                p10[1] += r_10 * wx1;
                                p11[0] += r_11 * wx0;
                                p11[1] += r_11 * wx1;
                            } else {
                                for (int az = 0; az < 2; ++az) {
                                    const int iz = iz0 + az;
                                    if (iz < 0 || iz >= inz) continue;
                                    const double wz = (az == 0) ? wz0 : wz1;
                                    for (int ay = 0; ay < 2; ++ay) {
                                        const int iy = iy0 + ay;
                                        if (iy < 0 || iy >= iny) continue;
                                        const double rw = ray_val * wz * ((ay == 0) ? wy0 : wy1);
                                        double* row = target_buf +
                                            (static_cast<std::size_t>(iz) * ny + iy) * nx;
                                        if (ix0 >= 0 && ix0 < inx) {
                                            row[ix0] += rw * wx0;
                                        }
                                        if (ix0 + 1 >= 0 && ix0 + 1 < inx) {
                                            row[ix0 + 1] += rw * wx1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if constexpr (IsForward) {
        const int ang_workers = std::min<int>(workers, static_cast<int>(n_ang));
        detail::partition(n_ang, ang_workers, [&](std::size_t k_begin, std::size_t k_end, std::size_t) {
            trace_angle_range(k_begin, k_end, out_buf);
        });
    } else {
        std::fill_n(out_buf, vol_sz, 0.0);
        const int ang_workers = std::min<int>(workers, static_cast<int>(n_ang));
        if (ang_workers <= 1) {
            trace_angle_range(0, n_ang, out_buf);
        } else {
            std::vector<std::vector<double>> locals(static_cast<std::size_t>(ang_workers),
                                                    std::vector<double>(vol_sz, 0.0));
            detail::partition(n_ang, ang_workers, [&](std::size_t k_begin, std::size_t k_end, std::size_t wid) {
                trace_angle_range(k_begin, k_end, locals[wid].data());
            });
            for (const auto& loc : locals) {
                for (std::size_t i = 0; i < vol_sz; ++i) {
                    out_buf[i] += loc[i];
                }
            }
        }
    }
}

double dot_product(const double* a, const double* b, std::size_t n) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

double squared_norm(const double* a, std::size_t n) noexcept {
    return dot_product(a, a, n);
}

template <class T>
std::vector<double> iradon_cgls_impl(
    const T* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    int num_iter,
    double damping) {
    validate_geometry(geom, angles);
    if (num_iter < 0) {
        throw std::invalid_argument("num_iter must be non-negative");
    }
    if (!std::isfinite(damping) || damping < 0.0) {
        throw std::invalid_argument("damping must be finite and non-negative");
    }

    const std::size_t proj_sz = geom.n_angles * geom.det_v * geom.det_u;
    validate_projections_finite(projections, proj_sz);

    const std::size_t vol_sz = geom.volume_shape[0] * geom.volume_shape[1] * geom.volume_shape[2];
    std::vector<double> x(vol_sz, 0.0);
    if (num_iter == 0) {
        return x;
    }

    std::vector<double> r(proj_sz);
    for (std::size_t i = 0; i < proj_sz; ++i) {
        r[i] = static_cast<double>(projections[i]);
    }

    std::vector<double> s(vol_sz);
    cone_beam_adjoint_3d(r.data(), angles, geom, s.data());

    std::vector<double> p = s;
    std::vector<double> q(proj_sz);
    double gamma = squared_norm(s.data(), vol_sz);
    const double gamma0 = gamma;
    if (gamma0 == 0.0) {
        return x;
    }

    const double damp2 = damping * damping;

    for (int iter = 0; iter < num_iter; ++iter) {
        cone_beam_forward_3d(p.data(), angles, geom, q.data());
        double delta = squared_norm(q.data(), proj_sz);
        if (damp2 > 0.0) {
            delta += damp2 * squared_norm(p.data(), vol_sz);
        }
        if (!(delta > 0.0) || delta <= 1e-30 * gamma0) {
            break;
        }

        const double alpha = gamma / delta;
        for (std::size_t i = 0; i < vol_sz; ++i) {
            x[i] += alpha * p[i];
        }
        for (std::size_t i = 0; i < proj_sz; ++i) {
            r[i] -= alpha * q[i];
        }

        cone_beam_adjoint_3d(r.data(), angles, geom, s.data());
        if (damp2 > 0.0) {
            for (std::size_t i = 0; i < vol_sz; ++i) {
                s[i] -= damp2 * x[i];
            }
        }

        const double gamma_new = squared_norm(s.data(), vol_sz);
        if (gamma_new <= 1e-28 * gamma0) {
            break;
        }
        const double beta = gamma_new / gamma;
        for (std::size_t i = 0; i < vol_sz; ++i) {
            p[i] = s[i] + beta * p[i];
        }
        gamma = gamma_new;
    }

    return x;
}

}  // namespace

void cone_beam_forward_3d(
    const double* volume,
    const double* angles,
    const ConeBeamGeometry& geom,
    double* projections) {
    apply_cone_beam_operator<true>(volume, angles, geom, projections);
}

void cone_beam_adjoint_3d(
    const double* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    double* volume) {
    apply_cone_beam_operator<false>(projections, angles, geom, volume);
}

std::vector<double> iradon_fdk_3d(
    const float* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    ConeBeamFilter filter) {
    return iradon_fdk_impl(projections, angles, geom, filter);
}

std::vector<double> iradon_fdk_3d(
    const double* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    ConeBeamFilter filter) {
    return iradon_fdk_impl(projections, angles, geom, filter);
}

std::vector<double> iradon_cgls_3d(
    const float* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    int num_iter,
    double damping) {
    return iradon_cgls_impl(projections, angles, geom, num_iter, damping);
}

std::vector<double> iradon_cgls_3d(
    const double* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    int num_iter,
    double damping) {
    return iradon_cgls_impl(projections, angles, geom, num_iter, damping);
}

}  // namespace slimcv
