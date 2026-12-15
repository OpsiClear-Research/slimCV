#include "slimcv/epipolar.hpp"

#include <algorithm>
#include <cmath>

namespace slimcv {
namespace {

double dot(const double* row, double x, double y) {
    return row[0] * x + row[1] * y + row[2];
}

bool normalize(const double* points, std::size_t count, EpipolarScaling scaling,
               double* matrix) {
    std::fill_n(matrix, 9, 0.0);
    matrix[0] = matrix[4] = matrix[8] = 1.0;
    if (scaling == EpipolarScaling::raw) return true;
    if (count == 0) return false;

    double center_x = 0.0;
    double center_y = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        center_x += points[2 * i];
        center_y += points[2 * i + 1];
    }
    const auto n = static_cast<double>(count);
    center_x /= n;
    center_y /= n;
    double sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto x = points[2 * i] - center_x;
        const auto y = points[2 * i + 1] - center_y;
        const auto squared_radius = x * x + y * y;
        sum += scaling == EpipolarScaling::rms ? squared_radius : std::sqrt(squared_radius);
    }
    const auto scale = scaling == EpipolarScaling::rms
        ? std::sqrt(sum / (2.0 * n))
        : sum / n / std::sqrt(2.0);
    if (!(scale > 0) || !std::isfinite(scale)) return false;
    matrix[0] = matrix[4] = 1.0 / scale;
    matrix[2] = -center_x / scale;
    matrix[5] = -center_y / scale;
    return std::isfinite(matrix[0]) && std::isfinite(matrix[2]) && std::isfinite(matrix[5]);
}

}  // namespace

bool epipolar_lines(const double* points, std::size_t count,
                    const double* matrix, double* output) {
    bool finite = true;
    for (std::size_t i = 0; i < count; ++i) {
        const auto x = points[2 * i];
        const auto y = points[2 * i + 1];
        const auto a = dot(matrix, x, y);
        const auto b = dot(matrix + 3, x, y);
        const auto c = dot(matrix + 6, x, y);
        output[3 * i] = a;
        output[3 * i + 1] = b;
        output[3 * i + 2] = c;
        finite &= std::isfinite(a);
        finite &= std::isfinite(b);
        finite &= std::isfinite(c);
    }
    return finite;
}

bool epipolar_residuals(const double* src, const double* dst, std::size_t count,
                        const double* matrix, double* output) {
    const double transpose[] = {matrix[0], matrix[3], matrix[6],
                                matrix[1], matrix[4], matrix[7]};
    bool finite = true;
    for (std::size_t i = 0; i < count; ++i) {
        const auto x = src[2 * i];
        const auto y = src[2 * i + 1];
        const auto u = dst[2 * i];
        const auto v = dst[2 * i + 1];
        const auto a = dot(matrix, x, y);
        const auto b = dot(matrix + 3, x, y);
        const auto c = dot(matrix + 6, x, y);
        const auto d = dot(transpose, u, v);
        const auto e = dot(transpose + 3, u, v);
        const auto denominator = std::sqrt(a * a + b * b + d * d + e * e);
        const auto residual = u * a + v * b + c;
        if (denominator <= 1e-30) {
            output[i] = 0.0;
            finite &= std::isfinite(residual);
        } else {
            output[i] = std::abs(residual) / denominator;
        }
        finite &= std::isfinite(denominator);
        finite &= std::isfinite(output[i]);
    }
    return finite;
}

bool epipolar_constraints(const double* src, const double* dst, std::size_t count,
                          EpipolarScaling scaling, double* constraints,
                          double* src_matrix, double* dst_matrix) {
    if (!normalize(src, count, scaling, src_matrix) ||
        !normalize(dst, count, scaling, dst_matrix)) return false;

    bool finite = true;
    for (std::size_t i = 0; i < count; ++i) {
        const auto x = dot(src_matrix, src[2 * i], src[2 * i + 1]);
        const auto y = dot(src_matrix + 3, src[2 * i], src[2 * i + 1]);
        const auto u = dot(dst_matrix, dst[2 * i], dst[2 * i + 1]);
        const auto v = dot(dst_matrix + 3, dst[2 * i], dst[2 * i + 1]);
        const double row[] = {u * x, u * y, u, v * x, v * y, v, x, y, 1.0};
        std::copy_n(row, 9, constraints + 9 * i);
        for (const auto value : row) finite &= std::isfinite(value);
    }
    return finite;
}

void epipolar_matrix(const double* u, const double* singular_values, const double* vt,
                     const double* src_matrix, const double* dst_matrix,
                     bool essential, double* matrix) {
    const auto mean = (singular_values[0] + singular_values[1]) / 2.0;
    const auto s0 = essential ? mean : singular_values[0];
    const auto s1 = essential ? mean : singular_values[1];
    double projected[9];
    double unconditioned[9];
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            projected[3 * row + column] =
                u[3 * row] * s0 * vt[column] + u[3 * row + 1] * s1 * vt[3 + column];
        }
    }
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            unconditioned[3 * row + column] =
                dst_matrix[row] * projected[column] +
                dst_matrix[3 + row] * projected[3 + column] +
                dst_matrix[6 + row] * projected[6 + column];
        }
    }
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            matrix[3 * row + column] =
                unconditioned[3 * row] * src_matrix[column] +
                unconditioned[3 * row + 1] * src_matrix[3 + column] +
                unconditioned[3 * row + 2] * src_matrix[6 + column];
        }
    }
}

namespace {

void svd3x3(const double* a, double* u, double* s, double* v) {
    double b[9];
    std::copy_n(a, 9, b);
    std::fill_n(u, 9, 0.0);
    std::fill_n(v, 9, 0.0);
    u[0] = u[4] = u[8] = 1.0;
    v[0] = v[4] = v[8] = 1.0;

    for (std::size_t i = 0; i < 9; ++i) {
        if (!std::isfinite(b[i])) {
            s[0] = s[1] = s[2] = std::numeric_limits<double>::quiet_NaN();
            return;
        }
    }

    constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 30; ++sweep) {
        double off_sq = 0.0;
        for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) {
                if (p != q) off_sq += b[3 * p + q] * b[3 * p + q];
            }
        }
        if (off_sq <= 1e-30) break;

        for (const auto& pair : pairs) {
            const int p = pair[0], q = pair[1];
            const double bpp = b[3 * p + p], bpq = b[3 * p + q];
            const double bqp = b[3 * q + p], bqq = b[3 * q + q];
            if (std::abs(bpq) + std::abs(bqp) == 0.0) continue;

            // Symmetrize the 2x2 block via a left Givens rotation by phi.
            const double sum_diag = bpp + bqq;
            const double diff_off = bqp - bpq;
            double c1 = 1.0, s1 = 0.0;
            if (diff_off != 0.0) {
                const double h = std::hypot(sum_diag, diff_off);
                c1 = sum_diag / h;
                s1 = diff_off / h;
            }
            const double mpp = c1 * bpp + s1 * bqp;
            const double mpq = c1 * bpq + s1 * bqq;
            const double mqp = -s1 * bpp + c1 * bqp;
            const double mqq = -s1 * bpq + c1 * bqq;

            // Diagonalize the symmetrized 2x2 block via theta.
            const double off = 0.5 * (mpq + mqp);
            double c2 = 1.0, s2 = 0.0;
            if (off != 0.0) {
                const double tau = (mpp - mqq) / (2.0 * off);
                const double t = std::copysign(1.0 / (std::abs(tau) + std::hypot(1.0, tau)), tau);
                c2 = 1.0 / std::hypot(1.0, t);
                s2 = t * c2;
            }

            // Combined left rotation L = R(theta) * R(phi).
            const double cl = c2 * c1 - s2 * s1;
            const double sl = c2 * s1 + s2 * c1;

            for (int col = 0; col < 3; ++col) {
                const double rp = b[3 * p + col], rq = b[3 * q + col];
                b[3 * p + col] = cl * rp + sl * rq;
                b[3 * q + col] = -sl * rp + cl * rq;
            }
            for (int row = 0; row < 3; ++row) {
                const double bp = b[3 * row + p], bq = b[3 * row + q];
                b[3 * row + p] = c2 * bp + s2 * bq;
                b[3 * row + q] = -s2 * bp + c2 * bq;

                const double up = u[3 * row + p], uq = u[3 * row + q];
                u[3 * row + p] = cl * up + sl * uq;
                u[3 * row + q] = -sl * up + cl * uq;

                const double vp = v[3 * row + p], vq = v[3 * row + q];
                v[3 * row + p] = c2 * vp + s2 * vq;
                v[3 * row + q] = -s2 * vp + c2 * vq;
            }
        }
    }

    int order[3] = {0, 1, 2};
    double vals[3] = {b[0], b[4], b[8]};
    for (int k = 0; k < 3; ++k) {
        if (vals[k] < 0.0) {
            vals[k] = -vals[k];
            for (int row = 0; row < 3; ++row) u[3 * row + k] = -u[3 * row + k];
        }
    }
    if (vals[order[0]] < vals[order[1]]) std::swap(order[0], order[1]);
    if (vals[order[1]] < vals[order[2]]) std::swap(order[1], order[2]);
    if (vals[order[0]] < vals[order[1]]) std::swap(order[0], order[1]);

    double u_sorted[9], v_sorted[9];
    for (int k = 0; k < 3; ++k) {
        s[k] = vals[order[k]];
        for (int row = 0; row < 3; ++row) {
            u_sorted[3 * row + k] = u[3 * row + order[k]];
            v_sorted[3 * row + k] = v[3 * row + order[k]];
        }
    }
    std::copy_n(u_sorted, 9, u);
    std::copy_n(v_sorted, 9, v);
}

}  // namespace

void epipolar_matrix_exact(const double* raw_matrix, const double* src_matrix,
                           const double* dst_matrix, double* matrix) {
    double unconditioned[9];
    double full[9];
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            unconditioned[3 * row + column] =
                dst_matrix[row] * raw_matrix[column] +
                dst_matrix[3 + row] * raw_matrix[3 + column] +
                dst_matrix[6 + row] * raw_matrix[6 + column];
        }
    }
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            full[3 * row + column] =
                unconditioned[3 * row] * src_matrix[column] +
                unconditioned[3 * row + 1] * src_matrix[3 + column] +
                unconditioned[3 * row + 2] * src_matrix[6 + column];
        }
    }
    double u[9], s[3], v[9];
    svd3x3(full, u, s, v);
    const double mean = 0.5 * (s[0] + s[1]);
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            matrix[3 * row + column] =
                mean * (u[3 * row] * v[3 * column] + u[3 * row + 1] * v[3 * column + 1]);
        }
    }
}

void epipolar_matrix_exact(const double* u, const double* singular_values, const double* vt,
                           const double* src_matrix, const double* dst_matrix,
                           double* matrix) {
    double raw[9];
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            raw[3 * row + column] =
                u[3 * row] * singular_values[0] * vt[column] +
                u[3 * row + 1] * singular_values[1] * vt[3 + column] +
                u[3 * row + 2] * singular_values[2] * vt[6 + column];
        }
    }
    epipolar_matrix_exact(raw, src_matrix, dst_matrix, matrix);
}

}  // namespace slimcv
