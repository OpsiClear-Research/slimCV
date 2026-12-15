#include "slimcv/geometric_models.hpp"
#include "execution.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>

namespace slimcv {
namespace {

using Pair = std::array<double, 2>;
using Triple = std::array<double, 3>;
using Matrix = std::array<Triple, 3>;
constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr double pi = 3.141592653589793238462643383279502884;

struct Normalization {
    Pair origin{};
    double scale = 0;
};

bool normalize(const double* points, std::size_t count, Normalization& output) {
    Pair origin{};
    for (std::size_t i = 0; i < count; ++i) {
        origin[0] += points[2 * i];
        origin[1] += points[2 * i + 1];
    }
    const auto samples = static_cast<double>(count);
    origin[0] /= samples;
    origin[1] /= samples;
    double norm = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double x = points[2 * i] - origin[0], y = points[2 * i + 1] - origin[1];
        norm += x * x + y * y;
    }
    const double scale = std::sqrt(norm / (2 * samples));
    if (!std::isfinite(scale) || scale < std::numeric_limits<double>::min()) {
        return false;
    }
    output = {origin, scale};
    return true;
}

double dot(const Triple& a, const Triple& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Triple cross(const Triple& a, const Triple& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

bool invert(const Matrix& input, Matrix& result) {
    const Matrix columns{cross(input[1], input[2]), cross(input[2], input[0]),
                         cross(input[0], input[1])};
    const double determinant = dot(input[0], columns[0]);
    const double scale = std::max({input[0][0], input[1][1], input[2][2]});
    if (!(determinant > 64 * epsilon * scale * scale * scale)) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) result[i][j] = columns[j][i] / determinant;
    }
    return true;
}

// Solve the real 3-by-3 reduced problem. Only one eigenvector may satisfy
// the positive ellipse constraint; nearly repeated roots defer to LAPACK.
bool ellipse_eigenvector(Matrix matrix, Triple& result) {
    const double mean = (matrix[0][0] + matrix[1][1] + matrix[2][2]) / 3;
    for (int i = 0; i < 3; ++i) matrix[i][i] -= mean;
    const double p = (dot(matrix[0], {matrix[0][0], matrix[1][0], matrix[2][0]})
        + dot(matrix[1], {matrix[0][1], matrix[1][1], matrix[2][1]})
        + dot(matrix[2], {matrix[0][2], matrix[1][2], matrix[2][2]})) / 6;
    if (!(p > 0)) return false;
    const double root = std::sqrt(p);
    const double argument = dot(matrix[0], cross(matrix[1], matrix[2])) / (2 * p * root);
    if (!(std::abs(argument) < 1 - 64 * epsilon)) return false;
    const double angle = std::acos(argument) / 3;
    bool found = false;
    for (int k = 0; k < 3; ++k) {
        const double eigenvalue = 2 * root * std::cos(angle + k * (2 * pi / 3));
        auto shifted = matrix;
        for (int i = 0; i < 3; ++i) shifted[i][i] -= eigenvalue;
        auto vector = cross(shifted[0], shifted[1]);
        double squared = dot(vector, vector);
        for (int i = 0; i < 2; ++i) {
            const auto candidate = cross(shifted[i], shifted[2]);
            const auto length = dot(candidate, candidate);
            if (length > squared) {
                vector = candidate;
                squared = length;
            }
        }
        if (4 * vector[0] * vector[2] - vector[1] * vector[1] > 64 * epsilon * squared) {
            if (found) return false;
            const double norm = std::sqrt(squared);
            for (int i = 0; i < 3; ++i) result[i] = vector[i] / norm;
            found = true;
        }
    }
    return found;
}

void jacobi_3x3(Matrix a, Matrix& vectors, Triple& values) {
    vectors = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
    constexpr std::array<std::pair<int, int>, 3> pairs{{{0, 1}, {0, 2}, {1, 2}}};
    for (int sweep = 0; sweep < 32; ++sweep) {
        const double off = std::max({std::abs(a[0][1]), std::abs(a[0][2]), std::abs(a[1][2])});
        const double diag = std::abs(a[0][0]) + std::abs(a[1][1]) + std::abs(a[2][2]);
        if (off <= epsilon * diag) break;
        for (const auto [p, q] : pairs) {
            const double apq = a[p][q];
            if (apq == 0.0) continue;
            const double tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            const double t = std::copysign(1.0, tau) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
            const double c = 1.0 / std::sqrt(1.0 + t * t);
            const double s = t * c;
            a[p][p] -= t * apq;
            a[q][q] += t * apq;
            a[p][q] = a[q][p] = 0.0;
            const int r = 3 - p - q;
            const double arp = a[r][p], arq = a[r][q];
            a[r][p] = a[p][r] = c * arp - s * arq;
            a[r][q] = a[q][r] = s * arp + c * arq;
            for (int k = 0; k < 3; ++k) {
                const double vp = vectors[k][p], vq = vectors[k][q];
                vectors[k][p] = c * vp - s * vq;
                vectors[k][q] = s * vp + c * vq;
            }
        }
    }
    values = {a[0][0], a[1][1], a[2][2]};
    for (int i = 0; i < 2; ++i) {
        int best = i;
        for (int j = i + 1; j < 3; ++j) {
            if (values[j] < values[best]) best = j;
        }
        if (best != i) {
            std::swap(values[i], values[best]);
            for (int k = 0; k < 3; ++k) std::swap(vectors[k][i], vectors[k][best]);
        }
    }
}

bool ellipse_eigenvector_jacobi(Matrix m, Triple& result) {
    for (int r = 0; r < 3; ++r) {
        for (int c = r + 1; c < 3; ++c) {
            const double sym = 0.5 * (m[r][c] + m[c][r]);
            m[r][c] = m[c][r] = sym;
        }
    }
    Matrix q{};
    Triple d{};
    jacobi_3x3(m, q, d);
    if (!(d[2] > 0.0) || d[1] < -64.0 * epsilon * d[2]) return false;
    if (d[0] <= 64.0 * epsilon * d[2]) {
        if (d[1] <= 64.0 * epsilon * d[2]) return false;
        const Triple v{q[0][0], q[1][0], q[2][0]};
        if (4.0 * v[0] * v[2] - v[1] * v[1] > 64.0 * epsilon) {
            result = v;
            return true;
        }
        return false;
    }
    const Triple inv_s{1.0 / std::sqrt(d[0]), 1.0 / std::sqrt(d[1]), 1.0 / std::sqrt(d[2])};
    Matrix m_inv_sqrt{};
    for (int r = 0; r < 3; ++r) {
        for (int c = r; c < 3; ++c) {
            const double val = q[r][0] * inv_s[0] * q[c][0]
                             + q[r][1] * inv_s[1] * q[c][1]
                             + q[r][2] * inv_s[2] * q[c][2];
            m_inv_sqrt[r][c] = m_inv_sqrt[c][r] = val;
        }
    }
    // B = M^{-1/2} * C1 * M^{-1/2}, where C1 = [[0,0,2],[0,-1,0],[2,0,0]].
    Matrix c1_m{};
    for (int c = 0; c < 3; ++c) {
        c1_m[0][c] = 2.0 * m_inv_sqrt[2][c];
        c1_m[1][c] = -m_inv_sqrt[1][c];
        c1_m[2][c] = 2.0 * m_inv_sqrt[0][c];
    }
    Matrix b{};
    for (int r = 0; r < 3; ++r) {
        for (int c = r; c < 3; ++c) {
            const double val = m_inv_sqrt[r][0] * c1_m[0][c]
                             + m_inv_sqrt[r][1] * c1_m[1][c]
                             + m_inv_sqrt[r][2] * c1_m[2][c];
            b[r][c] = b[c][r] = val;
        }
    }
    Matrix u{};
    Triple mu{};
    jacobi_3x3(b, u, mu);
    if (!(mu[2] > 0.0) || mu[1] > 0.0) return false;
    const Triple u2{u[0][2], u[1][2], u[2][2]};
    Triple v{dot(m_inv_sqrt[0], u2), dot(m_inv_sqrt[1], u2), dot(m_inv_sqrt[2], u2)};
    const double n2 = dot(v, v);
    if (!(n2 > 0.0) || !std::isfinite(n2)) return false;
    const double inv_n = 1.0 / std::sqrt(n2);
    for (double& x : v) x *= inv_n;
    if (!(4.0 * v[0] * v[2] - v[1] * v[1] > 64.0 * epsilon)) return false;
    result = v;
    return true;
}

struct EllipseCoefficients {
    double a_cos, a_sin, b_sin, b_cos;
};

EllipseCoefficients coefficients(EllipseParameters model) {
    const double c = std::cos(model.theta), s = std::sin(model.theta);
    return {model.axis_lengths[0] * c, model.axis_lengths[0] * s,
            model.axis_lengths[1] * s, model.axis_lengths[1] * c};
}

// Eberly's trig-free monotone rational Newton for point-to-ellipse distance.
bool ellipse_distance_eberly(double px, double py, double cx, double cy,
                             double cos_t, double sin_t, double abs_a, double abs_b,
                             double& output) {
    const double dx = px - cx;
    const double dy = py - cy;
    if (!std::isfinite(dx) || !std::isfinite(dy)) return false;
    const double u_rot = cos_t * dx + sin_t * dy;
    const double v_rot = -sin_t * dx + cos_t * dy;
    double y0 = std::abs(u_rot);
    double y1 = std::abs(v_rot);
    double e0 = abs_a;
    double e1 = abs_b;
    if (e0 < e1) {
        std::swap(e0, e1);
        std::swap(y0, y1);
    }
    if (e0 == 0.0) {
        output = std::hypot(y0, y1);
        return std::isfinite(output);
    }
    if (e1 == 0.0) {
        output = std::hypot(std::max(0.0, y0 - e0), y1);
        return std::isfinite(output);
    }
    if (y1 == 0.0) {
        const double ratio = e1 / e0;
        const double cusp = e0 * (1.0 - ratio * ratio);
        if (y0 < cusp) {
            const double x0 = y0 / (1.0 - ratio * ratio);
            const double x_ratio = x0 / e0;
            const double x1 = e1 * std::sqrt(std::max(0.0, 1.0 - x_ratio * x_ratio));
            output = std::hypot(x0 - y0, x1);
        } else {
            output = std::abs(y0 - e0);
        }
        return std::isfinite(output);
    }
    if (y0 == 0.0) {
        output = std::abs(y1 - e1);
        return std::isfinite(output);
    }
    const double z0 = y0 / e0;
    const double z1 = y1 / e1;
    const double g = z0 * z0 + z1 * z1 - 1.0;
    if (g == 0.0) {
        output = 0.0;
        return true;
    }
    const double er = e0 / e1;
    const double r0 = er * er;
    const double dr = r0 - 1.0;
    double u;
    if (dr == 0.0) {
        u = std::hypot(z0, z1);
    } else {
        double u_lo = (g < 0.0) ? z1 : 1.0;
        double u_hi = (g < 0.0) ? 1.0 : std::hypot(r0 * z0, z1);
        if (!std::isfinite(u_lo) || !std::isfinite(u_hi)) return false;
        u = std::clamp(std::hypot(z0, z1), u_lo, u_hi);
        for (int iter = 0; iter < 64; ++iter) {
            const double denom0 = u + dr;
            const double n0 = (r0 * z0) / denom0;
            const double n1 = z1 / u;
            const double f = n0 * n0 + n1 * n1 - 1.0;
            if (f > 0.0) u_lo = u;
            else u_hi = u;
            if (std::abs(f) <= 1e-14 || (u_hi - u_lo) <= 1e-15 * (1.0 + u)) break;
            const double df = -2.0 * ((n0 * n0) / denom0 + (n1 * n1) / u);
            if (!(df < 0.0) || !std::isfinite(df)) {
                u = 0.5 * (u_lo + u_hi);
                continue;
            }
            const double u_next = u - f / df;
            if ((iter & 7) != 7 && u_next > u_lo && u_next < u_hi) {
                u = u_next;
            } else {
                u = 0.5 * (u_lo + u_hi);
            }
        }
    }
    output = std::abs(u - 1.0) * std::hypot(y0 / (u + dr), y1 / u);
    return std::isfinite(output);
}

}  // namespace

bool fit_circle(const double* points, std::size_t count, CircleParameters& output) {
    Normalization norm;
    if (count < 3 || !normalize(points, count, norm)) return false;
    double xx = 0, xy = 0, yy = 0, xf = 0, yf = 0, ff = 0, xs = 0, ys = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double x = (points[2 * i] - norm.origin[0]) / norm.scale;
        const double y = (points[2 * i + 1] - norm.origin[1]) / norm.scale;
        const double f = x * x + y * y;
        xx += x * x;
        xy += x * y;
        yy += y * y;
        xf += x * f;
        yf += y * f;
        ff += f;
        xs += x;
        ys += y;
    }
    const double n = static_cast<double>(count);
    xx -= xs * xs / n;
    yy -= ys * ys / n;
    xy -= xs * ys / n;
    xf -= xs * ff / n;
    yf -= ys * ff / n;
    const double determinant = xx * yy - xy * xy;
    if (!(determinant > 128 * epsilon * (xx + yy) * (xx + yy))) return false;
    const double x = (yy * xf - xy * yf) / (2 * determinant);
    const double y = (xx * yf - xy * xf) / (2 * determinant);
    const double radius = std::sqrt((ff - 2 * (x * xs + y * ys)) / n + x * x + y * y);
    output = {{x * norm.scale + norm.origin[0], y * norm.scale + norm.origin[1]},
              radius * norm.scale};
    return std::isfinite(output.radius);
}

bool fit_ellipse(const double* points, std::size_t count, EllipseParameters& output) {
    Normalization norm;
    if (count < 5 || !normalize(points, count, norm)) return false;
    Matrix s1{}, s2{}, s3{};
    for (std::size_t i = 0; i < count; ++i) {
        const double x = (points[2 * i] - norm.origin[0]) / norm.scale;
        const double y = (points[2 * i + 1] - norm.origin[1]) / norm.scale;
        const Triple quadratic{x * x, x * y, y * y}, linear{x, y, 1};
        for (int r = 0; r < 3; ++r) {
            for (int c = r; c < 3; ++c) {
                s1[r][c] += quadratic[r] * quadratic[c];
                s3[r][c] += linear[r] * linear[c];
            }
            for (int c = 0; c < 3; ++c) {
                s2[r][c] += quadratic[r] * linear[c];
            }
        }
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < r; ++c) {
            s1[r][c] = s1[c][r];
            s3[r][c] = s3[c][r];
        }
    }
    Matrix inverse;
    if (!invert(s3, inverse)) return false;
    Matrix transform;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) transform[r][c] = -dot(inverse[r], s2[c]);
    }
    Matrix symmetric = s1;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            symmetric[r][c] += dot(s2[r], {transform[0][c], transform[1][c], transform[2][c]});
        }
    }
    Matrix reduced = symmetric;
    // Apply the inverse conic constraint matrix.
    for (int c = 0; c < 3; ++c) {
        std::swap(reduced[0][c], reduced[2][c]);
        reduced[0][c] *= 0.5;
        reduced[1][c] *= -1;
        reduced[2][c] *= 0.5;
    }
    Triple conic;
    bool solved = ellipse_eigenvector(reduced, conic);
    if (solved) {
        const double a0 = conic[0], b0 = 0.5 * conic[1], c0 = conic[2];
        if ((a0 - c0) * (a0 - c0) + 4.0 * b0 * b0 <= 1e-20) solved = false;
    }
    if (!solved && !ellipse_eigenvector_jacobi(symmetric, conic)) return false;
    const double a = conic[0], b = 0.5 * conic[1], c = conic[2];
    const double d = 0.5 * dot(transform[0], conic), f = 0.5 * dot(transform[1], conic);
    const double g = dot(transform[2], conic);
    const double denominator = b * b - a * c;
    if (!(denominator < 0.0)) return false;
    const double x = (c * d - b * f) / denominator, y = (a * f - b * d) / denominator;
    const double numerator = a * f * f + c * d * d + g * b * b - 2 * b * d * f - a * c * g;
    const double term = std::sqrt((a - c) * (a - c) + 4 * b * b);
    const double den_w = denominator * (term - (a + c));
    const double den_h = denominator * (-term - (a + c));
    if (den_w == 0.0 || den_h == 0.0) return false;
    const double radicand_w = 2 * numerator / den_w;
    const double radicand_h = 2 * numerator / den_h;
    if (!(radicand_w > 0.0 && radicand_h > 0.0)) return false;
    double width = std::sqrt(radicand_w);
    double height = std::sqrt(radicand_h);
    // Use continuous atan2 so exact a == c ties avoid division by zero and 90-degree flips.
    double theta = 0.5 * std::atan2(-2 * b, c - a);
    if (width < height) {
        std::swap(width, height);
        theta += pi / 2;
    }
    theta = std::fmod(theta, pi);
    if (theta < 0) theta += pi;
    if (theta == 0.0) theta = 0.0;
    output = {{x * norm.scale + norm.origin[0], y * norm.scale + norm.origin[1]},
              {width * norm.scale, height * norm.scale}, theta};
    return std::isfinite(width) && std::isfinite(height) && std::isfinite(theta)
        && std::isfinite(x) && std::isfinite(y);
}

void circle_residuals(const double* points, std::size_t count, CircleParameters model,
                      double* output) {
    for (std::size_t i = 0; i < count; ++i) {
        const double x = points[2 * i] - model.center[0], y = points[2 * i + 1] - model.center[1];
        output[i] = model.radius - std::sqrt(x * x + y * y);
    }
}

bool ellipse_residuals(const double* points, std::size_t count, EllipseParameters model,
                       double* output) {
    if (!std::isfinite(model.center[0]) || !std::isfinite(model.center[1])
        || !std::isfinite(model.axis_lengths[0]) || !std::isfinite(model.axis_lengths[1])
        || !std::isfinite(model.theta)) {
        return false;
    }
    const double cos_t = std::cos(model.theta);
    const double sin_t = std::sin(model.theta);
    const double abs_a = std::abs(model.axis_lengths[0]);
    const double abs_b = std::abs(model.axis_lengths[1]);
    std::atomic<bool> ok{true};
    detail::partition(count, detail::active_workers(count * 32),
        [&](std::size_t begin, std::size_t end, std::size_t) {
            for (std::size_t i = begin; i < end; ++i) {
                if (!ok.load(std::memory_order_relaxed)) return;
                if (!ellipse_distance_eberly(points[2 * i], points[2 * i + 1],
                                             model.center[0], model.center[1],
                                             cos_t, sin_t, abs_a, abs_b, output[i])) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        });
    return ok.load(std::memory_order_relaxed);
}

void predict_circle(const double* cosine, const double* sine, std::size_t count,
                    CircleParameters model, double* output) {
    for (std::size_t i = 0; i < count; ++i) {
        output[2 * i] = model.center[0] + model.radius * cosine[i];
        output[2 * i + 1] = model.center[1] + model.radius * sine[i];
    }
}

void predict_ellipse(const double* cosine, const double* sine, std::size_t count,
                     EllipseParameters model, double* output) {
    const auto e = coefficients(model);
    for (std::size_t i = 0; i < count; ++i) {
        output[2 * i] = model.center[0] + e.a_cos * cosine[i] - e.b_sin * sine[i];
        output[2 * i + 1] = model.center[1] + e.a_sin * cosine[i] + e.b_cos * sine[i];
    }
}

double ransac_trial_limit(std::size_t inliers, std::size_t samples, std::size_t minimum,
                          double probability) {
    if (probability == 0) return 0;
    if (!inliers) return std::numeric_limits<double>::infinity();
    const double fraction = static_cast<double>(inliers) / static_cast<double>(samples);
    const auto numerator = std::clamp(1 - probability, epsilon, 1 - epsilon);
    const auto denominator = std::clamp(1 - std::pow(fraction, static_cast<double>(minimum)),
                                        epsilon, 1 - epsilon);
    return std::ceil(std::log(numerator) / std::log(denominator));
}

namespace detail {

bool ransac_finite_score(const double* raw, std::size_t size, double threshold,
                         double* residual, bool* inliers, std::size_t& count) {
    count = 0;
    for (std::size_t i = 0; i < size; ++i) {
        const double magnitude = std::abs(raw[i]);
        if (!std::isfinite(magnitude)) return false;
        residual[i] = magnitude;
        const bool inside = magnitude < threshold;
        inliers[i] = inside;
        count += inside;
    }
    return true;
}

}  // namespace detail

}  // namespace slimcv
