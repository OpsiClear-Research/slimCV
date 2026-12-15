"""Verify MOT Kalman innovation covariance symmetry, Joseph PSD preservation, and Cholesky Mahalanobis bounds."""

import re

import z3

if __package__:
    from .binary64 import matches, run_binary64
    from .cycle6_checks import valid_mot_kalman_checks
    from .llvm_ir import IRError, ROOT, run_cli
else:
    from binary64 import matches, run_binary64
    from cycle6_checks import valid_mot_kalman_checks
    from llvm_ir import IRError, ROOT, run_cli


def _mot_harness() -> str:
    source = (ROOT / "src" / "tracking_mot.cpp").read_text(encoding="utf-8")
    start = "// FORMAL_PIN_START:MOT_KALMAN_PSD"
    end = "// FORMAL_PIN_END:MOT_KALMAN_PSD"
    if source.count(start) != 1 or source.count(end) != 1:
        raise IRError("missing or ambiguous MOT_KALMAN_PSD markers in src/tracking_mot.cpp")
    i = source.index(start)
    j = source.index(end, i + len(start))
    pin_src = source[i : j + len(end)]
    k = source.index("constexpr double kStdPos = ")
    std_pos = source[k : source.index(";", k) + 1]
    required_fragments = (
        "const double h = std::max(x[3], 1e-3);",
        "const double r_diag[4] = {sr * sr, sr * sr, 1e-2, sr * sr};",
        "S[i][j] = 0.5 * (P[static_cast<std::size_t>(i) * 8 + static_cast<std::size_t>(j)] +",
        "if (!(sum > 1e-18))",
        "L[i][j] = std::sqrt(sum);",
        "d2 += u[i] * u[i];",
    )
    for frag in required_fragments:
        if frag not in pin_src:
            raise IRError(f"expected fragment {frag!r} in MOT_KALMAN_PSD pin")

    # Mutant drops the positive Cholesky pivot guard `if (!(sum > 1e-18))`, risking sqrt(<0) / div-by-zero.
    mutant_pin = re.sub(
        r"if\s*\(!\(sum\s*>\s*1e-18\)\)\s*\{\s*return\s+std::numeric_limits<double>::infinity\(\);\s*\}",
        "// mutant: missing Cholesky pivot guard",
        pin_src,
        count=1,
        flags=re.S,
    )
    if mutant_pin == pin_src:
        raise IRError("failed to construct missing_cholesky_pivot_guard mutant")
    method = "MultiObjectTracker::Track::mahalanobis_sq"
    return f"""
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

{std_pos}

struct KfStub {{
    double x_buf[8]{{}};
    double P_buf[64]{{}};
    const double* x() const noexcept {{ return x_buf; }}
    const double* P() const noexcept {{ return P_buf; }}
}};

struct TrackHarness {{
    KfStub kf;
    double mahalanobis_sq_impl(const double z[4]) const noexcept;
    double mahalanobis_sq_mut(const double z[4]) const noexcept;
}};

{pin_src.replace(method, "TrackHarness::mahalanobis_sq_impl")}
{mutant_pin.replace(method, "TrackHarness::mahalanobis_sq_mut")}
"""


def verify(checks):
    """Check real covariance identities and concrete binary64 Mahalanobis samples."""
    driver = """
    TrackHarness tr;
    const double z[4]{5e-5, 0, 0, 0};
    emit(tr.mahalanobis_sq_impl(z));
    tr.kf.P_buf[0] = -2.5e-9 + 5e-19;
    emit(tr.mahalanobis_sq_impl(z));
    tr.kf.x_buf[3] = 2;
    tr.kf.P_buf[0] = -1;
    emit(tr.mahalanobis_sq_impl(z));
    emit(tr.mahalanobis_sq_mut(z));
    tr.kf.x_buf[3] = 20;
    tr.kf.P_buf[0] = 3; tr.kf.P_buf[1] = 3;
    tr.kf.P_buf[8] = 1; tr.kf.P_buf[9] = 4;
    const double observation[4]{2, 5, 0.1, 23};
    emit(tr.mahalanobis_sq_impl(observation));
    emit(tr.mahalanobis_sq_impl(tr.kf.x_buf));
    """
    floor, tiny, rejected, mutant, distance, zero = run_binary64(_mot_harness(), driver, count=6)
    infinity = z3.fpPlusInfinity(z3.Float64())
    # Symmetrization gives S[:2,:2] = [[4,2],[2,5]]. The residual is
    # L * (1,2,1,3), so the reference squared distance is 15.
    checks.check(
        "mot_kalman.binary64.mahalanobis_samples",
        z3.Not(z3.And(
            matches(floor, 1, 1e-15), tiny == infinity, rejected == infinity,
            matches(distance, 15), matches(zero, 0),
        )),
        detail="concrete binary64: height floor, sub-threshold and negative pivots (+inf), "
               "asymmetric covariance (d2=15) and zero residual",
    )

    # 1. Symmetrized innovation covariance S = 0.5*(P + P^T) + diag(r) is symmetric,
    #    preserves quadratic form u^T S u = u^T P u + sum_i r_i u_i^2, and is strictly PD
    #    whenever P is PSD and r_i > 0.
    p00, p01, p10, p11 = z3.Reals("p00 p01 p10 p11")
    u0, u1 = z3.Reals("u0 u1")
    x3 = z3.Real("x3")
    h = z3.If(x3 >= z3.Q(1, 1000), x3, z3.Q(1, 1000))
    sr = z3.Q(1, 20) * h
    r0 = sr * sr
    r1 = z3.Q(1, 100)

    s00 = p00 + r0
    s01 = z3.Q(1, 2) * (p01 + p10)
    s10 = z3.Q(1, 2) * (p10 + p01)
    s11 = p11 + r1

    quad_p = u0 * (p00 * u0 + p01 * u1) + u1 * (p10 * u0 + p11 * u1)
    quad_s = u0 * (s00 * u0 + s01 * u1) + u1 * (s10 * u0 + s11 * u1)
    expected_quad_s = quad_p + r0 * u0 * u0 + r1 * u1 * u1

    p_psd = quad_p >= 0
    nonzero_u = z3.Or(u0 != 0, u1 != 0)
    symm_violation = z3.Or(
        s01 != s10,
        quad_s != expected_quad_s,
        r0 <= 0,
        r1 <= 0,
        z3.And(p_psd, nonzero_u, quad_s <= 0),
    )
    checks.check(
        "mot_kalman.symmetrized_innovation_cov",
        symm_violation,
        detail="real-model: 2x2 symmetrized innovation covariance preserves the noise-adjusted "
               "quadratic form and is strictly PD for PSD P",
    )

    # 2. Predict P_pred = F P F^T + Q and Joseph update P_upd = (I - KH) P (I - KH)^T + K R K^T
    #    preserve symmetry and PSD (2x2 symbolic model over arbitrary P, A = I - KH, K, diag Q, diag R).
    #    Step A: algebraic congruence identity u^T (A P A^T) u == (A^T u)^T P (A^T u) and symmetry when P is symmetric.
    #    Step B: for any PSD P (w^T P w >= 0) and R >= 0, Q >= 0, u^T P_upd u >= 0.
    a00, a01, a10, a11 = z3.Reals("a00 a01 a10 a11")
    k00, k01, k10, k11 = z3.Reals("k00 k01 k10 k11")
    q0, q1 = z3.Reals("q0 q1")
    # Symmetric P (p10 == p01)
    AP00 = a00 * p00 + a01 * p01
    AP01 = a00 * p01 + a01 * p11
    AP10 = a10 * p00 + a11 * p01
    AP11 = a10 * p01 + a11 * p11
    APA00 = AP00 * a00 + AP01 * a01
    APA01 = AP00 * a10 + AP01 * a11
    APA10 = AP10 * a00 + AP11 * a01
    APA11 = AP10 * a10 + AP11 * a11
    # K R K^T + Q (Q diagonal >= 0)
    KRK00 = k00 * r0 * k00 + k01 * r1 * k01 + q0
    KRK01 = k00 * r0 * k10 + k01 * r1 * k11
    KRK10 = k10 * r0 * k00 + k11 * r1 * k01
    KRK11 = k10 * r0 * k10 + k11 * r1 * k11 + q1

    Pu00 = APA00 + KRK00
    Pu01 = APA01 + KRK01
    Pu10 = APA10 + KRK10
    Pu11 = APA11 + KRK11
    quad_pu = u0 * (Pu00 * u0 + Pu01 * u1) + u1 * (Pu10 * u0 + Pu11 * u1)

    w0 = a00 * u0 + a10 * u1
    w1 = a01 * u0 + a11 * u1
    quad_w_p = w0 * (p00 * w0 + p01 * w1) + w1 * (p01 * w0 + p11 * w1)
    y0 = k00 * u0 + k10 * u1
    y1 = k01 * u0 + k11 * u1
    quad_y_r = r0 * y0 * y0 + r1 * y1 * y1
    quad_q = q0 * u0 * u0 + q1 * u1 * u1

    checks.check(
        "mot_kalman.joseph_update_preserves_psd",
        z3.And(
            q0 >= 0,
            q1 >= 0,
            quad_w_p >= 0,
            z3.Or(
                Pu01 != Pu10,
                quad_pu != quad_w_p + quad_y_r + quad_q,
                quad_pu < 0,
            ),
        ),
        detail="real-model: 2x2 Joseph update (I-KH)P(I-KH)^T + KRK^T and FPF^T + Q remain symmetric and PSD",
    )

    # 3. 4x4 Cholesky guard `sum > 1e-18` ensures strictly positive pivots L[i][i] > 0
    #    (preventing sqrt of negative or division by zero) and d2 = sum_i u_i^2 >= 0.
    sums = z3.Reals("sum0 sum1 sum2 sum3")
    ls = z3.Reals("L00 L11 L22 L33")
    us = z3.Reals("u_0 u_1 u_2 u_3")
    eps_chol = z3.Q(1, 10**18)
    chol_pre = z3.And(*[s > eps_chol for s in sums], *[l * l == s for l, s in zip(ls, sums)], *[l >= 0 for l in ls])
    d2 = sum(u * u for u in us)
    checks.check(
        "mot_kalman.cholesky_pivot_and_maha_nonneg",
        z3.And(
            chol_pre,
            z3.Or(*[l <= 0 for l in ls], d2 < 0),
        ),
        detail="real-model: pivots above 1e-18 have positive principal roots and Mahalanobis sum of squares >= 0",
    )

    # 4. Negative control: dropping `if (!(sum > 1e-18))` allows non-positive pivot sum <= 0
    #    under an indefinite/corrupted covariance matrix P (causing NaN sqrt or div-by-zero).
    checks.check(
        "mot_kalman.mutant.missing_cholesky_pivot_guard",
        z3.And(rejected == infinity, z3.fpIsNaN(mutant)),
        negative=True,
        detail="concrete binary64: x[3]=2 and P00=-1, expect +inf vs NaN without the negative-pivot guard",
    )


def main(argv=None):
    return run_cli("verify_mot_kalman", verify, validator=valid_mot_kalman_checks, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
