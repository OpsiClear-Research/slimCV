"""Verify Lie group small-angle branch safety/bounds and BA Levenberg-Marquardt damping monotonicity."""

import math

import z3

if __package__:
    from .binary64 import matches, run_binary64
    from .c_checks import valid_lie_small_la_checks
    from .llvm_ir import IRError, ROOT, run_cli
else:
    from binary64 import matches, run_binary64
    from c_checks import valid_lie_small_la_checks
    from llvm_ir import IRError, ROOT, run_cli


def _lie_harness() -> str:
    source = (ROOT / "src" / "lie.cpp").read_text(encoding="utf-8")
    start = "// FORMAL_PIN_START:LIE_SMALL_ANGLE"
    end = "// FORMAL_PIN_END:LIE_SMALL_ANGLE"
    if source.count(start) != 1 or source.count(end) != 1:
        raise IRError("missing or ambiguous LIE_SMALL_ANGLE markers in src/lie.cpp")
    i = source.index(start)
    j = source.index(end, i + len(start))
    helpers = source[source.index("namespace slimcv::lie {") : i]
    pin_src = source[i : j + len(end)]
    required_fragments = (
        "if (theta < 1e-4)",
        "1.0 - theta2 / 6.0 + theta4 / 120.0",
        "0.5 - theta2 / 24.0 + theta4 / 720.0",
        "1.0 / 6.0 - theta2 / 120.0 + theta4 / 5040.0",
        "1.0 / 12.0 + theta2 / 720.0 + (theta2 * theta2) / 30240.0",
    )
    for frag in required_fragments:
        if frag not in pin_src:
            raise IRError(f"expected fragment {frag!r} in LIE_SMALL_ANGLE pin")

    exp = pin_src[:pin_src.index("void so3_exp(std::span")]
    mutant = exp.replace("if (theta < 1e-4)", "if (false)", 1)
    if mutant == exp:
        raise IRError("failed to construct missing_small_angle_guard mutant")

    return f"""
#include <algorithm>
#include <cmath>
#include <span>

{helpers}
{pin_src}
namespace mutant {{
{mutant}
}}
}}  // namespace slimcv::lie
"""


def verify(checks):
    """Check real Taylor and damping bounds and concrete binary64 SO(3) samples."""
    driver = """
    using namespace slimcv::lie;
    const double zero[3]{};
    double bad[9]{};
    mutant::so3_exp(zero, bad);
    emit(bad[0] + bad[4] + bad[8]);
    for (double t : {0.0, 1e-8, std::nextafter(1e-4, 0.0), 1e-4}) {
        const double w[3]{0, 0, t};
        double R[9]{}, J[9]{}, inv[9]{};
        so3_exp(w, R);
        so3_left_jacobian(w, J);
        so3_left_jacobian_inv(w, inv);
        emit(R[0] + R[4] + R[8]);
        emit(R[3]);
        emit(J[0]);
        emit(J[3]);
        emit(inv[0]);
    }
    """
    angles = (0.0, 1e-8, math.nextafter(1e-4, 0.0), 1e-4)
    values = run_binary64(_lie_harness(), driver, count=1 + 5 * len(angles))
    expected = []
    for i, t in enumerate(angles):
        trace, sine, j00, j10, inv00 = values[1 + 5 * i : 6 + 5 * i]
        # Closed forms for a rotation around z. The half-angle expression
        # avoids cancellation in the reference for (1 - cos(t)) / t.
        expected.extend((
            matches(trace, 1 + 2 * math.cos(t), 1e-15),
            matches(sine, math.sin(t), 1e-15),
            matches(j00, math.sin(t) / t if t else 1, 1e-15),
            matches(j10, 2 * math.sin(t / 2)**2 / t if t else 0, 2e-12 if t >= 1e-4 else 1e-15),
            matches(inv00, (t / 2) / math.tan(t / 2) if t else 1, 1e-15),
        ))
    checks.check(
        "lie.binary64.small_angle_samples",
        z3.Not(z3.And(*expected)),
        detail="concrete binary64: z-axis exp and Jacobians at 0, 1e-8, predecessor of 1e-4 and 1e-4; "
               "absolute tolerance 1e-15 except J10 at 1e-4 (2e-12)",
    )

    theta = z3.Real("theta")
    theta2 = theta * theta
    theta4 = theta2 * theta2
    eps_small = z3.Q(1, 10**8)     # 1e-8 threshold
    eps_cpp = z3.Q(1, 10**4)       # 1e-4 threshold in src/lie.cpp

    # 1. Denominator and polynomial bounds; not a proof of the libm switch.
    a4 = z3.RealVal(1) - theta2 / 6 + theta4 / 120
    b4 = z3.Q(1, 2) - theta2 / 24 + theta4 / 720
    c2_4 = z3.Q(1, 6) - theta2 / 120 + theta4 / 5040
    # At |theta| >= 1e-8, Rodrigues denominators theta, theta^2, theta^3 are strictly positive.
    # For theta in [1e-8, 3], bound the polynomial lower estimate for sin(theta/2).
    half_t = theta / 2
    sin_half_lb = half_t - (half_t * half_t * half_t) / 6
    # Compare the fourth-order terms with second-order and limiting values.
    a2 = z3.RealVal(1) - theta2 / 6
    b2 = z3.Q(1, 2) - theta2 / 24
    c2_2 = z3.Q(1, 6) - theta2 / 120
    tol = z3.Q(1, 10**15)

    abs_theta = z3.If(theta >= 0, theta, -theta)
    rodrigues_ok = z3.Implies(
        theta >= eps_small,
        z3.And(theta > 0, theta2 > 0, theta2 * theta > 0),
    )
    inv_jac_denom_ok = z3.Implies(
        z3.And(theta >= eps_small, theta <= 3),
        2 * theta * sin_half_lb > 0,
    )
    continuity_ok = z3.Implies(
        abs_theta <= eps_small,
        z3.And(
            a4 - a2 >= 0, a4 - a2 < tol,
            b4 - b2 >= 0, b4 - b2 < tol,
            c2_4 - c2_2 >= 0, c2_4 - c2_2 < tol,
            z3.RealVal(1) - a4 >= 0, z3.RealVal(1) - a4 < tol,
            z3.Q(1, 2) - b4 >= 0, z3.Q(1, 2) - b4 < tol,
            z3.Q(1, 6) - c2_4 >= 0, z3.Q(1, 6) - c2_4 < tol,
        ),
    )
    checks.check(
        "lie.small_angle_branch_no_div_zero",
        z3.Not(z3.And(rodrigues_ok, inv_jac_denom_ok, continuity_ok)),
        detail="real-model: positive Rodrigues denominators for theta >= 1e-8, inverse-Jacobian lower bound "
               "through 3, Taylor differences below 1e-15 for |theta| <= 1e-8",
    )

    # 2. Taylor coefficient positivity & tight bounds around |theta| < 1e-8 (and C++ |theta| < 1e-4).
    d2 = z3.Q(1, 12) - theta2 / 720
    d4_inv = z3.Q(1, 12) + theta2 / 720 + theta4 / 30240
    eps_sq = eps_small * eps_small
    bounds_1e8 = z3.Implies(
        abs_theta < eps_small,
        z3.And(
            a2 > z3.RealVal(1) - eps_sq / 6, a2 <= 1, a2 > 0,
            b2 > z3.Q(1, 2) - eps_sq / 24, b2 <= z3.Q(1, 2), b2 > 0,
            c2_2 > z3.Q(1, 6) - eps_sq / 120, c2_2 <= z3.Q(1, 6), c2_2 > 0,
            d2 > z3.Q(1, 12) - eps_sq / 720, d2 <= z3.Q(1, 12), d2 > 0,
        ),
    )
    bounds_1e4 = z3.Implies(
        abs_theta < eps_cpp,
        z3.And(
            a4 > 0, a4 <= 1,
            b4 > 0, b4 <= z3.Q(1, 2),
            c2_4 > 0, c2_4 <= z3.Q(1, 6),
            d4_inv >= z3.Q(1, 12), d4_inv < z3.Q(1, 12) + z3.Q(1, 10**9),
        ),
    )
    checks.check(
        "lie.taylor_coeff_positive_and_bounded",
        z3.Not(z3.And(bounds_1e8, bounds_1e4)),
        detail="real-model: second-order polynomial bounds for |theta| < 1e-8 and positive bounded "
               "fourth-order series for |theta| < 1e-4",
    )

    # 3. Bundle-adjustment Levenberg-Marquardt damping monotonicity (JtJ + lambda * I).
    j00, j01, j10, j11, v0, v1, lam1, lam2 = z3.Reals("j00 j01 j10 j11 v0 v1 lam1 lam2")
    h00 = j00 * j00 + j10 * j10
    h01 = j00 * j01 + j10 * j11
    h11 = j01 * j01 + j11 * j11
    # Quadratic forms v^T (J^T J + lam * I) v = ||J v||^2 + lam * ||v||^2
    jv0 = j00 * v0 + j01 * v1
    jv1 = j10 * v0 + j11 * v1
    v_norm_sq = v0 * v0 + v1 * v1
    quad1 = jv0 * jv0 + jv1 * jv1 + lam1 * v_norm_sq
    quad2 = jv0 * jv0 + jv1 * jv1 + lam2 * v_norm_sq

    a00_1, a11_1 = h00 + lam1, h11 + lam1
    a00_2, a11_2 = h00 + lam2, h11 + lam2
    det1 = a00_1 * a11_1 - h01 * h01
    det2 = a00_2 * a11_2 - h01 * h01
    abs_h01 = z3.If(h01 >= 0, h01, -h01)
    margin1_0 = a00_1 - abs_h01
    margin2_0 = a00_2 - abs_h01

    lm_pre = z3.And(0 < lam1, lam1 < lam2, z3.Or(v0 != 0, v1 != 0))
    lm_props = z3.And(
        h00 >= 0, h11 >= 0,
        a00_1 >= lam1, a11_1 >= lam1,
        a00_2 > a00_1, a11_2 > a11_1,
        quad1 > 0, quad2 > quad1,
        det1 >= lam1 * lam1, det2 > det1,
        margin2_0 > margin1_0,
        z3.Implies(z3.And(lam1 > abs_h01 - h00, lam1 > abs_h01 - h11),
                   z3.And(a00_1 - abs_h01 > 0, a11_1 - abs_h01 > 0)),
    )
    checks.check(
        "ba.lm_damping_monotonicity",
        z3.And(lm_pre, z3.Not(lm_props)),
        detail="real-model: 2x2 JtJ + lambda * I positive-definite; determinant, quadratic form and "
               "diagonal-dominance margin increase with lambda > 0",
    )

    # 4. Negative control: dropping small-angle guard sends theta == 0 to Rodrigues division by 0.
    checks.check(
        "lie.mutant.missing_small_angle_guard",
        z3.And(matches(values[1], 3), z3.fpIsNaN(values[0])),
        negative=True,
        detail="concrete binary64: theta=0, expect trace(exp)=3 vs NaN without the small-angle guard",
    )


def main(argv=None):
    return run_cli("verify_lie_small_la", verify, validator=valid_lie_small_la_checks, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
