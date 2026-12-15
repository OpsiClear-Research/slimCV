"""Verify Eikonal Godunov upwind quadratic update, discriminant >= 0, and 1D fallback."""

import math
import re

import z3

if __package__:
    from .binary64 import matches, run_binary64
    from .c_checks import valid_eikonal_checks
    from .llvm_ir import IRError, ROOT, run_cli
else:
    from binary64 import matches, run_binary64
    from c_checks import valid_eikonal_checks
    from llvm_ir import IRError, ROOT, run_cli


def _slice_eikonal_pin() -> str:
    source = (ROOT / "src" / "eikonal.cpp").read_text(encoding="utf-8")
    start = "// FORMAL_PIN_START:EIKONAL_QUAD"
    end = "// FORMAL_PIN_END:EIKONAL_QUAD"
    if source.count(start) != 1 or source.count(end) != 1:
        raise IRError("missing or ambiguous EIKONAL_QUAD markers in src/eikonal.cpp")
    i = source.index(start)
    j = source.index(end, i + len(start))
    return source[i : j + len(end)]


def _eikonal_harness(pin_src: str) -> str:
    if "if (T <= t[k])" not in pin_src or "if (T1 <= t1)" not in pin_src:
        raise IRError("expected upwind 1D fallback guards in EIKONAL_QUAD pin")
    if "std::max(disc, 0.0)" not in pin_src:
        raise IRError("expected std::max(disc, 0.0) clamp in EIKONAL_QUAD pin")
    # Build missing_1d_fallback mutant by dropping the 1D fallback guard in 2D Godunov solver.
    mutant_2d = re.sub(
        r"if\s*\(T1\s*<=\s*t1\)\s*\{\s*return\s+T1;\s*\}",
        "// mutant: missing 1D fallback",
        pin_src,
        count=1,
    )
    if mutant_2d == pin_src:
        raise IRError("failed to construct missing_1d_fallback mutant")
    return f"""
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

constexpr double kInf = std::numeric_limits<double>::infinity();

{pin_src}

namespace mutant {{
{mutant_2d}
}}
"""


def verify(checks):
    """Check real Godunov identities and concrete binary64 updates of the compiled pin."""
    driver = """
    emit(solve_godunov_2d_vals(0, 4, 1, 1, 1));
    emit(mutant::solve_godunov_2d_vals(0, 4, 1, 1, 1));
    emit(solve_godunov_2d_vals(0, 1, 1, 1, 1));
    emit(solve_godunov_2d_vals(kInf, 0.5, 7, 4, 2));
    emit(solve_godunov_2d_vals(0, 0, 1, 1, 1));
    emit(solve_godunov_2d_vals(0.5, 0, 7, 1, 1));
    double t[] = {0.5, 0}, w[] = {7, 1};
    emit(solve_godunov_small(t, w, 2, 1));
    double t3[] = {0.5, 0, 0.25}, w3[] = {3, 1, 1};
    emit(solve_godunov_small(t3, w3, 3, 1));
    """
    fallback, mutant, equal, single, tied, two, small, three = run_binary64(
        _eikonal_harness(_slice_eikonal_pin()), driver, count=8
    )
    # At T = 3/4 the weighted squared differences sum to 1 in each of
    # the last three cases, independently of the quadratic formula.
    checks.check(
        "eikonal.binary64.boundary_updates",
        z3.Not(z3.And(
            matches(fallback, 1), matches(equal, 1), matches(single, 0.75),
            matches(tied, math.sqrt(0.5)), matches(two, 0.75),
            matches(small, 0.75), matches(three, 0.75),
        )),
        detail="concrete binary64: 1D fallback, equality, missing/tied neighbors, unsorted weighted 2D and 3D updates",
    )

    t0, t1, w0, w1, inv_f2, s0 = z3.Reals("t0 t1 w0 w1 inv_f2 s0")
    d = t1 - t0
    T1 = t0 + s0
    A2 = w0 + w1
    B2 = w1 * d
    disc2 = A2 * inv_f2 - w0 * w1 * d * d
    disc2_small = A2 * inv_f2 - (A2 * (w1 * d * d) - B2 * B2)

    base_2d = z3.And(w0 > 0, w1 > 0, inv_f2 > 0, t0 <= t1, s0 > 0, w0 * s0 * s0 == inv_f2)

    # 1. Whenever 2D quadratic branch is taken (T1 > t1), discriminant > 0.
    checks.check(
        "eikonal.discriminant_2d_nonneg",
        z3.And(base_2d, T1 > t1, disc2 <= 0),
        detail="real-model: 2D Godunov discriminant > 0 when t1 < 1D candidate T1",
    )

    # 2. Upwind monotonicity and exact Godunov PDE solution in both 1D and 2D branches.
    u2 = z3.Real("u2")
    T2 = t0 + (B2 + u2) / A2
    monotone_2d = z3.And(
        T2 >= t0,
        T2 >= t1,
        w0 * (T2 - t0) * (T2 - t0) + w1 * (T2 - t1) * (T2 - t1) == inv_f2,
    )
    monotone_1d = z3.And(T1 > t0, T1 <= t1, w0 * (T1 - t0) * (T1 - t0) == inv_f2)
    checks.check(
        "eikonal.upwind_monotonicity_2d",
        z3.And(
            base_2d,
            u2 >= 0,
            z3.If(T1 <= t1, z3.Not(monotone_1d), z3.And(u2 * u2 == disc2, z3.Not(monotone_2d))),
        ),
        detail="real-model: upwind monotonicity T_new >= max_{active}(T_nbr) and exact Eikonal residual",
    )

    # 3. General inductive step for solve_godunov_small (arbitrary k active axes):
    #    Given active state (A_prev, B_prev, sum_wd2_prev) with u_prev >= 0,
    #    disc_prev = A_prev * inv_f2 - (A_prev * sum_wd2_prev - B_prev^2) >= 0,
    #    A_prev * d_k >= B_prev (sorted t_k >= t_j for j < k), and loop condition T_prev > t_0 + d_k:
    #    the next quadratic step has disc_next > 0 and T_next > t_0 + d_k.
    A_prev, B_prev, sum_wd2_prev, u_prev, wk, dk, u_next = z3.Reals(
        "A_prev B_prev sum_wd2_prev u_prev wk dk u_next"
    )
    disc_prev = A_prev * inv_f2 - (A_prev * sum_wd2_prev - B_prev * B_prev)
    A_next = A_prev + wk
    B_next = B_prev + wk * dk
    sum_wd2_next = sum_wd2_prev + wk * dk * dk
    disc_next = A_next * inv_f2 - (A_next * sum_wd2_next - B_next * B_next)
    ind_hyp = z3.And(
        A_prev > 0,
        wk > 0,
        inv_f2 > 0,
        dk >= 0,
        A_prev * dk >= B_prev,
        B_prev >= 0,
        sum_wd2_prev >= 0,
        u_prev >= 0,
        u_prev * u_prev == disc_prev,
        B_prev + u_prev > A_prev * dk,  # T_prev > t_k
    )
    checks.check(
        "eikonal.nd_step_discriminant_and_upwind",
        z3.And(
            ind_hyp,
            z3.Or(
                disc_next <= 0,
                z3.And(
                    u_next >= 0,
                    u_next * u_next == disc_next,
                    B_next + u_next <= A_next * dk,  # T_next <= t_k violates upwind
                ),
            ),
        ),
        detail="real-model: ND inductive step preserves disc > 0 and T_next > max_{active}(t_j)",
    )

    # 4. Equivalence of solve_godunov_2d_vals and solve_godunov_small(n=2).
    checks.check(
        "eikonal.godunov_2d_equiv_small",
        z3.And(w0 > 0, w1 > 0, inv_f2 > 0, t0 <= t1, disc2 != disc2_small),
        detail="real-model: 2D and small(n=2) discriminants are algebraically equal",
    )

    # The two observed results must realize the same real counterexample.
    u_mut = z3.Real("u_mut")
    disc_mut_clamped = z3.If(disc2 > 0, disc2, z3.RealVal(0))
    T_mut = t0 + (B2 + u_mut) / A2
    checks.check(
        "eikonal.mutant.missing_1d_fallback",
        z3.And(
            base_2d, t0 == 0, t1 == 4, w0 == 1, w1 == 1, inv_f2 == 1,
            T1 <= t1, u_mut >= 0, u_mut * u_mut == disc_mut_clamped,
            T_mut != T1,
            z3.fpIsNormal(fallback), z3.fpToReal(fallback) == T1,
            z3.fpIsNormal(mutant), z3.fpToReal(mutant) == T_mut,
        ),
        negative=True,
        detail="concrete binary64: unit weights and speed, missing 1D fallback vs real-model T1=1",
        witness=lambda m: (
            f"t0={m.eval(t0, True)}, t1={m.eval(t1, True)}, "
            f"disc2={m.eval(disc2, True)}, T_mut={m.eval(T_mut, True)}"
        ),
    )


def main(argv=None):
    return run_cli("verify_eikonal_quad", verify, validator=valid_eikonal_checks, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
