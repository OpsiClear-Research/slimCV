"""Bounded binary64 refinements of the compiled expansion and orientation helpers.

Clang's separate, non-fast operations are lifted with round-to-nearest/even
and gradual underflow. Real arithmetic is used only for exact comparisons of
*represented* values, never to implement a floating-point operation. The
finite grids and the symbolic absorption interval below are not a proof over
all doubles; neither orient2d's adaptive expansion nor its extreme-coordinate
accumulator is lifted here. Native tests exercise those public-call paths.
"""

from itertools import product
import struct
import sys

import z3

if __package__:
    from .cycle5_checks import valid_exact_pred_checks
    from .llvm_ir import Function, ROOT, bv, compile_ir, fp, run_cli
else:
    from cycle5_checks import valid_exact_pred_checks
    from llvm_ir import Function, ROOT, bv, compile_ir, fp, run_cli


def _compile_predicates():
    # Include the translation unit, including its real constants and helpers.
    # Scalar return projections keep reference/pointer ABIs out of the lifted
    # register-only IR. The negative control calls the real ordered helper
    # with its magnitude precondition deliberately violated.
    source = (ROOT / "src" / "spatial_geometry.cpp").as_posix()
    wrappers = []
    for name in ("two_sum", "two_diff", "fast_two_sum"):
        for part in ("hi", "lo"):
            wrappers.append(f'''
extern "C" double {name}_{part}(double a, double b) noexcept {{
    double hi, lo;
    {name}(a, b, hi, lo);
    return {part};
}}
''')
    for ty, field in (("double", "det"), ("bool", "accepted")):
        wrappers.append(f'''
extern "C" {ty} orient2d_{field}(double ax, double ay, double bx, double by,
                                 double cx, double cy) noexcept {{
    const double a[2]{{ax, ay}}, b[2]{{bx, by}}, c[2]{{cx, cy}};
    return orient2d_filter(a, b, c).{field};
}}
''')
    return compile_ir(f'''
#pragma clang fp contract(off)
#include "{source}"
namespace slimcv::spatial {{
{"".join(wrappers)}
}}
''')


def _word(value):
    return bv(struct.unpack(">Q", struct.pack(">d", value))[0], 64)


def _finite(result):
    value = fp(result.bits)
    return z3.And(result.defined, z3.Not(z3.fpIsInf(value)), z3.Not(z3.fpIsNaN(value)))


def _eft(ir, name, a, b):
    return (Function(ir, name + "_hi").run(a, b), Function(ir, name + "_lo").run(a, b))


def _on_grid(violation, variables, rows):
    # Lift once, then instantiate the same SSA expressions on each row. This
    # avoids a nonlinear mixed FP/Real search and keeps the domain exhaustive.
    return z3.Or(*(z3.substitute(violation, *zip(variables, row)) for row in rows))


def _check_eft(checks, ir, name):
    a, b = z3.BitVecs("a b", 64)
    hi, lo = _eft(ir, name, a, b)
    subtract = name == "two_diff"
    op = z3.fpSub if subtract else z3.fpAdd
    rounded = op(z3.RNE(), fp(a), fp(b))
    exact_a, exact_b = z3.fpToReal(fp(a)), z3.fpToReal(fp(b))
    exact = exact_a - exact_b if subtract else exact_a + exact_b
    wrong = z3.Or(z3.Not(_finite(hi)), z3.Not(_finite(lo)),
                  hi.bits != z3.fpToIEEEBV(rounded),
                  z3.fpToReal(fp(hi.bits)) + z3.fpToReal(fp(lo.bits)) != exact)

    # Both signs and operand orders. Sums/differences stay finite even at
    # the extremes; include subnormals, ties on either side of a binade,
    # exact cancellation, and pairs with widely separated exponents.
    magnitudes = (2.0**-1074, 2.0**-1022, 2.0**-53, 1.0, 1.0 + 2.0**-52,
                  2.0**53 - 1, 2.0**53, 2.0**53 + 2, 2.0**54, 2.0**1022)
    grid = [_word(sign * x) for x in (0.0, *magnitudes) for sign in (1, -1)]
    bounded = _on_grid(wrong, (a, b), product(grid, repeat=2))

    # Independently quantify over EVERY binary64 a in [1,2). Since the
    # smaller adjacent spacing at 2^56 is 8, RNE absorbs a into +/-2^56.
    # The exact low component must therefore reproduce all 52 fraction bits.
    small = z3.Concat(bv(0x3ff, 12), z3.BitVec("fraction", 52))
    large = _word(2.0**56)
    expected = _word(-(2.0**56)) if subtract else large
    absorption = z3.substitute(z3.Or(hi.differs(expected), lo.differs(small)),
                                (a, small), (b, large))
    checks.check(
        f"exact_pred.{name}_binary64_bounded", z3.Or(z3.simplify(bounded), absorption),
        detail=(f"compiled {name}, binary64 RNE with gradual underflow: rounded high and "
                f"exact hi+lo on {len(grid)}x{len(grid)} finite nonoverflowing boundary grid; "
                "also all a in [1,2), b=2^56"),
    )


def _triangles():
    # All triples of points on a 3x3 lattice. Every nonzero determinant
    # here has magnitude >= 1 and must be accepted, not just sound if taken.
    for coordinates in product((-1, 0, 1), repeat=6):
        ax, ay, bx, by, cx, cy = coordinates
        yield coordinates, (ax - cx) * (by - cy) != (ay - cy) * (bx - cx)

    # At this cancellation boundary the A bound is just over 3*2^-52
    # times scale^2. Test each side, and unequal exact products rounding
    # to the very same double (true determinant -ulp^2 * scale^2).
    ulp = 2.0**-52
    for scale in (2.0**-400, 1.0, 2.0**400):
        for k in range(-5, 6):
            yield (scale, scale, scale, scale * (1 + k * ulp), 0, 0), abs(k) >= 4
        yield (scale * (1 + ulp), scale, scale, scale * (1 - ulp), 0, 0), False

    # The translated x and y differences round identically at 1 but not
    # at 2. The raw determinant is -2 ulps; the exact one is +0.5 ulp.
    yield (1, 1, 2, 2, -1.25 * ulp, -0.75 * ulp), False

    # At/below the small-product guard, complete underflow, overflow, and
    # cancellation of infinite rounded products all have defined decisions.
    for exponent in (-450, -451, -600, 600):
        side = 2.0**exponent
        yield (side, 0, 0, side, 0, 0), exponent == -450
    huge = sys.float_info.max
    yield (-huge, -huge, huge, huge, 0, 2.0**-1074), False


def _check_orientation(checks, ir):
    args = z3.BitVecs("ax ay bx by cx cy", 64)
    accept = Function(ir, "orient2d_accepted").run(*args)
    det = Function(ir, "orient2d_det").run(*args)
    ax, ay, bx, by, cx, cy = (z3.fpToReal(fp(arg)) for arg in args)
    exact = (ax - cx) * (by - cy) - (ay - cy) * (bx - cx)
    zero = z3.FPVal(0, z3.Float64())
    wrong_sign = z3.Or(z3.fpGT(fp(det.bits), zero) != (exact > 0),
                       z3.fpLT(fp(det.bits), zero) != (exact < 0))
    expected = z3.Bool("expected_acceptance")
    taken = accept.bits != 0
    wrong = z3.Or(z3.Not(accept.defined), taken != expected,
                  z3.And(taken, z3.Or(z3.Not(_finite(det)), wrong_sign)))
    cases = ((*map(_word, row), z3.BoolVal(decision)) for row, decision in _triangles())
    checks.check(
        "exact_pred.orient2d_fast_filter_binary64_bounded",
        _on_grid(wrong, (*args, expected), cases),
        detail=("compiled binary64 RNE orient2d filter with gradual underflow: decisions and "
                "accepted signs vs exact determinants on {-1,0,1}^6, scaled cancellation "
                "and exponent boundaries; excludes adaptive and extreme fallbacks"),
    )


def _check_control(checks, ir):
    # At 2^53, x-1 is representable and the ordered helper recovers 1.
    # At 2^54, x-1 is halfway to its predecessor and RNE rounds back to x.
    a, b = _word(1), _word(2**54)
    hi, lo = _eft(ir, "fast_two_sum", a, b)
    high, low = z3.fpToReal(fp(hi.bits)), z3.fpToReal(fp(lo.bits))
    lost = z3.fpToReal(fp(a)) + z3.fpToReal(fp(b)) - (high + low)
    checks.check(
        "exact_pred.mutant.fast_two_sum_unsorted",
        z3.And(_finite(hi), _finite(lo), lost != 0), negative=True,
        detail="compiled fast_two_sum without |a| >= |b|, binary64 RNE, a=1, b=2^54",
        witness=lambda m: f"hi={m.eval(high)}, lo={m.eval(low)}, lost={m.eval(lost)}",
    )


def verify(checks):
    """Check bounded compiled binary64 EFTs and orient2d filter decisions and signs."""
    ir = _compile_predicates()
    _check_eft(checks, ir, "two_sum")
    _check_eft(checks, ir, "two_diff")
    _check_orientation(checks, ir)
    _check_control(checks, ir)


def main(argv=None):
    return run_cli("verify_exact_predicates", verify, validator=valid_exact_pred_checks, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
