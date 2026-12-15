"""Verify polygon clipping shoelace CCW winding, intersection bounds, and half-plane invariants."""

import z3

if __package__:
    from .binary64 import matches, run_binary64
    from .cycle6_checks import valid_polygon_clip_checks
    from .llvm_ir import IRError, ROOT, run_cli
else:
    from binary64 import matches, run_binary64
    from cycle6_checks import valid_polygon_clip_checks
    from llvm_ir import IRError, ROOT, run_cli


def _extract_between(text: str, start: str, end: str) -> str:
    if text.count(start) != 1 or text.count(end) != 1:
        raise IRError(f"expected unique polygon harness slice from {start!r} to {end!r}")
    i = text.index(start)
    return text[i : text.index(end, i + len(start))]


def _polygon_clip_harness() -> str:
    full_src = (ROOT / "src" / "geom2d_ops.cpp").read_text(encoding="utf-8")
    pin_src = _extract_between(
        full_src, "// FORMAL_PIN_START:POLYGON_CLIP_INVARIANTS", "// FORMAL_PIN_END:POLYGON_CLIP_INVARIANTS"
    )
    required_fragments = (
        "double area2 = signed_area2(clip);",
        "if (area2 < 0.0)",
        "std::reverse(clip.begin(), clip.end());",
        "if (orient_pts(a, b, c) < -1e-10 * l1 * l2)",
        "const bool in_prev = (orient_pts(a, b, prev) >= 0.0);",
        "const bool in_curr = (orient_pts(a, b, curr) >= 0.0);",
        "intersect_line_segment(prev, curr, a, b)",
    )
    for frag in required_fragments:
        if frag not in pin_src:
            raise IRError(f"expected fragment {frag!r} in POLYGON_CLIP_INVARIANTS pin")

    # Use the production area, clipping and orientation code, including the
    # adaptive predicate needed for points exactly on a boundary.
    predicates = (ROOT / "src" / "spatial_geometry.cpp").read_text(encoding="utf-8")
    orient_helpers = _extract_between(predicates, "// FORMAL_PIN_START:EXACT_PREDICATES", "double orient3d_adapt(")
    orient = _extract_between(predicates, "double orient2d(", "// FORMAL_PIN_END:EXACT_PREDICATES")
    helpers = _extract_between(full_src, "struct Vec2 {", "std::vector<Vec2> simplify_ring_collinear(")
    intersect = _extract_between(full_src, "Vec2 intersect_line_segment(", "// ---------- Polygon Boolean helpers")
    guard = "if (denom == 0.0) {\n        return 0.5 * (p + q);\n    }"
    if intersect.count(guard) != 1:
        raise IRError("failed to construct missing_collinear_denom_guard mutant")
    mutant = intersect.replace(guard, "").replace("intersect_line_segment", "intersect_line_segment_mut")
    return f"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

{orient_helpers}
{orient}
{helpers}
{intersect}
{mutant}
{pin_src}
"""


def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def _orient(ax, ay, bx, by, cx, cy):
    return (ax - cx) * (by - cy) - (ay - cy) * (bx - cx)


def _signed_area2_origin_shifted(pts):
    ox, oy = pts[0]
    n = len(pts)
    total = z3.RealVal(0)
    for i in range(n):
        px, py = pts[i][0] - ox, pts[i][1] - oy
        qx, qy = pts[(i + 1) % n][0] - ox, pts[(i + 1) % n][1] - oy
        total = total + _cross(px, py, qx, qy)
    return total


def verify(checks):
    """Check real polygon identities and concrete binary64 clipping samples."""
    driver = """
    const Vec2 a{0,0}, b{1,0}, p{0,1}, q{4,1};
    const Vec2 parallel = intersect_line_segment(p, q, a, b);
    emit(parallel.x); emit(parallel.y);
    emit(intersect_line_segment_mut(p, q, a, b).x);
    const Vec2 cross = intersect_line_segment(p, {4,-3}, a, b);
    emit(cross.x); emit(cross.y);
    emit(intersect_line_segment(p, {4,2}, a, b).x);
    const double s = 0x1p30;
    std::vector<Vec2> quad{{s,s}, {s,s+3}, {s+6,s+3}, {s+6,s}};
    emit(signed_area2(quad));
    std::reverse(quad.begin(), quad.end());
    emit(signed_area2(quad));
    const double subject[]{0,2, -2,-2, 2,-2};
    const double clip[]{-3,0, -3,3, 3,3, 3,0};
    const auto result = clip_polygon_convex(subject, 3, clip, 4);
    auto pts = read_and_validate_points(result.data(), result.size()/2, true, "result");
    emit(signed_area2(pts));
    std::sort(pts.begin(), pts.end(), [](Vec2 u, Vec2 v) { return u.x < v.x; });
    for (Vec2 v : pts) { emit(v.x); emit(v.y); }
    """
    px_mid, py_mid, mutant, *samples = run_binary64(_polygon_clip_harness(), driver, count=15)
    # Crossing (1,0), clamp to p, reversed areas, then clipped area2
    # and the three vertices in increasing x order.
    expected = (1, 0, 0, -36, 36, 4, -1, 0, 0, 2, 1, 0)
    checks.check(
        "polygon_clip.binary64.boundary_samples",
        z3.Not(z3.And(
            matches(px_mid, 2), matches(py_mid, 1),
            *(matches(v, ref) for v, ref in zip(samples, expected, strict=True)),
        )),
        detail="concrete binary64: parallel midpoint, crossing, clamp, translated winding, "
               "clockwise clip rectangle cutting a triangle at y=0 (area2=4)",
    )

    # 1. Origin-shifted shoelace signed_area2 is translation-invariant, equals raw shoelace,
    #    and reversing vertex order negates signed_area2 (so area2 < 0 -> reversed area2 > 0).
    x0, y0, x1, y1, x2, y2, x3, y3, dx, dy = z3.Reals("x0 y0 x1 y1 x2 y2 x3 y3 dx dy")
    quad = [(x0, y0), (x1, y1), (x2, y2), (x3, y3)]
    quad_shifted = [(x + dx, y + dy) for (x, y) in quad]
    quad_rev = list(reversed(quad))

    a2 = _signed_area2_origin_shifted(quad)
    a2_trans = _signed_area2_origin_shifted(quad_shifted)
    a2_rev = _signed_area2_origin_shifted(quad_rev)
    raw_shoelace = sum(
        _cross(quad[i][0], quad[i][1], quad[(i + 1) % 4][0], quad[(i + 1) % 4][1])
        for i in range(4)
    )
    checks.check(
        "polygon_clip.shoelace_ccw_winding_and_reversal",
        z3.Or(
            a2 != raw_shoelace,
            a2_trans != a2,
            a2_rev != -a2,
            z3.And(a2 < 0, a2_rev <= 0),
        ),
        detail="real-model: origin-shifted quadrilateral signed_area2 matches shoelace, is translation-invariant "
               "and negates under vertex reversal",
    )

    # 2. Half-plane intersection `intersect_line_segment(p, q, a, b)` when p, q cross edge ab:
    #    d1 = orient(a, b, p), d2 = orient(a, b, q) with (d1 >= 0 and d2 < 0) or (d1 < 0 and d2 >= 0)
    #    guarantees denom = d1 - d2 != 0, t = d1 / denom in [0, 1], and orient(a, b, r) == 0.
    px, py, qx, qy, ax, ay, bx, by = z3.Reals("px py qx qy ax ay bx by")
    d1 = _orient(ax, ay, bx, by, px, py)
    d2 = _orient(ax, ay, bx, by, qx, qy)
    denom = d1 - d2
    t = d1 / denom
    rx = px + t * (qx - px)
    ry = py + t * (qy - py)
    crossing = z3.Or(z3.And(d1 >= 0, d2 < 0), z3.And(d1 < 0, d2 >= 0))
    checks.check(
        "polygon_clip.halfplane_intersection_on_edge_and_line",
        z3.And(
            crossing,
            z3.Or(
                denom == 0,
                t < 0,
                t > 1,
                _orient(ax, ay, bx, by, rx, ry) != 0,
            ),
        ),
        detail="real-model: half-plane crossing has denom != 0, t in [0, 1], and orient(a,b,r) == 0",
    )

    # 3. Convex Sutherland-Hodgman half-plane clipping invariant:
    #    When a CCW triangle (p0, p1, p2) has p0 inside (o0 >= 0) and p1, p2 outside (o1 < 0, o2 < 0),
    #    the clipped triangle (p0, r01, r20) has r01 = p0 + t01*(p1-p0) with t01 = o0/(o0-o1),
    #    r20 = p0 + s20*(p2-p0) with s20 = 1 - o2/(o2-o0) = o0/(o0-o2).
    #    Then orient(a, b, r01) == 0, orient(a, b, r20) == 0, and
    #    area_clip == t01 * s20 * area_orig with 0 <= area_clip <= area_orig.
    t01, s20, o0, o1, o2, area_orig = z3.Reals("t01 s20 o0 o1 o2 area_orig")
    area_clip = t01 * s20 * area_orig
    # Linearized orient(a, b, r01) and orient(a, b, r20) by affine linearity of orient2d(a, b, .)
    orient_r01 = o0 + t01 * (o1 - o0)
    orient_r20 = o0 + s20 * (o2 - o0)
    clip_pre = z3.And(
        area_orig > 0,
        o0 >= 0,
        o1 < 0,
        o2 < 0,
        t01 * (o0 - o1) == o0,
        s20 * (o0 - o2) == o0,
    )
    checks.check(
        "polygon_clip.convex_clip_halfplane_and_area_invariant",
        z3.And(
            clip_pre,
            z3.Or(
                t01 < 0, t01 > 1,
                s20 < 0, s20 > 1,
                orient_r01 != 0,
                orient_r20 != 0,
                area_clip < 0,
                area_clip > area_orig,
            ),
        ),
        detail="real-model: clipping a CCW triangle with one inside vertex gives boundary intersections "
               "and 0 <= area_clip <= area_orig",
    )

    # With only the zero-denominator guard removed, clamp(+inf) selects q.
    checks.check(
        "polygon_clip.mutant.missing_collinear_denom_guard",
        z3.And(matches(px_mid, 2), matches(py_mid, 1), matches(mutant, 4)),
        negative=True,
        detail="concrete binary64: (0,1)..(4,1) parallel to y=0, expect midpoint x=2 "
               "vs endpoint x=4 without the denominator guard",
    )


def main(argv=None):
    return run_cli("verify_polygon_clip", verify, validator=valid_polygon_clip_checks, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
