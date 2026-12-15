"""Named SMT proof and negative-control obligations for Cycle 6 verifiers."""

if __package__:
    from .checks import valid_checks
else:
    from checks import valid_checks


MOT_KALMAN_PROOFS = frozenset({
    "mot_kalman.binary64.mahalanobis_samples",
    "mot_kalman.symmetrized_innovation_cov",
    "mot_kalman.joseph_update_preserves_psd",
    "mot_kalman.cholesky_pivot_and_maha_nonneg",
})
MOT_KALMAN_CONTROLS = frozenset({
    "mot_kalman.mutant.missing_cholesky_pivot_guard",
})

POLYGON_CLIP_PROOFS = frozenset({
    "polygon_clip.binary64.boundary_samples",
    "polygon_clip.shoelace_ccw_winding_and_reversal",
    "polygon_clip.halfplane_intersection_on_edge_and_line",
    "polygon_clip.convex_clip_halfplane_and_area_invariant",
})
POLYGON_CLIP_CONTROLS = frozenset({
    "polygon_clip.mutant.missing_collinear_denom_guard",
})


def valid_mot_kalman_checks(checks: object, *, native: bool = False) -> bool:
    return valid_checks(checks, MOT_KALMAN_PROOFS, MOT_KALMAN_CONTROLS, native=native)


def valid_polygon_clip_checks(checks: object, *, native: bool = False) -> bool:
    return valid_checks(checks, POLYGON_CLIP_PROOFS, POLYGON_CLIP_CONTROLS, native=native)
