"""Named SMT proof and negative-control obligations for C-Formal verifiers."""

if __package__:
    from .checks import valid_checks
else:
    from checks import valid_checks


EIKONAL_PROOFS = frozenset({
    "eikonal.binary64.boundary_updates",
    "eikonal.discriminant_2d_nonneg",
    "eikonal.upwind_monotonicity_2d",
    "eikonal.nd_step_discriminant_and_upwind",
    "eikonal.godunov_2d_equiv_small",
})
EIKONAL_CONTROLS = frozenset({
    "eikonal.mutant.missing_1d_fallback",
})

SGM_PROOFS = frozenset({
    "sgm.min_reduction_16",
    "sgm.step_avx2_equiv_scalar",
    "sgm.step_overflow_free",
})
SGM_CONTROLS = frozenset({
    "sgm.mutant.unwrapped_add",
})

FAST_PROOFS = frozenset({
    "fast9.signed_xor_threshold_equiv",
    "fast9.compass_early_out_sound",
    "fast9.doubling_arc9_equiv_scalar",
})
FAST_CONTROLS = frozenset({
    "fast9.mutant.wrong_arc_wrap",
})

LIFTING_PROOFS = frozenset({
    "lifting53.no_signed_overflow",
    "lifting53.roundtrip_n4",
    "lifting53.roundtrip_n6",
    "lifting53.roundtrip_n8",
})
LIFTING_CONTROLS = frozenset({
    "lifting53.mutant.wrong_rounding_bias",
})

LIE_SMALL_LA_PROOFS = frozenset({
    "lie.binary64.small_angle_samples",
    "lie.small_angle_branch_no_div_zero",
    "lie.taylor_coeff_positive_and_bounded",
    "ba.lm_damping_monotonicity",
})
LIE_SMALL_LA_CONTROLS = frozenset({
    "lie.mutant.missing_small_angle_guard",
})


def valid_eikonal_checks(checks: object, *, native: bool = False) -> bool:
    return valid_checks(checks, EIKONAL_PROOFS, EIKONAL_CONTROLS, native=native)


def valid_sgm_checks(checks: object, *, native: bool = False) -> bool:
    return valid_checks(checks, SGM_PROOFS, SGM_CONTROLS, native=native)


def valid_fast_checks(checks: object, *, native: bool = False) -> bool:
    return valid_checks(checks, FAST_PROOFS, FAST_CONTROLS, native=native)


def valid_lifting_checks(checks: object, *, native: bool = False) -> bool:
    return valid_checks(checks, LIFTING_PROOFS, LIFTING_CONTROLS, native=native)


def valid_lie_small_la_checks(checks: object, *, native: bool = False) -> bool:
    return valid_checks(checks, LIE_SMALL_LA_PROOFS, LIE_SMALL_LA_CONTROLS, native=native)
