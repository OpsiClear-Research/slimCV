"""Parabolic envelope proof obligations shared by the verifier, runner and receipt gate."""

if __package__:
    from .checks import valid_checks
else:
    from checks import valid_checks

PARABOLIC_PROOFS = frozenset({
    "parabolic.no_signed_overflow",
    "parabolic.hidden_int",
    "parabolic.differential_bv",
})
PARABOLIC_CONTROLS = frozenset({
    "parabolic.mutant.strict_gt",
})


def valid_parabolic_checks(checks: object, *, native: bool = False) -> bool:
    return valid_checks(checks, PARABOLIC_PROOFS, PARABOLIC_CONTROLS, native=native)
