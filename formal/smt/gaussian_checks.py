"""Gaussian proof obligations shared by the verifier, runner and receipt gate."""

if __package__:
    from .checks import valid_checks
else:
    from checks import valid_checks

GAUSSIAN_PROOFS = frozenset({
    *(f"gaussian.{order}.{taps}" for order in ("folded", "ordered") for taps in (5, 9, 17)),
    "gaussian.vertical_pair.9", "gaussian.boundary", "gaussian.tails", "gaussian.signed_zero",
    "gaussian.replay", "gaussian.precision",
})
GAUSSIAN_CONTROLS = frozenset(f"gaussian.mutant.{case}" for case in (
    "pair", "border", "zero", "replay", "precision",
))


def valid_gaussian_checks(checks: object, *, native=False) -> bool:
    return valid_checks(checks, GAUSSIAN_PROOFS, GAUSSIAN_CONTROLS, native=native)
