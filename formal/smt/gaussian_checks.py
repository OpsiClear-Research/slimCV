"""Gaussian proof obligations shared by the verifier, runner and receipt gate."""

GAUSSIAN_PROOFS = frozenset({
    *(f"gaussian.{order}.{taps}" for order in ("folded", "ordered") for taps in (5, 9, 17)),
    "gaussian.boundary", "gaussian.tails", "gaussian.signed_zero", "gaussian.replay", "gaussian.precision",
})
GAUSSIAN_CONTROLS = frozenset(f"gaussian.mutant.{case}" for case in (
    "pair", "border", "zero", "replay", "precision",
))


def valid_gaussian_checks(checks: object) -> bool:
    if not isinstance(checks, list):
        return False
    proved: set[str] = set()
    caught: set[str] = set()
    for row in checks:
        if not isinstance(row, dict):
            return False
        name, detail = row.get("name"), row.get("detail")
        if not isinstance(name, str) or not name.strip() or name in proved or name in caught:
            return False
        if not isinstance(detail, str) or not detail.strip():
            return False
        if row.get("kind") == "positive" and row.get("status") == "PROVED":
            proved.add(name)
        elif row.get("kind") == "negative" and row.get("status") == "CAUGHT":
            caught.add(name)
        else:
            return False
    return GAUSSIAN_PROOFS <= proved and GAUSSIAN_CONTROLS <= caught
