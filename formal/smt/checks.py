"""Named refinement contracts shared by the provers and offline receipt gates."""

MASK_PROOFS = frozenset({
    "mask.native.fold", "mask.native.avx2", "mask.cuda.greater", "mask.cuda.clamp",
    "mask.cuda.boolean", "mask.cuda.linear", "mask.cuda.stencil", "mask.host.unpack",
})
MASK_CONTROLS = frozenset(f"mask.mutant.{case}" for case in (
    "fold", "avx2", "greater", "linear", "stencil", "unpack",
))


def valid_checks(checks, proofs, controls, *, native=False):
    if not isinstance(checks, list):
        return False
    proved, caught = set(), set()
    for row in checks:
        if not isinstance(row, dict):
            return False
        name, detail = row.get("name"), row.get("detail")
        if not isinstance(name, str) or not name.strip() or name in proved or name in caught:
            return False
        if not isinstance(detail, str) or not detail.strip():
            return False
        # KernelVerify's native parser retains name, status and detail only.
        status = row.get("status")
        if status == ("proved" if native else "PROVED") and (native or row.get("kind") == "positive"):
            proved.add(name)
        elif status == ("caught" if native else "CAUGHT") and (native or row.get("kind") == "negative"):
            caught.add(name)
        else:
            return False
    return proofs <= proved and controls <= caught


def valid_mask_checks(checks, *, native=False):
    return valid_checks(checks, MASK_PROOFS, MASK_CONTROLS, native=native)
