"""Named SMT proof and negative-control obligations for Cycle 3-4 / Cycle 5 verifiers."""

if __package__:
    from .checks import valid_checks
else:
    from checks import valid_checks


EXACT_PRED_PROOFS = frozenset({
    "exact_pred.two_sum_binary64_bounded",
    "exact_pred.two_diff_binary64_bounded",
    "exact_pred.orient2d_fast_filter_binary64_bounded",
})
EXACT_PRED_CONTROLS = frozenset({
    "exact_pred.mutant.fast_two_sum_unsorted",
})

VULKAN_DISPATCH_PROOFS = frozenset({
    "vulkan.ceil_div_256_overflow_free",
    "vulkan.dispatch_covers_all_pixels",
    "vulkan.packed_mask_capacity_sufficient",
})
VULKAN_DISPATCH_CONTROLS = frozenset({
    "vulkan.mutant.floor_div_tail_truncation",
})


def valid_exact_pred_checks(checks: object, *, native: bool = False) -> bool:
    return valid_checks(checks, EXACT_PRED_PROOFS, EXACT_PRED_CONTROLS, native=native)


def valid_vulkan_dispatch_checks(checks: object, *, native: bool = False) -> bool:
    return valid_checks(checks, VULKAN_DISPATCH_PROOFS, VULKAN_DISPATCH_CONTROLS, native=native)
