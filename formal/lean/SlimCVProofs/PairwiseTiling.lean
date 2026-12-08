/-
SlimCVProofs.PairwiseTiling — Formalization of pairwise 8-lane tiling and recursive split
in `src/numpy_pairwise.hpp`.
-/

namespace SlimCVProofs

/-- Number of elements handled by 8-lane unrolled blocks before tail cleanup. -/
def blocks (n : Nat) : Nat := n - n % 8

/-- Midpoint split for `pairwise_sum_impl` when `count > 128`, rounded down to a multiple of 8. -/
def splitMid (n : Nat) : Nat := (n / 2) - (n / 2) % 8

theorem blocks_mod8_eq_zero (n : Nat) : blocks n % 8 = 0 := by
  unfold blocks
  omega

theorem blocks_le (n : Nat) : blocks n ≤ n := by
  unfold blocks
  omega

theorem blocks_plus_tail (n : Nat) : blocks n + n % 8 = n := by
  unfold blocks
  omega

theorem tail_lt_eight (n : Nat) : n % 8 < 8 := by
  omega

theorem lane_lt_of_block {n i k : Nat} (hi : i < blocks n) (hmod : i % 8 = 0) (hk : k < 8) :
    i + k < n := by
  unfold blocks at hi
  omega

theorem splitMid_pos_and_lt {n : Nat} (hn : 128 < n) :
    0 < splitMid n ∧ splitMid n < n := by
  unfold splitMid
  omega

end SlimCVProofs
