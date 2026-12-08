/-
SlimCVProofs.StrideNonOverlap — Arbitrary-rank non-overlap proof for sorted `(stride, dim)` axes
matching `tv_chambolle.cpp:73-92`.
-/

namespace SlimCVProofs

/-- Valid sorted `(stride, dim)` layout starting from minimum element byte footprint `acc`. -/
def ValidLayout : Nat → List (Nat × Nat) → Prop
  | _, [] => True
  | acc, (s, d) :: rest => acc ≤ s ∧ 0 < d ∧ ValidLayout (acc + s * (d - 1)) rest

/-- Final occupied extent produced by accumulating `extra = stride * (dim - 1)`. -/
def layoutOccupied (acc : Nat) : List (Nat × Nat) → Nat
  | [] => acc
  | (s, d) :: rest => layoutOccupied (acc + s * (d - 1)) rest

/-- Valid multi-index `xs` inside the dimensions of `axes`. -/
def ValidIndex : List (Nat × Nat) → List Nat → Prop
  | [], [] => True
  | (_, d) :: rest, x :: xs => x < d ∧ ValidIndex rest xs
  | _, _ => False

/-- Byte offset of multi-index `xs` relative to base pointer under `axes`. -/
def multiOffset : List (Nat × Nat) → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | (s, _) :: rest, x :: xs => x * s + multiOffset rest xs

theorem multiOffset_le_occupied :
    ∀ (axes : List (Nat × Nat)) (acc : Nat) (xs : List Nat),
      ValidLayout acc axes → ValidIndex axes xs →
      multiOffset axes xs + acc ≤ layoutOccupied acc axes
  | [], acc, [], _, _ => by
      simp [multiOffset, layoutOccupied]
  | [], _, _ :: _, _, hidx => by
      cases hidx
  | _ :: _, _, [], _, hidx => by
      cases hidx
  | (s, d) :: rest, acc, x :: xs, hlay, hidx => by
      rcases hlay with ⟨hs, hd, hrest⟩
      rcases hidx with ⟨hx, hxrest⟩
      have ih := multiOffset_le_occupied rest (acc + s * (d - 1)) xs hrest hxrest
      have hmul : x * s ≤ (d - 1) * s := Nat.mul_le_mul_right s (by omega)
      have hcomm : (d - 1) * s = s * (d - 1) := Nat.mul_comm (d - 1) s
      simp only [multiOffset, layoutOccupied]
      omega

theorem distinct_indices_disjoint :
    ∀ (axes : List (Nat × Nat)) (acc : Nat) (xs ys : List Nat),
      ValidLayout acc axes → ValidIndex axes xs → ValidIndex axes ys → xs ≠ ys →
      multiOffset axes xs + acc ≤ multiOffset axes ys ∨
        multiOffset axes ys + acc ≤ multiOffset axes xs
  | [], _, [], [], _, _, _, hne => by
      exact absurd rfl hne
  | [], _, _ :: _, _, _, hx, _, _ => by
      cases hx
  | [], _, [], _ :: _, _, _, hy, _ => by
      cases hy
  | _ :: _, _, [], _, _, hx, _, _ => by
      cases hx
  | _ :: _, _, _ :: _, [], _, _, hy, _ => by
      cases hy
  | (s, d) :: rest, acc, x :: xs, y :: ys, hlay, hix, hiy, hne => by
      rcases hlay with ⟨hs, hd, hrest⟩
      rcases hix with ⟨hx, hxrest⟩
      rcases hiy with ⟨hy, hyrest⟩
      simp only [multiOffset]
      by_cases htail : xs = ys
      · subst htail
        have hxy : x ≠ y := fun h => hne (by simp [h])
        rcases Nat.lt_or_gt_of_ne hxy with hlt | hgt
        · left
          have hmul : (x + 1) * s ≤ y * s := Nat.mul_le_mul_right s (by omega)
          have hstep : x * s + s = (x + 1) * s := by
            rw [Nat.add_mul, Nat.one_mul]
          omega
        · right
          have hmul : (y + 1) * s ≤ x * s := Nat.mul_le_mul_right s (by omega)
          have hstep : y * s + s = (y + 1) * s := by
            rw [Nat.add_mul, Nat.one_mul]
          omega
      · have ih := distinct_indices_disjoint rest (acc + s * (d - 1)) xs ys hrest hxrest hyrest htail
        have hxm : x * s ≤ s * (d - 1) := by
          rw [Nat.mul_comm s (d - 1)]
          exact Nat.mul_le_mul_right s (by omega)
        have hym : y * s ≤ s * (d - 1) := by
          rw [Nat.mul_comm s (d - 1)]
          exact Nat.mul_le_mul_right s (by omega)
        rcases ih with h1 | h2
        · left; omega
        · right; omega

end SlimCVProofs
