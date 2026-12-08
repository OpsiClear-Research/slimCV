/-
SlimCVProofs.BoundaryCsr — Formalization of `build_csr_layout` prefix sums and cursor partitioning (`src/graph_rag.cpp:675-695`).
-/

namespace SlimCVProofs

def csrIndptr (lo hi : Nat → Nat) : Nat → Nat
  | 0     => 0
  | r + 1 => csrIndptr lo hi r + (lo r + hi r)

def loCursor (lo hi : Nat → Nat) (r : Nat) : Nat := csrIndptr lo hi r

def hiCursor (lo hi : Nat → Nat) (r : Nat) : Nat := csrIndptr lo hi r + lo r

theorem csrIndptr_zero (lo hi : Nat → Nat) : csrIndptr lo hi 0 = 0 := rfl

theorem csrIndptr_mono (lo hi : Nat → Nat) {r1 r2 : Nat} (h : r1 ≤ r2) :
    csrIndptr lo hi r1 ≤ csrIndptr lo hi r2 := by
  induction r2 with
  | zero =>
    have hr1 : r1 = 0 := by omega
    subst hr1
    exact Nat.le_refl _
  | succ r2 ih =>
    by_cases heq : r1 = r2 + 1
    · subst heq; exact Nat.le_refl _
    · have hle : r1 ≤ r2 := by omega
      have ih' := ih hle
      change csrIndptr lo hi r1 ≤ csrIndptr lo hi r2 + (lo r2 + hi r2)
      omega

theorem row_cursors_ordered (lo hi : Nat → Nat) (r : Nat) :
    loCursor lo hi r ≤ hiCursor lo hi r ∧ hiCursor lo hi r ≤ csrIndptr lo hi (r + 1) := by
  unfold loCursor hiCursor
  simp [csrIndptr]

theorem lo_scatter_in_row (lo hi : Nat → Nat) {r k : Nat} (hk : k < lo r) :
    loCursor lo hi r + k < hiCursor lo hi r ∧ loCursor lo hi r + k < csrIndptr lo hi (r + 1) := by
  unfold loCursor hiCursor
  simp [csrIndptr]
  omega

theorem hi_scatter_in_row (lo hi : Nat → Nat) {r k : Nat} (hk : k < hi r) :
    hiCursor lo hi r ≤ hiCursor lo hi r + k ∧ hiCursor lo hi r + k < csrIndptr lo hi (r + 1) := by
  unfold hiCursor
  simp [csrIndptr]
  omega

theorem lo_hi_scatter_disjoint (lo hi : Nat → Nat) {r k1 k2 : Nat}
    (hk1 : k1 < lo r) (_hk2 : k2 < hi r) :
    loCursor lo hi r + k1 < hiCursor lo hi r + k2 := by
  unfold loCursor hiCursor
  omega

theorem distinct_rows_disjoint (lo hi : Nat → Nat) {r1 r2 p1 p2 : Nat}
    (hr : r1 < r2) (hp1 : p1 < csrIndptr lo hi (r1 + 1)) (hp2 : loCursor lo hi r2 ≤ p2) :
    p1 < p2 := by
  have hm := csrIndptr_mono lo hi (r1 := r1 + 1) (r2 := r2) (by omega)
  unfold loCursor at hp2
  omega

end SlimCVProofs
