/-
SlimCVProofs.CheckOverlap — Formalization of check_overlap (src/pixel_ops.cpp:34-43).
-/

namespace SlimCVProofs

def intervalsOverlap (a ab b bb : Nat) : Prop :=
  a < b + bb ∧ b < a + ab

def slimcvDistanceOverlap (a ab b bb : Nat) : Bool :=
  if a ≤ b then b - a < ab else a - b < bb

theorem slimcvDistanceOverlap_iff_pos {a ab b bb : Nat} (hab : 0 < ab) (hbb : 0 < bb) :
    slimcvDistanceOverlap a ab b bb = true ↔ intervalsOverlap a ab b bb := by
  unfold slimcvDistanceOverlap intervalsOverlap
  by_cases h : a ≤ b <;> simp [h] <;> omega

theorem zero_len_edge_differs :
    slimcvDistanceOverlap 0 1 0 0 = true ∧ ¬ intervalsOverlap 0 1 0 0 := by
  unfold slimcvDistanceOverlap intervalsOverlap
  decide

def slimcvCheckThrows (allowExact : Bool) (a ab b bb : Nat) : Bool :=
  !(allowExact && a == b && ab == bb) && slimcvDistanceOverlap a ab b bb

theorem slimcvCheckThrows_false_spec {allowExact : Bool} {a ab b bb : Nat}
    (hab : 0 < ab) (hbb : 0 < bb)
    (hfalse : slimcvCheckThrows allowExact a ab b bb = false) :
    (allowExact = true ∧ a = b ∧ ab = bb) ∨ ¬ intervalsOverlap a ab b bb := by
  unfold slimcvCheckThrows at hfalse
  by_cases hex : (allowExact && a == b && ab == bb) = true
  · left
    simp at hex
    exact ⟨hex.1.1, hex.1.2, hex.2⟩
  · right
    have hov : slimcvDistanceOverlap a ab b bb = false := by
      revert hfalse
      cases hex_b : (allowExact && a == b && ab == bb) <;> simp_all
    intro h
    have ht : slimcvDistanceOverlap a ab b bb = true := (slimcvDistanceOverlap_iff_pos hab hbb).mpr h
    rw [ht] at hov
    contradiction

def U64_MOD : Nat := 2 ^ 64

theorem naiveAddWraps_counterexample :
    let a := U64_MOD - 16
    let ab := 32
    a < U64_MOD ∧ (a + ab) % U64_MOD < a := by
  unfold U64_MOD
  decide

theorem u64_no_overflow_distance {a ab b bb : Nat}
    (ha : a + ab < U64_MOD) (hb : b + bb < U64_MOD) :
    (if a ≤ b then b - a else a - b) < U64_MOD := by
  split <;> omega

end SlimCVProofs
