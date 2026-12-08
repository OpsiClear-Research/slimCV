/-
SlimCVProofs.BorderIndex — Formalization of `slimcv::detail::map_border_index` (`src/border_index.hpp:8-24`).
-/

namespace SlimCVProofs

inductive BorderMode
  | constant
  | nearest
  | wrap
  | reflect
  | mirror
  deriving DecidableEq

/-- C++ truncated-remainder modulo normalization: `x %= p; if (x < 0) x += p;`. -/
def normTmod (x p : Int) : Int :=
  if x.tmod p < 0 then x.tmod p + p else x.tmod p

/-- Model of `slimcv::detail::map_border_index` for `length : Nat`. -/
def mapBorderIndex (x : Int) (length : Nat) (mode : BorderMode) : Int :=
  let n : Int := length
  if 0 ≤ x ∧ x < n then x
  else match mode with
    | .constant => -1
    | .nearest  => max 0 (min x (n - 1))
    | .wrap     => normTmod x n
    | .reflect  =>
      if length == 1 then 0
      else
        let period : Int := 2 * n
        let y := normTmod x period
        if y < n then y else period - 1 - y
    | .mirror   =>
      if length == 1 then 0
      else
        let period : Int := 2 * (n - 1)
        let y := normTmod x period
        if y < n then y else period - y

private theorem tmod_range_pos {x p : Int} (hp : 0 < p) : -p < x.tmod p ∧ x.tmod p < p := by
  have hlt : x.tmod p < p := Int.tmod_lt_of_pos x hp
  have hgt : -p < x.tmod p := by
    have hneg := Int.tmod_lt_of_pos (-x) hp
    rw [Int.neg_tmod] at hneg
    omega
  exact ⟨hgt, hlt⟩

theorem normTmod_bounds {x p : Int} (hp : 0 < p) :
    0 ≤ normTmod x p ∧ normTmod x p < p := by
  have hr := tmod_range_pos (x := x) hp
  unfold normTmod
  split <;> omega

theorem normTmod_eq_of_nonneg_lt {x p : Int} (hx0 : 0 ≤ x) (hxp : x < p) :
    normTmod x p = x := by
  have ht : x.tmod p = x := Int.tmod_eq_of_lt hx0 hxp
  unfold normTmod
  rw [ht]
  split <;> omega

theorem mapBorderIndex_in_range {x : Int} {n : Nat} {m : BorderMode}
    (h0 : 0 ≤ x) (h1 : x < n) : mapBorderIndex x n m = x := by
  unfold mapBorderIndex
  simp [h0, h1]

theorem mapBorderIndex_constant_oob {x : Int} {n : Nat}
    (hoob : x < 0 ∨ (n : Int) ≤ x) : mapBorderIndex x n .constant = -1 := by
  unfold mapBorderIndex
  have hnot : ¬ (0 ≤ x ∧ x < n) := by omega
  simp [hnot]

theorem mapBorderIndex_nonconstant_bounds {x : Int} {n : Nat} {m : BorderMode}
    (hn : 0 < n) (hm : m ≠ .constant) :
    0 ≤ mapBorderIndex x n m ∧ mapBorderIndex x n m < n := by
  unfold mapBorderIndex
  by_cases hin : 0 ≤ x ∧ x < (n : Int)
  · simp [hin]
  · simp only [hin, ↓reduceIte]
    cases m with
    | constant => exact absurd rfl hm
    | nearest =>
      simp [Int.max_def, Int.min_def]
      split <;> omega
    | wrap =>
      exact normTmod_bounds (x := x) (p := (n : Int)) (by omega)
    | reflect =>
      by_cases hn1 : n == 1
      · have hn_eq : n = 1 := by simpa using hn1
        subst hn_eq
        simp
      · simp only [hn1, Bool.false_eq_true, ↓reduceIte]
        have hp : 0 < 2 * (n : Int) := by omega
        have hy := normTmod_bounds (x := x) hp
        split <;> omega
    | mirror =>
      by_cases hn1 : n == 1
      · have hn_eq : n = 1 := by simpa using hn1
        subst hn_eq
        simp
      · have hn_ne : n ≠ 1 := by simpa using hn1
        simp only [hn1, Bool.false_eq_true, ↓reduceIte]
        have hp : 0 < 2 * ((n : Int) - 1) := by omega
        have hy := normTmod_bounds (x := x) hp
        split <;> omega

theorem mapBorderIndex_singleton {x : Int} {m : BorderMode} (hm : m ≠ .constant) :
    mapBorderIndex x 1 m = 0 := by
  have hb := mapBorderIndex_nonconstant_bounds (x := x) (n := 1) (m := m) (by decide) hm
  omega

theorem mapBorderIndex_reflect_left {n : Nat} {k : Int}
    (hn : 0 < n) (hk0 : 0 ≤ k) (hk1 : k < n) :
    mapBorderIndex (-1 - k) n .reflect = k := by
  unfold mapBorderIndex
  have hneg : ¬ (0 ≤ -1 - k ∧ -1 - k < (n : Int)) := by omega
  simp only [hneg, ↓reduceIte]
  by_cases hn1 : n == 1
  · have hn_eq : n = 1 := by simpa using hn1
    subst hn_eq
    simp; omega
  · simp only [hn1, Bool.false_eq_true, ↓reduceIte]
    have hneg_pos : 0 ≤ 1 + k := by omega
    have hneg_lt : 1 + k < 2 * (n : Int) := by omega
    have hmod_neg : (-1 - k).tmod (2 * (n : Int)) = -1 - k := by
      have hrewrite : -1 - k = -(1 + k) := by omega
      rw [hrewrite, Int.neg_tmod, Int.tmod_eq_of_lt hneg_pos hneg_lt]
    have hy : normTmod (-1 - k) (2 * (n : Int)) = 2 * (n : Int) - 1 - k := by
      unfold normTmod
      rw [hmod_neg]
      have hneg1 : -1 - k < 0 := by omega
      simp [hneg1]
      omega
    rw [hy]
    have hcmp : ¬ (2 * (n : Int) - 1 - k < (n : Int)) := by omega
    simp [hcmp]
    omega

theorem mapBorderIndex_reflect_right {n : Nat} {k : Int}
    (hn : 0 < n) (hk0 : 0 ≤ k) (hk1 : k < n) :
    mapBorderIndex ((n : Int) + k) n .reflect = (n : Int) - 1 - k := by
  unfold mapBorderIndex
  have hoob : ¬ (0 ≤ (n : Int) + k ∧ (n : Int) + k < (n : Int)) := by omega
  simp only [hoob, ↓reduceIte]
  by_cases hn1 : n == 1
  · have hn_eq : n = 1 := by simpa using hn1
    subst hn_eq
    simp; omega
  · simp only [hn1, Bool.false_eq_true, ↓reduceIte]
    have hy : normTmod ((n : Int) + k) (2 * (n : Int)) = (n : Int) + k :=
      normTmod_eq_of_nonneg_lt (by omega) (by omega)
    rw [hy]
    have hcmp : ¬ ((n : Int) + k < (n : Int)) := by omega
    simp [hcmp]
    omega

theorem mapBorderIndex_mirror_left {n : Nat} {k : Int}
    (hn : 1 < n) (hk0 : 1 ≤ k) (hk1 : k < n) :
    mapBorderIndex (-k) n .mirror = k := by
  unfold mapBorderIndex
  have hoob : ¬ (0 ≤ -k ∧ -k < (n : Int)) := by omega
  have hn1 : (n == 1) = false := by
    apply Bool.eq_false_iff.mpr
    intro h
    have : n = 1 := by simpa using h
    omega
  simp only [hoob, ↓reduceIte, hn1, Bool.false_eq_true]
  have hmod_neg : (-k).tmod (2 * ((n : Int) - 1)) = -k := by
    rw [Int.neg_tmod, Int.tmod_eq_of_lt (by omega) (by omega)]
  have hy : normTmod (-k) (2 * ((n : Int) - 1)) = 2 * ((n : Int) - 1) - k := by
    unfold normTmod
    rw [hmod_neg]
    split <;> omega
  change (if normTmod (-k) (2 * ((n : Int) - 1)) < (n : Int)
          then normTmod (-k) (2 * ((n : Int) - 1))
          else 2 * ((n : Int) - 1) - normTmod (-k) (2 * ((n : Int) - 1))) = k
  rw [hy]
  split <;> omega

end SlimCVProofs
