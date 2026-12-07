/-
SlimCVProofs.NormalizeIndex — Negative axis normalization invariants.
-/

namespace SlimCVProofs

def normalizeAxis (axis : Int) (ndim : Nat) : Option Nat :=
  let norm := if axis < 0 then axis + (ndim : Int) else axis
  if 0 ≤ norm ∧ norm < (ndim : Int) then some norm.toNat else none

theorem normalizeAxis_lt {axis : Int} {ndim k : Nat}
    (h : normalizeAxis axis ndim = some k) : k < ndim := by
  unfold normalizeAxis at h
  by_cases hneg : axis < 0
  · simp [hneg] at h
    rcases h with ⟨⟨_, _⟩, rfl⟩
    omega
  · simp [hneg] at h
    rcases h with ⟨⟨_, _⟩, rfl⟩
    omega

theorem normalizeAxis_nonneg {i : Int} {ndim : Nat}
    (h0 : 0 ≤ i) (hhi : i < (ndim : Int)) :
    normalizeAxis i ndim = some i.toNat := by
  unfold normalizeAxis
  have hneg : ¬ (i < 0) := by omega
  simp [hneg, h0, hhi]

theorem normalizeAxis_neg {i : Int} {ndim : Nat}
    (hlo : - (ndim : Int) ≤ i) (hneg : i < 0) :
    normalizeAxis i ndim = some (i + (ndim : Int)).toNat := by
  unfold normalizeAxis
  have h0 : 0 ≤ i + (ndim : Int) := by omega
  have hhi : i + (ndim : Int) < (ndim : Int) := by omega
  simp [hneg, h0, hhi]

theorem normalizeAxis_oob_pos {i : Int} {ndim : Nat} (h : (ndim : Int) ≤ i) :
    normalizeAxis i ndim = none := by
  unfold normalizeAxis
  have hneg : ¬ (i < 0) := by omega
  simp [hneg, Int.not_lt.mpr h]

theorem normalizeAxis_oob_neg {i : Int} {ndim : Nat} (h : i < - (ndim : Int)) :
    normalizeAxis i ndim = none := by
  unfold normalizeAxis
  have hneg : i < 0 := by omega
  have hlt : ¬ (0 ≤ i + (ndim : Int)) := by omega
  simp [hneg, hlt]

end SlimCVProofs
