/-
SlimCVProofs.ArrayViews — Formalization of `scale`, `view_as_blocks`, and `view_as_windows` (`src/util_views.cpp:13-41`).
-/

namespace SlimCVProofs

def blocksOuter (shape block : Nat) : Nat := shape / block

def windowsOuter (shape window step : Nat) : Nat := (shape - window) / step + 1

def viewIndex (outer inner step : Nat) : Nat := outer * step + inner

def scaleSafe (stride positive lo hi : Int) : Prop :=
  1 ≤ positive ∧
  ¬ (0 < stride ∧ hi.tdiv positive < stride) ∧
  ¬ (stride < 0 ∧ stride < lo.tdiv positive)

theorem blocks_index_lt {shape block o k : Nat}
    (_hb : 1 ≤ block) (hdvd : shape % block = 0)
    (ho : o < blocksOuter shape block) (hk : k < block) :
    viewIndex o k block < shape := by
  unfold viewIndex blocksOuter at *
  have hdecomp : shape = (shape / block) * block + shape % block := by
    rw [Nat.mul_comm]
    exact (Nat.div_add_mod shape block).symm
  have hmul : (o + 1) * block ≤ (shape / block) * block := Nat.mul_le_mul_right block ho
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

theorem blocks_index_injective {block o1 k1 o2 k2 : Nat}
    (hk1 : k1 < block) (hk2 : k2 < block)
    (heq : viewIndex o1 k1 block = viewIndex o2 k2 block) :
    o1 = o2 ∧ k1 = k2 := by
  unfold viewIndex at heq
  rw [Nat.mul_comm o1 block, Nat.mul_comm o2 block] at heq
  have hd : (block * o1 + k1) / block = (block * o2 + k2) / block := by rw [heq]
  have hm : (block * o1 + k1) % block = (block * o2 + k2) % block := by rw [heq]
  have hb0 : 0 < block := by omega
  rw [Nat.mul_add_div hb0, Nat.div_eq_of_lt hk1, Nat.add_zero] at hd
  rw [Nat.mul_add_div hb0, Nat.div_eq_of_lt hk2, Nat.add_zero] at hd
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hk1] at hm
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hk2] at hm
  exact ⟨hd, hm⟩

theorem blocks_index_surjective {shape block i : Nat}
    (hb : 1 ≤ block) (hdvd : shape % block = 0) (hi : i < shape) :
    ∃ o k, o < blocksOuter shape block ∧ k < block ∧ viewIndex o k block = i := by
  refine ⟨i / block, i % block, ?_, Nat.mod_lt i (by omega), ?_⟩
  · unfold blocksOuter
    have hdecomp : shape = (shape / block) * block := by
      have hdm := Nat.div_add_mod shape block
      rw [Nat.mul_comm] at hdm
      omega
    have hi_lt : i < block * (shape / block) := by
      rw [Nat.mul_comm]
      omega
    exact Nat.div_lt_of_lt_mul hi_lt
  · unfold viewIndex
    rw [Nat.mul_comm]
    exact Nat.div_add_mod i block

theorem windows_outer_pos (shape window step : Nat) :
    1 ≤ windowsOuter shape window step := by
  unfold windowsOuter
  exact Nat.le_add_left 1 _

theorem windows_last_end_le {shape window step : Nat}
    (_hw1 : 1 ≤ window) (hws : window ≤ shape) (_hst : 1 ≤ step) :
    ((shape - window) / step) * step + window ≤ shape := by
  have hdm : ((shape - window) / step) * step ≤ shape - window :=
    Nat.div_mul_le_self (shape - window) step
  exact Nat.add_le_of_le_sub hws hdm

theorem windows_index_lt {shape window step o k : Nat}
    (hw1 : 1 ≤ window) (hws : window ≤ shape) (hst : 1 ≤ step)
    (ho : o < windowsOuter shape window step) (hk : k < window) :
    viewIndex o k step < shape := by
  unfold viewIndex windowsOuter at *
  have ho_le : o ≤ (shape - window) / step := by omega
  have hmul : o * step ≤ ((shape - window) / step) * step := Nat.mul_le_mul_right step ho_le
  have hlast := windows_last_end_le hw1 hws hst
  calc o * step + k < ((shape - window) / step) * step + window := Nat.add_lt_add_of_le_of_lt hmul hk
    _ ≤ shape := hlast

theorem scale_no_overflow {stride positive lo hi : Int}
    (hlo : lo ≤ 0) (hhi : 0 ≤ hi) (hsafe : scaleSafe stride positive lo hi) :
    lo ≤ stride * positive ∧ stride * positive ≤ hi := by
  rcases hsafe with ⟨hp1, hhi_ok, hlo_ok⟩
  have hp0 : (0 : Int) ≤ positive := by omega
  by_cases hpos : 0 < stride
  · have hle_div : stride ≤ hi.tdiv positive :=
      Int.not_lt.mp (fun h => hhi_ok ⟨hpos, h⟩)
    rw [Int.tdiv_eq_ediv_of_nonneg hhi] at hle_div
    have hmul : stride * positive ≤ (hi / positive) * positive :=
      Int.mul_le_mul_of_nonneg_right hle_div hp0
    have hle_hi : (hi / positive) * positive ≤ hi := Int.ediv_mul_le hi (by omega)
    have hnonneg : 0 ≤ stride * positive := Int.mul_nonneg (by omega) hp0
    exact ⟨by omega, by omega⟩
  · by_cases hzero : stride = 0
    · subst hzero
      simp
      exact ⟨hlo, hhi⟩
    · have hneg : stride < 0 := by omega
      have hdiv_le : lo.tdiv positive ≤ stride :=
        Int.not_lt.mp (fun h => hlo_ok ⟨hneg, h⟩)
      have hneg_lo : 0 ≤ -lo := by omega
      have htd : (-lo).tdiv positive = -lo.tdiv positive := Int.neg_tdiv lo positive
      rw [Int.tdiv_eq_ediv_of_nonneg hneg_lo] at htd
      have hlo_ediv : lo.tdiv positive = -((-lo) / positive) := by omega
      rw [hlo_ediv] at hdiv_le
      have hmul : (-((-lo) / positive)) * positive ≤ stride * positive :=
        Int.mul_le_mul_of_nonneg_right hdiv_le hp0
      have hle_neglo : ((-lo) / positive) * positive ≤ -lo := Int.ediv_mul_le (-lo) (by omega)
      have hneg_eq : (-((-lo) / positive)) * positive = -(((-lo) / positive) * positive) :=
        Int.neg_mul ((-lo) / positive) positive
      have hnonpos : stride * positive ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) hp0
      exact ⟨by omega, by omega⟩

end SlimCVProofs
