import SlimCVProofs.BorderIndex

/- `simd::gaussian_band` in src/simd_avx2.cpp. Offsets count doubles,
   except for `slots` (pointers). The shape guard in image_gaussian.hpp
   admits radius at most 16 and at least 64 input columns. -/
namespace SlimCVProofs

def gaussianGroups (n : Nat) := n - n % 8

def gaussianPitch (r : Nat) := gaussianGroups (min 264 (2376 / (2 * r + 1)))

theorem gaussian_pitch_bounds {r : Nat} (hr : r ≤ 16) :
    72 ≤ gaussianPitch r ∧ gaussianPitch r ≤ 264 ∧ gaussianPitch r * (2 * r + 1) ≤ 2376 := by
  have hd := Nat.div_add_mod 2376 (2 * r + 1)
  have hm := Nat.mod_lt 2376 (show 0 < 2 * r + 1 by omega)
  have hmul := Nat.mul_le_mul_right (2376 / (2 * r + 1)) (show 2 * r + 1 ≤ 33 by omega)
  have hq : 72 ≤ 2376 / (2 * r + 1) := by omega
  have hp : gaussianPitch r ≤ 2376 / (2 * r + 1) := by
    unfold gaussianPitch gaussianGroups
    omega
  refine ⟨?_, ?_, Nat.le_trans (Nat.mul_le_mul_right _ hp) (Nat.div_mul_le_self _ _)⟩ <;>
    unfold gaussianPitch gaussianGroups <;> omega

/-- Dense slots end before the separate padded output at `ring + cells`. -/
theorem gaussian_dense_ring {r slot width x : Nat} (hr : r ≤ 16)
    (hk : slot < 2 * r + 1) (hw : width ≤ gaussianPitch r) (hx : x < width) :
    slot * gaussianPitch r + x < 2376 ∧ 2376 + 16 + width + r ≤ 2720 := by
  obtain ⟨_, hp, hc⟩ := gaussian_pitch_bounds hr
  rw [Nat.mul_comm] at hc
  have hs := Nat.mul_le_mul_right (gaussianPitch r) hk
  rw [Nat.succ_mul] at hs
  omega

/-- The paired path writes the output into the retiring slot. Its left
    halo starts at slot offset zero; even the final right halo fits. -/
theorem gaussian_pair_ring {slot width x start : Nat} (hk : slot < 10)
    (hw : width ≤ gaussianPitch 4) (hx : x < width - (if start = 0 then 0 else 8)) :
    4 + (if start = 0 then 0 else 8) + slot * 272 + x < (slot + 1) * 272 ∧
    slot * 272 + 4 + width + 4 ≤ (slot + 1) * 272 ∧ (slot + 1) * 272 ≤ 2720 := by
  have hp : gaussianPitch 4 = 264 := by decide
  rw [hp] at hw
  by_cases h : start = 0 <;> simp [h] at hx ⊢ <;> omega

def gaussianSlots (r : Nat) := if r = 4 then 10 else 2 * r + 1

/-- `slots[k]` and `slots[k + count]` hold the same pointer. -/
def gaussianSlot (count offset : Nat) := if offset < count then offset else offset - count

theorem gaussian_window_bounds {r head k : Nat} (hr : r ≤ 16)
    (hh : head < gaussianSlots r) (hk : k < gaussianSlots r) :
    k + gaussianSlots r < 66 ∧ head + k < 2 * gaussianSlots r ∧
    gaussianSlot (gaussianSlots r) (head + k) < gaussianSlots r := by
  have hc : gaussianSlots r ≤ 33 := by unfold gaussianSlots; split <;> omega
  unfold gaussianSlot
  split <;> omega

theorem gaussian_window_injective {count head a b : Nat}
    (ha : a < count) (hb : b < count)
    (he : gaussianSlot count (head + a) = gaussianSlot count (head + b)) : a = b := by
  unfold gaussianSlot at he
  split at he <;> split at he <;> omega

def gaussianAdvance (count head step : Nat) :=
  if head + step = count then 0 else head + step

theorem gaussian_head_wrap {count head : Nat} (hh : head < count) :
    gaussianAdvance count head 1 < count ∧
    (count = 10 → head % 2 = 0 → head + 2 ≤ count ∧
      gaussianAdvance count head 2 < count ∧ gaussianAdvance count head 2 % 2 = 0) := by
  constructor
  · unfold gaussianAdvance; split <;> omega
  · intro hc he
    unfold gaussianAdvance
    split <;> omega

/-- The next window retains exactly the old tap at `step + k`, including
    when a pair or a single step crosses the duplicated-pointer seam. -/
theorem gaussian_window_shift {count head step k : Nat}
    (hfit : head + step ≤ count) (hk : step + k < count) :
    gaussianAdvance count head step < count ∧
    gaussianSlot count (gaussianAdvance count head step + k) =
      gaussianSlot count (head + (step + k)) := by
  constructor
  · unfold gaussianAdvance; split <;> omega
  by_cases hw : head + step = count
  · have hsmall : k < count := by omega
    have hlarge : ¬ head + (step + k) < count := by omega
    simp [gaussianAdvance, gaussianSlot, hw, hsmall, hlarge] <;> omega
  · simp only [gaussianAdvance, ite_eq_right hw, Nat.add_assoc]

def gaussianWidth (r w start : Nat) := min (w - start) (gaussianPitch r)

def gaussianInside (r w start : Nat) := gaussianGroups (gaussianWidth r w start - 2 * r)

def gaussianStripBegin (r start : Nat) := if start = 0 then 0 else start + r

def gaussianStripEnd (r w start : Nat) :=
  if gaussianWidth r w start = w - start then w else start + gaussianInside r w start + r

inductive GaussianStrip (r w : Nat) : Nat → Prop where
  | first : GaussianStrip r w 0
  | next {start} : GaussianStrip r w start → gaussianWidth r w start ≠ w - start →
      GaussianStrip r w (start + gaussianInside r w start)

/-- A nonfinal strip progresses, leaves both halos for the next strip,
    and ends exactly where that strip starts writing. -/
theorem gaussian_strip_progress {r w start : Nat} (hr : r ≤ 16) (hs : start + 2 * r < w)
    (hn : gaussianWidth r w start ≠ w - start) :
    0 < gaussianInside r w start ∧ start + gaussianInside r w start + 2 * r < w ∧
    gaussianStripBegin r (start + gaussianInside r w start) = gaussianStripEnd r w start := by
  have hp := (gaussian_pitch_bounds hr).1
  have hw : gaussianWidth r w start = gaussianPitch r ∧ gaussianPitch r < w - start := by
    unfold gaussianWidth at hn ⊢
    omega
  have hi : 0 < gaussianInside r w start ∧ start + gaussianInside r w start + 2 * r < w := by
    unfold gaussianInside gaussianGroups
    omega
  have hnext : start + gaussianInside r w start ≠ 0 := by omega
  exact ⟨hi.1, hi.2, by
    simp only [gaussianStripBegin, gaussianStripEnd, ite_eq_right hnext, ite_eq_right hn]⟩

/-- Includes a last strip too short for even one folded group. -/
theorem gaussian_strip_cover {r w x : Nat} (hr : r ≤ 16) (hw : 64 ≤ w) (hx : x < w) :
    ∃ s, GaussianStrip r w s ∧ s + 2 * r < w ∧
      gaussianStripBegin r s ≤ x ∧ x < gaussianStripEnd r w s := by
  have cover : ∀ fuel s : Nat, w - s ≤ fuel → s + 2 * r < w → GaussianStrip r w s →
      gaussianStripBegin r s ≤ x → ∃ t, GaussianStrip r w t ∧ t + 2 * r < w ∧
        gaussianStripBegin r t ≤ x ∧ x < gaussianStripEnd r w t := by
    intro fuel
    induction fuel with
    | zero => intro s hf hs; omega
    | succ fuel ih =>
      intro s hf hs hreach hleft
      by_cases hd : x < gaussianStripEnd r w s
      · exact ⟨s, hreach, hs, hleft, hd⟩
      have hn : gaussianWidth r w s ≠ w - s := by
        intro he
        simp [gaussianStripEnd, he, hx] at hd
      obtain ⟨hp, hnext, hjoin⟩ := gaussian_strip_progress hr hs hn
      exact ih (s + gaussianInside r w s) (by omega) hnext (.next hreach hn) (by omega)
  exact cover w 0 (by omega) (by omega) .first (by simp [gaussianStripBegin])

/-- Tap offsets are relative to the padded base `row - r`. Only the first
    and last strips may actually read outside the unpadded row. -/
theorem gaussian_strip_halo {r w s x k : Nat} (hr : r ≤ 16) (hs : s + 2 * r < w)
    (hl : gaussianStripBegin r s ≤ x) (hu : x < gaussianStripEnd r w s) (hk : k < 2 * r + 1) :
    2 * r < gaussianWidth r w s ∧ x - s + k < gaussianWidth r w s + 2 * r ∧
    (x - s + k < r → s = 0) ∧ (gaussianWidth r w s + r ≤ x - s + k → gaussianWidth r w s = w - s) := by
  have hp := (gaussian_pitch_bounds hr).1
  have hw : 2 * r < gaussianWidth r w s := by unfold gaussianWidth; omega
  have hi : gaussianInside r w s + 2 * r ≤ gaussianWidth r w s := by
    unfold gaussianInside gaussianGroups
    omega
  unfold gaussianStripBegin at hl
  unfold gaussianStripEnd at hu
  split at hl <;> split at hu <;> omega

theorem gaussian_pair_seam {w s rows origin i : Nat} (hn : gaussianWidth 4 w s ≠ w - s)
    (hi : i < min (origin + (if w ≤ gaussianPitch 4 then rows else 64)) rows) :
    i - origin < 64 ∧ gaussianInside 4 w s + 8 = gaussianWidth 4 w s ∧
    s + gaussianInside 4 w s + 8 < w := by
  have hp : gaussianPitch 4 = 264 := by decide
  unfold gaussianInside gaussianGroups
  unfold gaussianWidth at hn ⊢
  rw [hp] at hn hi ⊢
  split at hi <;> omega

/-- Every vertical tap is either preloaded at the band start or refilled
    by its row at the latest. For a pair, `(i + 1) + 2*r` is `i + 9`. -/
theorem gaussian_vertical_halo {first rows height origin i r k : Nat}
    (hf : first + rows ≤ height) (ho : origin ≤ i) (hi : i < rows) (hk : k < 2 * r + 1) :
    ((origin ≤ i + k ∧ i + k < origin + 2 * r) ∨
      ∃ j, origin ≤ j ∧ j ≤ i ∧ i + k = j + 2 * r) ∧
    -(r : Int) ≤ ((first + i + k : Nat) : Int) - r ∧
    ((first + i + k : Nat) : Int) - r < (height : Int) + r := by
  constructor
  · by_cases hp : i + k < origin + 2 * r
    · left; omega
    · exact Or.inr ⟨i + k - 2 * r, by omega, by omega, by omega⟩
  · omega

/-- Out-of-image vertical preload and refill coordinates go through
    `gaussian_boundary`, with a signed C++ truncated remainder. -/
def gaussianSource (nearest : Bool) (height : Nat) (y : Int) : Int :=
  if 0 ≤ y ∧ y < height then y
  else if nearest then max 0 (min y ((height : Int) - 1))
  else if normTmod y (2 * (height : Int)) < height then normTmod y (2 * (height : Int))
  else 2 * (height : Int) - 1 - normTmod y (2 * (height : Int))

theorem gaussian_source_bounds {height : Nat} (hh : 0 < height) (nearest : Bool) (y : Int) :
    0 ≤ gaussianSource nearest height y ∧ gaussianSource nearest height y < height := by
  have hm := normTmod_bounds (x := y) (p := 2 * (height : Int)) (by omega)
  unfold gaussianSource
  split
  · omega
  · split
    · omega
    · split <;> omega

end SlimCVProofs
