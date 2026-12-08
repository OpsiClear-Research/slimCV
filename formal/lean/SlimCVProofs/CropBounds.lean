/-
SlimCVProofs.CropBounds — Formalization of `clip` and axis bounds in `src/crop.cpp:45-61`.
-/

namespace SlimCVProofs

/-- Normalized coordinate clipping matching `slimcv::clip(value, size)`. -/
def clipCoord (value size : Int) : Int :=
  let v := if value < 0 then value + size else value
  max 0 (min v size)

/-- Axis start coordinate computed from slice start. -/
def clipStart (s size : Int) : Int := clipCoord s size

/-- Clamped axis stop coordinate matching `stop = std::max(start, clip(slices[i].stop, shape[i]))`. -/
def clipStop (s t size : Int) : Int :=
  max (clipStart s size) (clipCoord t size)

theorem clipCoord_bounds {value size : Int} (hsize : 0 ≤ size) :
    0 ≤ clipCoord value size ∧ clipCoord value size ≤ size := by
  unfold clipCoord
  simp [Int.max_def, Int.min_def]
  split <;> omega

theorem clipStart_nonneg {s size : Int} (hsize : 0 ≤ size) :
    0 ≤ clipStart s size := by
  exact (clipCoord_bounds hsize).1

theorem clipStop_bounds {s t size : Int} (hsize : 0 ≤ size) :
    clipStart s size ≤ clipStop s t size ∧ clipStop s t size ≤ size := by
  have h1 := clipCoord_bounds (value := s) hsize
  have h2 := clipCoord_bounds (value := t) hsize
  unfold clipStop clipStart
  simp only [Int.max_def]
  split <;> omega

theorem crop_extent_eq_stop {s t size : Int} (hsize : 0 ≤ size) :
    clipStart s size + (clipStop s t size - clipStart s size) = clipStop s t size ∧
      clipStop s t size ≤ size := by
  have hb := clipStop_bounds (s := s) (t := t) hsize
  omega

theorem crop_index_lt_size {s t size i : Int} (hsize : 0 ≤ size)
    (hi0 : 0 ≤ i) (hi1 : i < clipStop s t size - clipStart s size) :
    0 ≤ clipStart s size + i ∧ clipStart s size + i < size := by
  have hs := clipStart_nonneg (s := s) hsize
  have hb := clipStop_bounds (s := s) (t := t) hsize
  omega

theorem crop_len_le_size {s t size : Int} (hsize : 0 ≤ size) :
    clipStop s t size - clipStart s size ≤ size := by
  have hs := clipStart_nonneg (s := s) hsize
  have hb := clipStop_bounds (s := s) (t := t) hsize
  omega

end SlimCVProofs
