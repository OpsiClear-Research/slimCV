/-
SlimCVProofs.SgmPathBounds — Formalization of 8-direction SGM scanline coverage,
`2 * W * D` / `2 * W * (d_pad + 32)` ping-pong row buffer disjointness and bounds,
and sentinel-padded AVX2 disparity access safety in `src/stereo_sgm.cpp` and
`src/simd_stereo_avx2.cpp`. Pure Lean 4 core (zero external dependencies, zero sorry).
-/

namespace SlimCVProofs

/-- Forward vertical/diagonal `pred_dx` table `{0, -1, 1}` in `stereo_sgm.cpp`. -/
def sgmFwdDx : Fin 3 → Int
  | 0 => 0
  | 1 => -1
  | 2 => 1

/-- Backward vertical/diagonal `pred_dx` table `{0, 1, -1}` in `stereo_sgm.cpp`. -/
def sgmBwdDx : Fin 3 → Int
  | 0 => 0
  | 1 => 1
  | 2 => -1

/-- The 8 scanline step directions `(dx, dy)` executed by `stereo_sgm_into` in 8-path mode.
    When `y` advances from `y - 1` to `y` (`dy = 1`), `src_x = x + pred_dx` gives `dx = -pred_dx`.
    When `y` retreats from `y + 1` to `y` (`dy = -1`), `src_x = x + pred_dx` gives `dx = -pred_dx`. -/
def sgmDir : Fin 8 → Int × Int
  | 0 => (1, 0)              -- L -> R
  | 1 => (-sgmFwdDx 0, 1)    -- T -> B
  | 2 => (-sgmFwdDx 1, 1)    -- TL -> BR
  | 3 => (-sgmFwdDx 2, 1)    -- TR -> BL
  | 4 => (-1, 0)             -- R -> L
  | 5 => (-sgmBwdDx 0, -1)   -- B -> T
  | 6 => (-sgmBwdDx 1, -1)   -- BR -> TL
  | 7 => (-sgmBwdDx 2, -1)   -- BL -> TR

/-- Padded disparity count `d_pad = ((D + 15) / 16) * 16`. -/
def sgmDPad (D : Nat) : Nat :=
  ((D + 15) / 16) * 16

/-- Row-slot stride `slot_stride = d_pad + 32` (16 left + 16 right `0xFFFF` sentinels). -/
def sgmSlotStride (D : Nat) : Nat :=
  sgmDPad D + 32

/-- Flat index inside a 2-bank (`2 * W * stride`) ping-pong row buffer. -/
def sgmPingPongOffset (bank width stride x off : Nat) : Nat :=
  bank * (width * stride) + x * stride + off

/-- 1. All 8 SGM scanline directions are pairwise distinct. -/
theorem sgm_8dir_injective : ∀ i j : Fin 8, sgmDir i = sgmDir j → i = j := by
  decide

/-- 2. None of the 8 SGM scanline directions is `(0, 0)`, and all have `|dx|, |dy| ≤ 1`. -/
theorem sgm_8dir_unit_nonzero :
    ∀ i : Fin 8,
      sgmDir i ≠ (0, 0) ∧
      -1 ≤ (sgmDir i).1 ∧ (sgmDir i).1 ≤ 1 ∧
      -1 ≤ (sgmDir i).2 ∧ (sgmDir i).2 ≤ 1 := by
  decide

/-- 3. The 8 SGM scanline directions cover every non-zero direction in `{-1, 0, 1}^2`. -/
theorem sgm_8dir_exhaustive :
    ∀ dx dy : Int, -1 ≤ dx → dx ≤ 1 → -1 ≤ dy → dy ≤ 1 → (dx ≠ 0 ∨ dy ≠ 0) →
      ∃ i : Fin 8, sgmDir i = (dx, dy) := by
  intro dx dy hdx0 hdx1 hdy0 hdy1 hnz
  have hcases :
      (dx = -1 ∧ dy = -1) ∨ (dx = -1 ∧ dy = 0) ∨ (dx = -1 ∧ dy = 1) ∨
      (dx = 0  ∧ dy = -1) ∨ (dx = 0  ∧ dy = 1) ∨
      (dx = 1  ∧ dy = -1) ∨ (dx = 1  ∧ dy = 0) ∨ (dx = 1  ∧ dy = 1) := by
    omega
  rcases hcases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
    ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · exact ⟨6, rfl⟩
  · exact ⟨4, rfl⟩
  · exact ⟨3, rfl⟩
  · exact ⟨5, rfl⟩
  · exact ⟨1, rfl⟩
  · exact ⟨7, rfl⟩
  · exact ⟨0, rfl⟩
  · exact ⟨2, rfl⟩

/-- 4. `d_pad` is a positive multiple of 16 dominating `D`. -/
theorem sgm_dpad_bounds {D : Nat} (hD : 0 < D) :
    D ≤ sgmDPad D ∧ 0 < sgmDPad D ∧ sgmDPad D % 16 = 0 := by
  unfold sgmDPad
  have h1 : (D + 15) / 16 * 16 + (D + 15) % 16 = D + 15 := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod (D + 15) 16
  have h2 : (D + 15) % 16 < 16 := Nat.mod_lt _ (by omega)
  refine ⟨by omega, by omega, ?_⟩
  simp [Nat.mul_mod_left]

/-- 5. Every AVX2 read `(prev + k - 1)`, `(prev + k)`, `(prev + k + 1)` over 16 lanes
    at base `slot + 16` stays strictly inside `[0, slot_stride)`. -/
theorem sgm_simd_slot_in_bounds {D k lane : Nat} {delta : Int}
    (hk : k + 16 ≤ sgmDPad D) (hlane : lane < 16)
    (hdelta : -1 ≤ delta ∧ delta ≤ 1) :
    0 ≤ (16 + k + lane : Int) + delta ∧
    (16 + k + lane : Int) + delta < (sgmSlotStride D : Int) := by
  unfold sgmSlotStride
  omega

/-- 6. In-bounds predecessor column check `0 ≤ x + pred_dx < width`. -/
theorem sgm_pred_col_in_bounds {x width : Nat} {predDx : Int}
    (hlo : 0 ≤ (x : Int) + predDx) (hhi : (x : Int) + predDx < (width : Int)) :
    Int.toNat ((x : Int) + predDx) < width := by
  omega

/-- 7. Every access `(bank, x, off)` in the `2 * W * stride` ping-pong buffer is in bounds. -/
theorem sgm_pingpong_in_bounds {bank width stride x off : Nat}
    (hbank : bank < 2) (hx : x < width) (hoff : off < stride) :
    sgmPingPongOffset bank width stride x off < 2 * (width * stride) := by
  unfold sgmPingPongOffset
  have h1 : x * stride + off < width * stride := by
    have hmul : (x + 1) * stride ≤ width * stride := Nat.mul_le_mul_right stride hx
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  have h2 : bank * (width * stride) + (x * stride + off) < 2 * (width * stride) := by
    have hmul : (bank + 1) * (width * stride) ≤ 2 * (width * stride) :=
      Nat.mul_le_mul_right (width * stride) hbank
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  omega

/-- Helper: `sgmPingPongOffset` is injective on valid `(bank, x, off)` coordinates. -/
theorem sgm_pingpong_injective {width stride b1 b2 x1 x2 off1 off2 : Nat}
    (hw : 0 < width) (hs : 0 < stride)
    (hx1 : x1 < width) (hx2 : x2 < width)
    (ho1 : off1 < stride) (ho2 : off2 < stride)
    (heq : sgmPingPongOffset b1 width stride x1 off1 =
           sgmPingPongOffset b2 width stride x2 off2) :
    b1 = b2 ∧ x1 = x2 ∧ off1 = off2 := by
  unfold sgmPingPongOffset at heq
  have hws : 0 < width * stride := Nat.mul_pos hw hs
  have hr1 : x1 * stride + off1 < width * stride := by
    have hmul : (x1 + 1) * stride ≤ width * stride := Nat.mul_le_mul_right stride hx1
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  have hr2 : x2 * stride + off2 < width * stride := by
    have hmul : (x2 + 1) * stride ≤ width * stride := Nat.mul_le_mul_right stride hx2
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  have heq' : (width * stride) * b1 + (x1 * stride + off1) =
              (width * stride) * b2 + (x2 * stride + off2) := by
    rw [Nat.mul_comm (width * stride) b1, Nat.mul_comm (width * stride) b2]
    omega
  have hb : b1 = b2 := by
    have hd : ((width * stride) * b1 + (x1 * stride + off1)) / (width * stride) =
              ((width * stride) * b2 + (x2 * stride + off2)) / (width * stride) := by rw [heq']
    rw [Nat.mul_add_div hws, Nat.div_eq_of_lt hr1, Nat.add_zero] at hd
    rw [Nat.mul_add_div hws, Nat.div_eq_of_lt hr2, Nat.add_zero] at hd
    exact hd
  have hr : x1 * stride + off1 = x2 * stride + off2 := by
    have hm : ((width * stride) * b1 + (x1 * stride + off1)) % (width * stride) =
              ((width * stride) * b2 + (x2 * stride + off2)) % (width * stride) := by rw [heq']
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hr1] at hm
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hr2] at hm
    exact hm
  have hr' : stride * x1 + off1 = stride * x2 + off2 := by
    rw [Nat.mul_comm stride x1, Nat.mul_comm stride x2]
    exact hr
  have hx : x1 = x2 := by
    have hd : (stride * x1 + off1) / stride = (stride * x2 + off2) / stride := by rw [hr']
    rw [Nat.mul_add_div hs, Nat.div_eq_of_lt ho1, Nat.add_zero] at hd
    rw [Nat.mul_add_div hs, Nat.div_eq_of_lt ho2, Nat.add_zero] at hd
    exact hd
  have ho : off1 = off2 := by
    have hm : (stride * x1 + off1) % stride = (stride * x2 + off2) % stride := by rw [hr']
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt ho1] at hm
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt ho2] at hm
    exact hm
  exact ⟨hb, hx, ho⟩

/-- 8. Ping-pong read (`bank = 0`) and write (`bank = 1`) buffers of size `W * stride`
    (for both `stride = D` and `stride = d_pad + 32`) are completely disjoint. -/
theorem sgm_pingpong_disjoint {width stride b1 b2 x1 x2 off1 off2 : Nat}
    (hw : 0 < width) (hs : 0 < stride)
    (hx1 : x1 < width) (hx2 : x2 < width)
    (ho1 : off1 < stride) (ho2 : off2 < stride)
    (hne : b1 ≠ b2) :
    sgmPingPongOffset b1 width stride x1 off1 ≠
    sgmPingPongOffset b2 width stride x2 off2 := by
  intro heq
  obtain ⟨hb, _, _⟩ := sgm_pingpong_injective hw hs hx1 hx2 ho1 ho2 heq
  exact hne hb

/-- 9. Aggregated cost buffer index `y * (W * d_pad) + x * d_pad + (k + lane)` is within `H * (W * d_pad)`. -/
theorem sgm_agg_index_in_bounds {height width dPad y x d : Nat}
    (hy : y < height) (hx : x < width) (hd : d < dPad) :
    y * (width * dPad) + x * dPad + d < height * (width * dPad) := by
  have h1 : x * dPad + d < width * dPad := by
    have hmul : (x + 1) * dPad ≤ width * dPad := Nat.mul_le_mul_right dPad hx
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  have h2 : y * (width * dPad) + (x * dPad + d) < height * (width * dPad) := by
    have hmul : (y + 1) * (width * dPad) ≤ height * (width * dPad) :=
      Nat.mul_le_mul_right (width * dPad) hy
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  omega

end SlimCVProofs
