/-
SlimCVProofs.FdkRayBounds — Formalization of 3D FDK cone-beam backprojection
positive source-distance denominator guard (`U > eps > 0`), bilinear detector
coordinate bounds (`0 ≤ u0`, `u0 + 1 < det_u`, `0 ≤ v0`, `v0 + 1 < det_v`),
and flat projection buffer indexing (`v0 * det_u + u0 < det_v * det_u`) in
`src/tomography_3d.cpp`. Pure Lean 4 core (zero external dependencies, zero sorry).
-/

namespace SlimCVProofs

/-- Flat 2D detector buffer index `v * det_u + u`. -/
def fdkFlatIndex (detU v u : Nat) : Nat :=
  v * detU + u

/-- 1. Positive source-distance guard: `den > eps` with `0 ≤ eps` implies `den > 0`,
    `den ≠ 0`, and `den * den > 0` (so `dsd / U` and `dso_sq / (U * U)` cannot divide by zero). -/
theorem fdk_source_dist_pos {den eps : Int} (heps : 0 ≤ eps) (hguard : eps < den) :
    0 < den ∧ den ≠ 0 ∧ 0 < den * den := by
  have hpos : 0 < den := by omega
  refine ⟨hpos, by omega, Int.mul_pos hpos hpos⟩

/-- 2. Bilinear fast-path guard ensures all 4 corners `(v0 + dv, u0 + du)` stay in `[0, detV) × [0, detU)`. -/
theorem fdk_bilinear_coords_in_bounds {u0 v0 detU detV : Int}
    (hu0 : 0 ≤ u0) (hu1 : u0 + 1 < detU)
    (hv0 : 0 ≤ v0) (hv1 : v0 + 1 < detV) :
    (0 ≤ u0 ∧ u0 < detU) ∧
    (0 ≤ u0 + 1 ∧ u0 + 1 < detU) ∧
    (0 ≤ v0 ∧ v0 < detV) ∧
    (0 ≤ v0 + 1 ∧ v0 + 1 < detV) := by
  omega

/-- 3. Flat detector index `v * detU + u` is strictly `< detV * detU` when `v < detV` and `u < detU`. -/
theorem fdk_flat_index_lt {detU detV v u : Nat}
    (hv : v < detV) (hu : u < detU) :
    fdkFlatIndex detU v u < detV * detU := by
  unfold fdkFlatIndex
  have hmul : (v + 1) * detU ≤ detV * detU := Nat.mul_le_mul_right detU hv
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

/-- 4. All 4 bilinear detector corner indices `v0 * detU + u0`, `v0 * detU + (u0 + 1)`,
    `(v0 + 1) * detU + u0`, `(v0 + 1) * detU + (u0 + 1)` are `< detV * detU`. -/
theorem fdk_bilinear_corners_lt {u0 v0 detU detV : Nat}
    (hu1 : u0 + 1 < detU) (hv1 : v0 + 1 < detV) :
    fdkFlatIndex detU v0 u0 < detV * detU ∧
    fdkFlatIndex detU v0 (u0 + 1) < detV * detU ∧
    fdkFlatIndex detU (v0 + 1) u0 < detV * detU ∧
    fdkFlatIndex detU (v0 + 1) (u0 + 1) < detV * detU := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact fdk_flat_index_lt (by omega) (by omega)
  · exact fdk_flat_index_lt (by omega) hu1
  · exact fdk_flat_index_lt hv1 (by omega)
  · exact fdk_flat_index_lt hv1 hu1

/-- 5. Injectivity of flat detector buffer index `v * detU + u`. -/
theorem fdk_flat_index_injective {detU v1 u1 v2 u2 : Nat}
    (hdetU : 0 < detU) (hu1 : u1 < detU) (hu2 : u2 < detU)
    (heq : fdkFlatIndex detU v1 u1 = fdkFlatIndex detU v2 u2) :
    v1 = v2 ∧ u1 = u2 := by
  unfold fdkFlatIndex at heq
  have heq' : detU * v1 + u1 = detU * v2 + u2 := by
    rw [Nat.mul_comm detU v1, Nat.mul_comm detU v2]
    exact heq
  have hv : v1 = v2 := by
    have hd : (detU * v1 + u1) / detU = (detU * v2 + u2) / detU := by rw [heq']
    rw [Nat.mul_add_div hdetU, Nat.div_eq_of_lt hu1, Nat.add_zero] at hd
    rw [Nat.mul_add_div hdetU, Nat.div_eq_of_lt hu2, Nat.add_zero] at hd
    exact hd
  have hu : u1 = u2 := by
    have hm : (detU * v1 + u1) % detU = (detU * v2 + u2) % detU := by rw [heq']
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hu1] at hm
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hu2] at hm
    exact hm
  exact ⟨hv, hu⟩

/-- 6. Signed integer floor guard compatibility: converting guarded `0 ≤ v0, u0` to `Nat`
    preserves `v0 + 1 < detV` and `u0 + 1 < detU`. -/
theorem fdk_signed_bilinear_to_nat_lt {u0 v0 detU detV : Int}
    (hu0 : 0 ≤ u0) (hu1 : u0 + 1 < detU)
    (hv0 : 0 ≤ v0) (hv1 : v0 + 1 < detV) :
    fdkFlatIndex detU.toNat v0.toNat u0.toNat < detV.toNat * detU.toNat ∧
    fdkFlatIndex detU.toNat (v0.toNat + 1) (u0.toNat + 1) < detV.toNat * detU.toNat := by
  have hu_nat : u0.toNat + 1 < detU.toNat := by omega
  have hv_nat : v0.toNat + 1 < detV.toNat := by omega
  have h := fdk_bilinear_corners_lt hu_nat hv_nat
  exact ⟨h.1, h.2.2.2⟩

end SlimCVProofs
