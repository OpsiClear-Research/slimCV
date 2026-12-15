/-
SlimCVProofs.TsdfVoxelIndex — Formalization of TSDF voxel-to-block Euclidean
decomposition (`floor_div_i64` / `ediv`), local coordinate bounds `0 ≤ local < B`,
3D linear block voxel offset `(lz * B + ly) * B + lx < B^3`, and injectivity
(`linear_eq -> coords_eq`) in `src/vision3d_tsdf.cpp`.
Pure Lean 4 core (zero external dependencies, zero sorry).
-/

namespace SlimCVProofs

/-- Euclidean block coordinate `floor(v / B)` matching `floor_div_i64(v, B)` for `B > 0`. -/
def tsdfBlockCoord (v B : Int) : Int :=
  v / B

/-- Local coordinate inside block `lx = v - bx * B`. -/
def tsdfLocalCoord (v B : Int) : Int :=
  v - tsdfBlockCoord v B * B

/-- Linear voxel offset `(lz * B + ly) * B + lx` inside a `B x B x B` `VoxelBlock`. -/
def tsdfVoxelOffset (B lx ly lz : Nat) : Nat :=
  (lz * B + ly) * B + lx

/-- 1. Euclidean division/mod block decomposition: `v = block * B + local`. -/
theorem tsdf_block_decomp (v : Int) {B : Int} (_hB : 0 < B) :
    v = tsdfBlockCoord v B * B + tsdfLocalCoord v B := by
  unfold tsdfLocalCoord tsdfBlockCoord
  omega

/-- 2. Local coordinate equals `v % B` and satisfies `0 ≤ local < B`. -/
theorem tsdf_local_eq_emod (v : Int) {B : Int} (_hB : 0 < B) :
    tsdfLocalCoord v B = v % B := by
  unfold tsdfLocalCoord tsdfBlockCoord
  have h := Int.mul_ediv_add_emod v B
  rw [Int.mul_comm B (v / B)] at h
  omega

theorem tsdf_local_bounds (v : Int) {B : Int} (hB : 0 < B) :
    0 ≤ tsdfLocalCoord v B ∧ tsdfLocalCoord v B < B := by
  rw [tsdf_local_eq_emod v hB]
  have hne : B ≠ 0 := by omega
  exact ⟨Int.emod_nonneg v hne, Int.emod_lt_of_pos v hB⟩

/-- 3. Uniqueness of `(block, local)` decomposition when `0 ≤ local < B`. -/
theorem tsdf_block_local_unique (v bx lx : Int) {B : Int} (hB : 0 < B)
    (hdecomp : v = bx * B + lx) (hlo : 0 ≤ lx) (hhi : lx < B) :
    bx = tsdfBlockCoord v B ∧ lx = tsdfLocalCoord v B := by
  have hdecomp' := tsdf_block_decomp v hB
  obtain ⟨hlb, hub⟩ := tsdf_local_bounds v hB
  have hdiff : (bx - tsdfBlockCoord v B) * B = tsdfLocalCoord v B - lx := by
    calc
      (bx - tsdfBlockCoord v B) * B
        = bx * B - tsdfBlockCoord v B * B := Int.sub_mul bx (tsdfBlockCoord v B) B
      _ = (v - lx) - (v - tsdfLocalCoord v B) := by omega
      _ = tsdfLocalCoord v B - lx := by omega
  have hq : bx = tsdfBlockCoord v B := by
    by_cases hlt : bx < tsdfBlockCoord v B
    · have hle : bx - tsdfBlockCoord v B ≤ -1 := by omega
      have hmul : (bx - tsdfBlockCoord v B) * B ≤ (-1) * B :=
        Int.mul_le_mul_of_nonneg_right hle (by omega)
      omega
    · by_cases hgt : tsdfBlockCoord v B < bx
      · have hge : 1 ≤ bx - tsdfBlockCoord v B := by omega
        have hmul : 1 * B ≤ (bx - tsdfBlockCoord v B) * B :=
          Int.mul_le_mul_of_nonneg_right hge (by omega)
        omega
      · omega
  refine ⟨hq, ?_⟩
  rw [hq] at hdecomp
  omega

/-- 4. Expanded form `tsdfVoxelOffset B lx ly lz = lz * B * B + ly * B + lx`. -/
theorem tsdf_voxel_offset_eq (B lx ly lz : Nat) :
    tsdfVoxelOffset B lx ly lz = lz * B * B + ly * B + lx := by
  unfold tsdfVoxelOffset
  rw [Nat.add_mul]

/-- 5. Linear voxel offset is strictly inside `B * B * B` when `lx, ly, lz < B`. -/
theorem tsdf_voxel_offset_lt {B lx ly lz : Nat}
    (hx : lx < B) (hy : ly < B) (hz : lz < B) :
    tsdfVoxelOffset B lx ly lz < B * B * B := by
  unfold tsdfVoxelOffset
  have hxy : lz * B + ly < B * B := by
    have hmul : (lz + 1) * B ≤ B * B := Nat.mul_le_mul_right B hz
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  have hmul2 : (lz * B + ly + 1) * B ≤ (B * B) * B := Nat.mul_le_mul_right B hxy
  rw [Nat.add_mul, Nat.one_mul] at hmul2
  omega

/-- 6. Injectivity of 3D linear offset: equal linear offsets imply equal `(lx, ly, lz)`. -/
theorem tsdf_voxel_offset_injective {B x1 y1 z1 x2 y2 z2 : Nat}
    (hB : 0 < B)
    (hx1 : x1 < B) (hx2 : x2 < B)
    (hy1 : y1 < B) (hy2 : y2 < B)
    (hz1 : z1 < B) (hz2 : z2 < B)
    (heq : tsdfVoxelOffset B x1 y1 z1 = tsdfVoxelOffset B x2 y2 z2) :
    x1 = x2 ∧ y1 = y2 ∧ z1 = z2 := by
  have _ := hz1
  have _ := hz2
  unfold tsdfVoxelOffset at heq
  have heq' : B * (z1 * B + y1) + x1 = B * (z2 * B + y2) + x2 := by
    rw [Nat.mul_comm B (z1 * B + y1), Nat.mul_comm B (z2 * B + y2)]
    exact heq
  have hlxy : z1 * B + y1 = z2 * B + y2 := by
    have hd : (B * (z1 * B + y1) + x1) / B = (B * (z2 * B + y2) + x2) / B := by rw [heq']
    rw [Nat.mul_add_div hB, Nat.div_eq_of_lt hx1, Nat.add_zero] at hd
    rw [Nat.mul_add_div hB, Nat.div_eq_of_lt hx2, Nat.add_zero] at hd
    exact hd
  have hx : x1 = x2 := by
    have hm : (B * (z1 * B + y1) + x1) % B = (B * (z2 * B + y2) + x2) % B := by rw [heq']
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hx1] at hm
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hx2] at hm
    exact hm
  have hlxy' : B * z1 + y1 = B * z2 + y2 := by
    rw [Nat.mul_comm B z1, Nat.mul_comm B z2]
    exact hlxy
  have hz : z1 = z2 := by
    have hd : (B * z1 + y1) / B = (B * z2 + y2) / B := by rw [hlxy']
    rw [Nat.mul_add_div hB, Nat.div_eq_of_lt hy1, Nat.add_zero] at hd
    rw [Nat.mul_add_div hB, Nat.div_eq_of_lt hy2, Nat.add_zero] at hd
    exact hd
  have hy : y1 = y2 := by
    have hm : (B * z1 + y1) % B = (B * z2 + y2) % B := by rw [hlxy']
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hy1] at hm
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hy2] at hm
    exact hm
  exact ⟨hx, hy, hz⟩

/-- 7. Full `(block, offset)` injectivity for global voxel coordinates `(vx, vy, vz)`. -/
theorem tsdf_world_voxel_injective {B : Nat} (hB : 0 < B)
    (vx1 vy1 vz1 vx2 vy2 vz2 : Int)
    (hbx : tsdfBlockCoord vx1 B = tsdfBlockCoord vx2 B)
    (hby : tsdfBlockCoord vy1 B = tsdfBlockCoord vy2 B)
    (hbz : tsdfBlockCoord vz1 B = tsdfBlockCoord vz2 B)
    (hoff : tsdfVoxelOffset B
              (tsdfLocalCoord vx1 B).toNat
              (tsdfLocalCoord vy1 B).toNat
              (tsdfLocalCoord vz1 B).toNat =
            tsdfVoxelOffset B
              (tsdfLocalCoord vx2 B).toNat
              (tsdfLocalCoord vy2 B).toNat
              (tsdfLocalCoord vz2 B).toNat) :
    vx1 = vx2 ∧ vy1 = vy2 ∧ vz1 = vz2 := by
  have hBi : (0 : Int) < B := by omega
  obtain ⟨hx1_lo, hx1_hi⟩ := tsdf_local_bounds vx1 hBi
  obtain ⟨hx2_lo, hx2_hi⟩ := tsdf_local_bounds vx2 hBi
  obtain ⟨hy1_lo, hy1_hi⟩ := tsdf_local_bounds vy1 hBi
  obtain ⟨hy2_lo, hy2_hi⟩ := tsdf_local_bounds vy2 hBi
  obtain ⟨hz1_lo, hz1_hi⟩ := tsdf_local_bounds vz1 hBi
  obtain ⟨hz2_lo, hz2_hi⟩ := tsdf_local_bounds vz2 hBi
  obtain ⟨hlx, hly, hlz⟩ := tsdf_voxel_offset_injective hB
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) hoff
  have hdx1 := tsdf_block_decomp vx1 hBi
  have hdx2 := tsdf_block_decomp vx2 hBi
  have hdy1 := tsdf_block_decomp vy1 hBi
  have hdy2 := tsdf_block_decomp vy2 hBi
  have hdz1 := tsdf_block_decomp vz1 hBi
  have hdz2 := tsdf_block_decomp vz2 hBi
  rw [hbx] at hdx1
  rw [hby] at hdy1
  rw [hbz] at hdz1
  exact ⟨by omega, by omega, by omega⟩

end SlimCVProofs
