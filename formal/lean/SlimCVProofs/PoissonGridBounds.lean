/-
SlimCVProofs.PoissonGridBounds — Formalization of Screened Poisson sparse 8^3 voxel
block indexing (`floor_div_bs`, `local_idx`, `get_sparse_voxel`), dense `grid_idx`
bounds `(z * g + y) * g + x < g^3`, and coarse-to-fine octree child/halo block
bounds in `src/vision3d_poisson.cpp`. Pure Lean 4 core (zero external dependencies, zero sorry).
-/

namespace SlimCVProofs

/-- Sparse block edge size `kBlockSize = 8`. -/
def poissonBlockSize : Nat := 8

/-- C++ `floor_div_bs(v)` using truncating integer division `Int.tdiv`:
    `(v >= 0) ? (v / 8) : ((v - 7) / 8)`. -/
def poissonFloorDiv8 (v : Int) : Int :=
  if 0 ≤ v then Int.tdiv v 8 else Int.tdiv (v - 7) 8

/-- Local voxel coordinate inside sparse `8 x 8 x 8` block: `v - bc * 8`. -/
def poissonLocalCoord (v : Int) : Int :=
  v - poissonFloorDiv8 v * 8

/-- Linear voxel index inside `SparseVoxelBlock`: `(lz * 8 + ly) * 8 + lx`. -/
def poissonLocalIdx (lx ly lz : Nat) : Nat :=
  (lz * 8 + ly) * 8 + lx

/-- Dense 3D grid index `grid_idx(x, y, z, g) = (z * g + y) * g + x`. -/
def poissonDenseGridIdx (x y z g : Nat) : Nat :=
  (z * g + y) * g + x

/-- 1. C++ `floor_div_bs(v)` equals Euclidean floor division `v / 8` for all `v : Int`. -/
theorem poisson_floor_div_eq_ediv (v : Int) :
    poissonFloorDiv8 v = v / 8 := by
  unfold poissonFloorDiv8
  split
  · next hv =>
    exact Int.tdiv_eq_ediv_of_nonneg hv
  · next hv =>
    have hneg : v < 0 := by omega
    have hsub : v - 7 ≤ 0 := by omega
    have htd : Int.tdiv (v - 7) 8 = -Int.tdiv (7 - v) 8 := by
      have h7 : -(7 - v) = v - 7 := by omega
      rw [← h7, Int.neg_tdiv]
    have hed : Int.tdiv (7 - v) 8 = (7 - v) / 8 :=
      Int.tdiv_eq_ediv_of_nonneg (by omega)
    have hmod := Int.mul_ediv_add_emod v 8
    have hm0 : 0 ≤ v % 8 := Int.emod_nonneg v (by omega)
    have hm8 : v % 8 < 8 := Int.emod_lt_of_pos v (by omega)
    have hpos_mod := Int.mul_ediv_add_emod (7 - v) 8
    have hp0 : 0 ≤ (7 - v) % 8 := Int.emod_nonneg (7 - v) (by omega)
    have hp8 : (7 - v) % 8 < 8 := Int.emod_lt_of_pos (7 - v) (by omega)
    omega

/-- 2. Global-to-block decomposition `v = bc * 8 + local`. -/
theorem poisson_block_local_decomp (v : Int) :
    v = poissonFloorDiv8 v * 8 + poissonLocalCoord v := by
  unfold poissonLocalCoord
  omega

/-- 3. Local coordinate bounds `0 ≤ local < 8` for every global integer coordinate `v`. -/
theorem poisson_local_bounds (v : Int) :
    0 ≤ poissonLocalCoord v ∧ poissonLocalCoord v < 8 := by
  unfold poissonLocalCoord
  rw [poisson_floor_div_eq_ediv]
  have h := Int.mul_ediv_add_emod v 8
  have hm0 : 0 ≤ v % 8 := Int.emod_nonneg v (by omega)
  have hm8 : v % 8 < 8 := Int.emod_lt_of_pos v (by omega)
  omega

/-- 4. Sparse block `local_idx(lx, ly, lz) < 512` (`kBlockSize^3`) when `lx, ly, lz < 8`. -/
theorem poisson_local_idx_lt {lx ly lz : Nat}
    (hx : lx < 8) (hy : ly < 8) (hz : lz < 8) :
    poissonLocalIdx lx ly lz < 512 := by
  unfold poissonLocalIdx
  omega

/-- 5. Injectivity of sparse block `local_idx` on `[0, 8)^3`. -/
theorem poisson_local_idx_injective {x1 y1 z1 x2 y2 z2 : Nat}
    (hx1 : x1 < 8) (hx2 : x2 < 8)
    (hy1 : y1 < 8) (hy2 : y2 < 8)
    (hz1 : z1 < 8) (hz2 : z2 < 8)
    (heq : poissonLocalIdx x1 y1 z1 = poissonLocalIdx x2 y2 z2) :
    x1 = x2 ∧ y1 = y2 ∧ z1 = z2 := by
  unfold poissonLocalIdx at heq
  have _ := hz1
  have _ := hz2
  omega

/-- 6. Full `(BlockCoord, local_idx)` injectivity for global `(vx, vy, vz)` voxel lookup. -/
theorem poisson_world_voxel_injective (vx1 vy1 vz1 vx2 vy2 vz2 : Int)
    (hbx : poissonFloorDiv8 vx1 = poissonFloorDiv8 vx2)
    (hby : poissonFloorDiv8 vy1 = poissonFloorDiv8 vy2)
    (hbz : poissonFloorDiv8 vz1 = poissonFloorDiv8 vz2)
    (hoff : poissonLocalIdx
              (poissonLocalCoord vx1).toNat
              (poissonLocalCoord vy1).toNat
              (poissonLocalCoord vz1).toNat =
            poissonLocalIdx
              (poissonLocalCoord vx2).toNat
              (poissonLocalCoord vy2).toNat
              (poissonLocalCoord vz2).toNat) :
    vx1 = vx2 ∧ vy1 = vy2 ∧ vz1 = vz2 := by
  obtain ⟨hx1_lo, hx1_hi⟩ := poisson_local_bounds vx1
  obtain ⟨hx2_lo, hx2_hi⟩ := poisson_local_bounds vx2
  obtain ⟨hy1_lo, hy1_hi⟩ := poisson_local_bounds vy1
  obtain ⟨hy2_lo, hy2_hi⟩ := poisson_local_bounds vy2
  obtain ⟨hz1_lo, hz1_hi⟩ := poisson_local_bounds vz1
  obtain ⟨hz2_lo, hz2_hi⟩ := poisson_local_bounds vz2
  have hloc := poisson_local_idx_injective
    (x1 := (poissonLocalCoord vx1).toNat) (x2 := (poissonLocalCoord vx2).toNat)
    (y1 := (poissonLocalCoord vy1).toNat) (y2 := (poissonLocalCoord vy2).toNat)
    (z1 := (poissonLocalCoord vz1).toNat) (z2 := (poissonLocalCoord vz2).toNat)
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) hoff
  have hx : poissonLocalCoord vx1 = poissonLocalCoord vx2 := by omega
  have hy : poissonLocalCoord vy1 = poissonLocalCoord vy2 := by omega
  have hz : poissonLocalCoord vz1 = poissonLocalCoord vz2 := by omega
  have dx1 := poisson_block_local_decomp vx1
  have dx2 := poisson_block_local_decomp vx2
  have dy1 := poisson_block_local_decomp vy1
  have dy2 := poisson_block_local_decomp vy2
  have dz1 := poisson_block_local_decomp vz1
  have dz2 := poisson_block_local_decomp vz2
  omega

/-- 7. Dense `grid_idx(x, y, z, g) < g * g * g` whenever `x, y, z < g`. -/
theorem poisson_dense_grid_idx_lt {x y z g : Nat}
    (hx : x < g) (hy : y < g) (hz : z < g) :
    poissonDenseGridIdx x y z g < g * g * g := by
  unfold poissonDenseGridIdx
  have hxy : z * g + y < g * g := by
    have hmul : (z + 1) * g ≤ g * g := Nat.mul_le_mul_right g hz
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  have hmul2 : (z * g + y + 1) * g ≤ (g * g) * g := Nat.mul_le_mul_right g hxy
  rw [Nat.add_mul, Nat.one_mul] at hmul2
  omega

/-- 8. Octree 2x2x2 coarse-to-fine child block coordinate `bc * 2 + d < maxBlk * 2`. -/
theorem poisson_octree_child_lt {bc maxBlk d : Nat}
    (hbc : bc < maxBlk) (hd : d < 2) :
    bc * 2 + d < maxBlk * 2 := by
  omega

end SlimCVProofs
