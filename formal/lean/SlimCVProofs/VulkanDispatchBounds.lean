/-
SlimCVProofs.VulkanDispatchBounds — Formalization of Vulkan 1D compute dispatch
`(pixels + 255) / 256` group-count cover, empty/nonempty bounds, 2D 16x16 tile
cover, and workgroup packed boolean bitmask capacity (`groups * 8 * 4` bytes,
`bits ≥ 256 * groups ≥ pixels`, word/bit index bounds `p >> 5 < groups * 8`).
Pure Lean 4 core (zero external dependencies, zero sorry).
-/

namespace SlimCVProofs

/-- 1D Vulkan workgroup count `groups_1d = (n + 255) / 256` for workgroup size 256. -/
def vkGroups1D (n : Nat) : Nat :=
  (n + 255) / 256

/-- Packed bitmask 32-bit word count `groups_1d * 8` (8 words = 256 bits per workgroup). -/
def vkPackedMaskWords (n : Nat) : Nat :=
  vkGroups1D n * 8

/-- Packed bitmask byte size `groups_1d * 8 * 4`. -/
def vkPackedMaskBytes (n : Nat) : Nat :=
  vkGroups1D n * 8 * 4

/-- Total bit capacity of packed bitmask `packed_mask_bytes * 8`. -/
def vkPackedMaskBits (n : Nat) : Nat :=
  vkPackedMaskBytes n * 8

/-- 1. Empty dispatch requires 0 workgroups. -/
theorem vk_groups_empty : vkGroups1D 0 = 0 := by
  decide

/-- 2. Nonempty dispatch requires at least 1 workgroup. -/
theorem vk_groups_pos {n : Nat} (hn : 0 < n) : 0 < vkGroups1D n := by
  unfold vkGroups1D
  omega

/-- 3. Workgroup cover: `n ≤ groups * 256` (every pixel is within total thread count). -/
theorem vk_groups_cover (n : Nat) : n ≤ vkGroups1D n * 256 := by
  unfold vkGroups1D
  have h := Nat.div_add_mod (n + 255) 256
  have hmod : (n + 255) % 256 < 256 := Nat.mod_lt _ (by omega)
  omega

/-- 4. Tightness: `groups * 256 < n + 256` (at most 255 padding threads). -/
theorem vk_groups_tight (n : Nat) : vkGroups1D n * 256 < n + 256 := by
  unfold vkGroups1D
  have h := Nat.div_add_mod (n + 255) 256
  omega

/-- 5. Every pixel `p < n` is covered by a valid workgroup `g = p / 256 < vkGroups1D n`
    and local thread `lid = p % 256 < 256` with `g * 256 + lid = p`. -/
theorem vk_pixel_covered_by_valid_group {p n : Nat} (hp : p < n) :
    p / 256 < vkGroups1D n ∧ p % 256 < 256 ∧ (p / 256) * 256 + p % 256 = p := by
  have hcov := vk_groups_cover n
  have hdiv : (p / 256) * 256 + p % 256 = p := by
    have h := Nat.div_add_mod p 256
    omega
  have hmod : p % 256 < 256 := Nat.mod_lt p (by omega)
  refine ⟨?_, hmod, hdiv⟩
  omega

/-- 6. Every dispatched thread `(g, lid)` with `g < vkGroups1D n` and `lid < 256`
    has global ID `gid = g * 256 + lid < vkGroups1D n * 256`. -/
theorem vk_gid_in_range {n g lid : Nat} (hg : g < vkGroups1D n) (hlid : lid < 256) :
    g * 256 + lid < vkGroups1D n * 256 := by
  have hmul : (g + 1) * 256 ≤ vkGroups1D n * 256 := Nat.mul_le_mul_right 256 hg
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

/-- 7. Packed bitmask capacity: `vkPackedMaskBits n = 256 * vkGroups1D n ≥ n`. -/
theorem vk_packed_mask_bits_cover (n : Nat) :
    vkPackedMaskBits n = 256 * vkGroups1D n ∧ n ≤ vkPackedMaskBits n := by
  unfold vkPackedMaskBits vkPackedMaskBytes
  have hcov := vk_groups_cover n
  refine ⟨by omega, by omega⟩

/-- 8. Host unpack indexing safety (`words[i >> 5] >> (i & 31u)`):
    for every `p < n`, word index `p / 32 < vkPackedMaskWords n` and bit index `p % 32 < 32`. -/
theorem vk_packed_mask_word_in_bounds {p n : Nat} (hp : p < n) :
    p / 32 < vkPackedMaskWords n ∧ p % 32 < 32 := by
  unfold vkPackedMaskWords
  have hcov := vk_groups_cover n
  have hdiv : (p / 32) * 32 + p % 32 = p := by
    have h := Nat.div_add_mod p 32
    omega
  have hmod : p % 32 < 32 := Nat.mod_lt p (by omega)
  refine ⟨?_, hmod⟩
  omega

/-- 9. 2D 16x16 workgroup tile cover `n ≤ ((n + 15) / 16) * 16`. -/
theorem vk_tile16_cover (n : Nat) : n ≤ ((n + 15) / 16) * 16 := by
  have h := Nat.div_add_mod (n + 15) 16
  have hmod : (n + 15) % 16 < 16 := Nat.mod_lt _ (by omega)
  omega

end SlimCVProofs
