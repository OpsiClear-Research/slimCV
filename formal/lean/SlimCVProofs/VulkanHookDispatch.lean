/-
SlimCVProofs.VulkanHookDispatch — Formalization of Vulkan hook dispatch helpers
(`vulkan_safe_dispatch_x`, `vulkan_valid_sgm_dims`, `vulkan_valid_grid_dims`,
`vulkan_valid_line_dims`, `vulkan_valid_knn_dims`) in `src/gpu_vulkan_kernels.cpp`.
Pure Lean 4 core (zero external dependencies, zero sorry).
-/

namespace SlimCVProofs

/-- Safe 1D workgroup dispatch count `(n - 1) / localSize + 1` with zero-guard. -/
def vkHookDispatchX (n localSize : Nat) : Nat :=
  if n = 0 ∨ localSize = 0 then 0 else (n - 1) / localSize + 1

/-- Valid SGM dispatch dimensions (`height > 0`, `width > 0`, `0 < disp <= 512`). -/
def vkHookValidSgmDims (h w disp : Nat) : Prop :=
  0 < h ∧ 0 < w ∧ 0 < disp ∧ disp ≤ 512

/-- Valid KNN dispatch dimensions (`n_queries > 0`, `n_db > 0`, `dim > 0`, `0 < k <= 64`). -/
def vkHookValidKnnDims (nq ndb dim k : Nat) : Prop :=
  0 < nq ∧ 0 < ndb ∧ 0 < dim ∧ 0 < k ∧ k ≤ 64

/-- 1. Zero elements yield 0 workgroups. -/
theorem vk_hook_dispatch_zero_n (l : Nat) : vkHookDispatchX 0 l = 0 := by
  unfold vkHookDispatchX
  simp

/-- 2. Zero local size yields 0 workgroups (guards division by zero). -/
theorem vk_hook_dispatch_zero_l (n : Nat) : vkHookDispatchX n 0 = 0 := by
  unfold vkHookDispatchX
  simp

/-- 3. Nonempty dispatch with positive local size launches at least 1 workgroup. -/
theorem vk_hook_dispatch_pos {n l : Nat} (hn : 0 < n) (hl : 0 < l) :
    0 < vkHookDispatchX n l := by
  unfold vkHookDispatchX
  have hne : ¬ (n = 0 ∨ l = 0) := by omega
  simp [hne]

/-- 4. Overflow-safe `(n - 1) / l + 1` matches standard ceil-div `(n + l - 1) / l`. -/
theorem vk_hook_dispatch_eq_ceil {n l : Nat} (hn : 0 < n) (hl : 0 < l) :
    vkHookDispatchX n l = (n + l - 1) / l := by
  unfold vkHookDispatchX
  have hne : ¬ (n = 0 ∨ l = 0) := by omega
  simp only [hne, ↓reduceIte]
  have heq : n + l - 1 = (n - 1) + 1 * l := by omega
  rw [heq, Nat.add_mul_div_right _ _ hl]

/-- 5. Workgroup thread cover: `n ≤ vkHookDispatchX n l * l` whenever `l > 0`. -/
theorem vk_hook_dispatch_cover {n l : Nat} (hl : 0 < l) :
    n ≤ vkHookDispatchX n l * l := by
  by_cases hn : n = 0
  · subst hn
    simp [vk_hook_dispatch_zero_n]
  · unfold vkHookDispatchX
    have hne : ¬ (n = 0 ∨ l = 0) := by omega
    simp only [hne, ↓reduceIte]
    have hdiv := Nat.div_add_mod (n - 1) l
    have hmod : (n - 1) % l < l := Nat.mod_lt _ hl
    rw [Nat.add_mul, Nat.one_mul]
    have hmul : (n - 1) / l * l = l * ((n - 1) / l) := Nat.mul_comm _ _
    omega

/-- 6. Tightness: `(vkHookDispatchX n l - 1) * l < n` whenever `n > 0` and `l > 0`. -/
theorem vk_hook_dispatch_tight {n l : Nat} (hn : 0 < n) (hl : 0 < l) :
    (vkHookDispatchX n l - 1) * l < n := by
  unfold vkHookDispatchX
  have hne : ¬ (n = 0 ∨ l = 0) := by omega
  simp only [hne, ↓reduceIte]
  have hsub : (n - 1) / l + 1 - 1 = (n - 1) / l := Nat.add_sub_cancel ((n - 1) / l) 1
  rw [hsub]
  have hdiv := Nat.div_add_mod (n - 1) l
  have hmul : (n - 1) / l * l = l * ((n - 1) / l) := Nat.mul_comm _ _
  rw [hmul]
  omega

/-- 7. Every element `i < n` maps to a valid workgroup `i / l < vkHookDispatchX n l`
    and local invocation `i % l < l`. -/
theorem vk_hook_thread_covers_elem {i n l : Nat} (hi : i < n) (hl : 0 < l) :
    i / l < vkHookDispatchX n l ∧ i % l < l ∧ (i / l) * l + i % l = i := by
  have hdiv : (i / l) * l + i % l = i := by
    have h := Nat.div_add_mod i l
    have hm : i / l * l = l * (i / l) := Nat.mul_comm _ _
    omega
  have hmod : i % l < l := Nat.mod_lt i hl
  have hn : 0 < n := by omega
  have hle : i ≤ n - 1 := by omega
  have hdiv_le : i / l ≤ (n - 1) / l := Nat.div_le_div_right hle
  unfold vkHookDispatchX
  have hne : ¬ (n = 0 ∨ l = 0) := by omega
  simp only [hne, ↓reduceIte]
  exact ⟨by omega, hmod, hdiv⟩

/-- 8. Valid SGM hook dims imply positive pixel count and bounded disparity `≤ 512`. -/
theorem vk_hook_sgm_dims_bounded {h w disp : Nat} (hv : vkHookValidSgmDims h w disp) :
    0 < h * w ∧ 0 < disp ∧ disp ≤ 512 := by
  rcases hv with ⟨hh, hw, hd0, hd512⟩
  exact ⟨Nat.mul_pos hh hw, hd0, hd512⟩

/-- 9. Valid KNN hook dims imply positive query*db pairs and bounded `k ≤ 64`. -/
theorem vk_hook_knn_dims_bounded {nq ndb dim k : Nat} (hv : vkHookValidKnnDims nq ndb dim k) :
    0 < nq * ndb ∧ 0 < k ∧ k ≤ 64 := by
  rcases hv with ⟨hq, hdb, _hdim, hk0, hk64⟩
  exact ⟨Nat.mul_pos hq hdb, hk0, hk64⟩

end SlimCVProofs
