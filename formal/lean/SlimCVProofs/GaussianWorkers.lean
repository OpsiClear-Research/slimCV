import SlimCVProofs.PartitionOmp

/- src/image.cpp: `team` is the actual OpenMP team for contiguous runs, or
   the number of bands for a completed (non-replayed) dynamic schedule. -/
namespace SlimCVProofs

def gaussianAlign (r x : Nat) := if r = 4 then x - x % 2 else x

def gaussianCut (r rows x : Nat) := if x = rows then rows else gaussianAlign r x

def gaussianOwns (r rows team id y : Nat) : Prop :=
  gaussianCut r rows (partBegin rows team id) ≤ y ∧ y < gaussianCut r rows (partEnd rows team id)

/-- The actual `run` always rounds `from`, but never rounds the final `to`.
    Two rows per job suffice even for an odd, remainder-bearing pair cut. -/
theorem gaussian_worker_interval {rows team id : Nat} (r : Nat)
    (hrows : 2 * team ≤ rows) (hid : id < team) :
    gaussianCut r rows (partBegin rows team id) = gaussianAlign r (partBegin rows team id) ∧
    gaussianAlign r (partBegin rows team id) < gaussianCut r rows (partEnd rows team id) ∧
    gaussianCut r rows (partEnd rows team id) ≤ rows := by
  have ht : 0 < team := by omega
  have hblock : 2 ≤ rows / team := (Nat.le_div_iff_mul_le ht).2 hrows
  have hgap : partBegin rows team id + 2 ≤ partEnd rows team id := by
    unfold partEnd partLen
    omega
  have he := partEnd_le_length rows team id ht hid
  have hs : partBegin rows team id ≠ rows := by omega
  by_cases hp : r = 4 <;> by_cases hf : partEnd rows team id = rows <;>
    simp [gaussianCut, gaussianAlign, hs, hp, hf] <;> omega

theorem gaussian_worker_disjoint {i j : Nat} (r rows team : Nat) (hij : i < j) :
    gaussianCut r rows (partEnd rows team i) ≤ gaussianCut r rows (partBegin rows team j) := by
  have h := disjoint_partitions rows team hij
  by_cases hp : r = 4 <;> by_cases hi : partEnd rows team i = rows <;>
    by_cases hj : partBegin rows team j = rows <;>
      simp [gaussianCut, gaussianAlign, hp, hi, hj] <;> omega

private theorem gaussian_cover_prefix (r rows team y k : Nat)
    (hy : y < gaussianCut r rows (partBegin rows team k)) :
    ∃ i, i < k ∧ gaussianOwns r rows team i y := by
  induction k with
  | zero =>
    rw [partBegin_zero] at hy
    have hz : gaussianCut r rows 0 = 0 := by
      by_cases h : 0 = rows <;> simp [gaussianCut, gaussianAlign, h] <;> omega
    omega
  | succ k ih =>
    by_cases h : y < gaussianCut r rows (partBegin rows team k)
    · obtain ⟨i, hi, ho⟩ := ih h
      exact ⟨i, by omega, ho⟩
    · rw [partBegin_succ] at hy
      exact ⟨k, Nat.lt_succ_self k, by omega, hy⟩

/-- Every row, not just the sum of lengths, belongs to exactly one job. -/
theorem gaussian_worker_cover {rows team y : Nat} (r : Nat) (ht : 0 < team) (hy : y < rows) :
    ∃ i, i < team ∧ gaussianOwns r rows team i y ∧
      ∀ j, gaussianOwns r rows team j y → j = i := by
  have hend : y < gaussianCut r rows (partBegin rows team team) := by
    rw [partBegin_team rows team ht]
    simpa [gaussianCut] using hy
  obtain ⟨i, hi, ho⟩ := gaussian_cover_prefix r rows team y team hend
  refine ⟨i, hi, ho, ?_⟩
  intro j hj
  unfold gaussianOwns at ho hj
  by_cases hij : i < j
  · have h := gaussian_worker_disjoint r rows team hij; omega
  by_cases hji : j < i
  · have h := gaussian_worker_disjoint r rows team hji; omega
  omega

def gaussianBands (rows owners : Nat) := owners * (1 + (rows - 1) / (owners * 64))

theorem gaussian_band_count {rows owners : Nat} (h : 2 * 64 * owners ≤ rows) :
    owners ≤ gaussianBands rows owners ∧ 2 * gaussianBands rows owners ≤ rows := by
  have hd := Nat.div_add_mod (rows - 1) (owners * 64)
  rw [Nat.mul_assoc, Nat.mul_comm 64 ((rows - 1) / (owners * 64)), ← Nat.mul_assoc] at hd
  unfold gaussianBands
  rw [Nat.mul_add, Nat.mul_one]
  omega

/-- Each owner gets one initial band. Subsequent tickets are the distinct
    pre-increment values returned by the shared fetch_add counter. -/
inductive GaussianTicket where
  | reserved (id : Nat)
  | fetched (ticket : Nat)

def ticketBand (owners : Nat) : GaussianTicket → Nat
  | .reserved id => id
  | .fetched t => owners + t

def ticketValid (owners bands : Nat) : GaussianTicket → Prop
  | .reserved id => id < owners
  | .fetched t => owners + t < bands

theorem gaussian_wide_cover {rows owners y : Nat} (r : Nat) (ht : 1 < owners)
    (hrows : 2 * 64 * owners ≤ rows) (hy : y < rows) :
    let owns := fun t => ticketValid owners (gaussianBands rows owners) t ∧
      gaussianOwns r rows (gaussianBands rows owners) (ticketBand owners t) y
    ∃ t, owns t ∧ ∀ u, owns u → u = t := by
  have hc := gaussian_band_count hrows
  have hb : 0 < gaussianBands rows owners := by omega
  obtain ⟨i, hi, ho, hu⟩ := gaussian_worker_cover r hb hy
  dsimp only
  by_cases h : i < owners
  · refine ⟨.reserved i, ⟨h, ho⟩, ?_⟩
    rintro u ⟨_, hown⟩
    have he := hu _ hown
    cases u <;> simp [ticketBand] at he ⊢ <;> omega
  · have heq : owners + (i - owners) = i := by omega
    refine ⟨.fetched (i - owners), ?_, ?_⟩
    · simpa [ticketValid, ticketBand, heq] using And.intro hi ho
    · rintro u ⟨hv, hown⟩
      have he := hu _ hown
      cases u <;> simp [ticketBand, ticketValid] at he hv ⊢ <;> omega

end SlimCVProofs
