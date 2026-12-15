/-
SlimCVProofs.ParabolicEnvelope — Formalization of the 1D parabolic lower-envelope
scan invariants and OpenMP scanline partition in `src/distance_transform.cpp`.
Pure Lean 4 core (zero external dependencies, zero sorry).
-/

namespace SlimCVProofs

/-- Strictly increasing list of parabola abscissae on the envelope stack. -/
def StrictMonoList : List Nat → Prop
  | [] => True
  | [_] => True
  | a :: b :: rest => a < b ∧ StrictMonoList (b :: rest)

/-- Every abscissa on the envelope stack is strictly less than `bound`. -/
def AllLt (bound : Nat) : List Nat → Prop
  | [] => True
  | x :: xs => x < bound ∧ AllLt bound xs

/-- Single step of the monotone query cursor along the lower envelope. -/
def stepQuerySite (site sites : Nat) (advance : Bool) : Nat :=
  if advance ∧ site + 1 < sites then site + 1 else site

/-- Bounded query loop advancing `site` while `site + 1 < sites`. -/
def queryAdvance (better : Nat → Bool) (sites : Nat) : Nat → Nat → Nat
  | 0, site => site
  | fuel + 1, site =>
    if site + 1 < sites && better site then
      queryAdvance better sites fuel (site + 1)
    else
      site

/-- Scanline element offset for `(block, lane)` at position `pos` along a line of length `L`. -/
def scanlineIndex (L stride block lane pos : Nat) : Nat :=
  block * (L * stride) + lane + pos * stride

private theorem strictMonoList_prefix : ∀ {xs ys : List Nat},
    StrictMonoList (xs ++ ys) → StrictMonoList xs
  | [], _, _ => trivial
  | [_], _, _ => trivial
  | a :: b :: rest, ys, h => by
    simp only [List.cons_append, StrictMonoList] at h
    exact ⟨h.1, strictMonoList_prefix (xs := b :: rest) (ys := ys) h.2⟩

private theorem allLt_prefix : ∀ {xs ys : List Nat} {bound : Nat},
    AllLt bound (xs ++ ys) → AllLt bound xs
  | [], _, _, _ => trivial
  | x :: xs, ys, bound, h => by
    simp only [List.cons_append, AllLt] at h
    exact ⟨h.1, allLt_prefix (xs := xs) (ys := ys) h.2⟩

private theorem strictMonoList_append_gt : ∀ {xs : List Nat} {pos : Nat},
    StrictMonoList xs → AllLt pos xs → StrictMonoList (xs ++ [pos])
  | [], _, _, _ => trivial
  | [a], pos, _, hlt => by
    simp only [AllLt] at hlt
    simp only [List.singleton_append, StrictMonoList]
    exact ⟨hlt.1, trivial⟩
  | a :: b :: rest, pos, hmono, hlt => by
    simp only [StrictMonoList] at hmono
    simp only [AllLt] at hlt
    simp only [List.cons_append, StrictMonoList]
    exact ⟨hmono.1, strictMonoList_append_gt (xs := b :: rest) hmono.2 hlt.2⟩

private theorem allLt_append_succ : ∀ {xs : List Nat} {pos : Nat},
    AllLt pos xs → AllLt (pos + 1) (xs ++ [pos])
  | [], pos, _ => ⟨Nat.lt_succ_self pos, trivial⟩
  | x :: xs, pos, hlt => by
    simp only [AllLt] at hlt
    simp only [List.cons_append, AllLt]
    exact ⟨by omega, allLt_append_succ hlt.2⟩

/-- 1. Popping `sites' ≤ sites ≤ pos` then pushing `pos` keeps `0 < sites' + 1 ≤ pos + 1 ≤ length`. -/
theorem envelope_stack_bounds {sites sites' pos length : Nat}
    (hpop : sites' ≤ sites) (hcur : sites ≤ pos) (hpos : pos < length) :
    0 < sites' + 1 ∧ sites' + 1 ≤ pos + 1 ∧ pos + 1 ≤ length := by
  omega

/-- 2. Popping any suffix from a strictly increasing stack below `pos` and appending `pos`
    preserves strict monotonicity, bounds all elements below `pos + 1`, and is non-empty. -/
theorem envelope_abscissae_strict_mono {xs xs' suffix : List Nat} {pos : Nat}
    (hmono : StrictMonoList xs) (hlt : AllLt pos xs) (hsuf : xs = xs' ++ suffix) :
    StrictMonoList (xs' ++ [pos]) ∧ AllLt (pos + 1) (xs' ++ [pos]) ∧ xs' ++ [pos] ≠ [] := by
  subst hsuf
  have hmono' := strictMonoList_prefix hmono
  have hlt' := allLt_prefix hlt
  refine ⟨strictMonoList_append_gt hmono' hlt', allLt_append_succ hlt', ?_⟩
  cases xs' <;> simp

/-- Single-step version: advancing `site` when `site + 1 < sites` preserves `0 ≤ site < sites`. -/
theorem envelope_query_step_in_bounds {site sites : Nat} (advance : Bool)
    (_hsites : 0 < sites) (hcur : site < sites) :
    0 ≤ stepQuerySite site sites advance ∧ stepQuerySite site sites advance < sites := by
  unfold stepQuerySite
  split <;> omega

private theorem queryAdvance_in_bounds (better : Nat → Bool) (sites : Nat) :
    ∀ (fuel site : Nat), site < sites →
      0 ≤ queryAdvance better sites fuel site ∧ queryAdvance better sites fuel site < sites
  | 0, site, hcur => ⟨Nat.zero_le _, hcur⟩
  | fuel + 1, site, hcur => by
    unfold queryAdvance
    by_cases hcond : (site + 1 < sites && better site) = true
    · simp only [hcond, ↓reduceIte]
      have hnext : site + 1 < sites := by
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
        exact hcond.1
      exact queryAdvance_in_bounds better sites fuel (site + 1) hnext
    · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
      exact ⟨Nat.zero_le _, hcur⟩

/-- 3. Advancing `site` from `0` while `site + 1 < sites` preserves `0 ≤ site < sites` whenever `0 < sites`. -/
theorem envelope_query_in_bounds (better : Nat → Bool) (fuel sites : Nat)
    (hsites : 0 < sites) :
    0 ≤ queryAdvance better sites fuel 0 ∧ queryAdvance better sites fuel 0 < sites :=
  queryAdvance_in_bounds better sites fuel 0 hsites

theorem scanline_index_injective {L stride block1 lane1 pos1 block2 lane2 pos2 : Nat}
    (hL : 0 < L) (hstride : 0 < stride)
    (hlane1 : lane1 < stride) (hlane2 : lane2 < stride)
    (hpos1 : pos1 < L) (hpos2 : pos2 < L)
    (heq : scanlineIndex L stride block1 lane1 pos1 = scanlineIndex L stride block2 lane2 pos2) :
    block1 = block2 ∧ lane1 = lane2 ∧ pos1 = pos2 := by
  unfold scanlineIndex at heq
  have hls : 0 < L * stride := Nat.mul_pos hL hstride
  have hoff1 : pos1 * stride + lane1 < L * stride := by
    have hmul : (pos1 + 1) * stride ≤ L * stride := Nat.mul_le_mul_right stride hpos1
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  have hoff2 : pos2 * stride + lane2 < L * stride := by
    have hmul : (pos2 + 1) * stride ≤ L * stride := Nat.mul_le_mul_right stride hpos2
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  have heq' : (L * stride) * block1 + (pos1 * stride + lane1) =
              (L * stride) * block2 + (pos2 * stride + lane2) := by
    rw [Nat.mul_comm (L * stride) block1, Nat.mul_comm (L * stride) block2]
    omega
  have hb : block1 = block2 := by
    have hd : ((L * stride) * block1 + (pos1 * stride + lane1)) / (L * stride) =
              ((L * stride) * block2 + (pos2 * stride + lane2)) / (L * stride) := by rw [heq']
    rw [Nat.mul_add_div hls, Nat.div_eq_of_lt hoff1, Nat.add_zero] at hd
    rw [Nat.mul_add_div hls, Nat.div_eq_of_lt hoff2, Nat.add_zero] at hd
    exact hd
  have hoff : pos1 * stride + lane1 = pos2 * stride + lane2 := by
    have hm : ((L * stride) * block1 + (pos1 * stride + lane1)) % (L * stride) =
              ((L * stride) * block2 + (pos2 * stride + lane2)) % (L * stride) := by rw [heq']
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hoff1] at hm
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hoff2] at hm
    exact hm
  have hoff' : stride * pos1 + lane1 = stride * pos2 + lane2 := by
    rw [Nat.mul_comm stride pos1, Nat.mul_comm stride pos2]
    exact hoff
  have hp : pos1 = pos2 := by
    have hd : (stride * pos1 + lane1) / stride = (stride * pos2 + lane2) / stride := by rw [hoff']
    rw [Nat.mul_add_div hstride, Nat.div_eq_of_lt hlane1, Nat.add_zero] at hd
    rw [Nat.mul_add_div hstride, Nat.div_eq_of_lt hlane2, Nat.add_zero] at hd
    exact hd
  have hl : lane1 = lane2 := by
    have hm : (stride * pos1 + lane1) % stride = (stride * pos2 + lane2) % stride := by rw [hoff']
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hlane1] at hm
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hlane2] at hm
    exact hm
  exact ⟨hb, hl, hp⟩

/-- 4. Distinct scanlines `(block1, lane1) ≠ (block2, lane2)` never collide on
    `block * (L * stride) + lane + pos * stride`. -/
theorem scanline_partition_disjoint {L stride block1 lane1 pos1 block2 lane2 pos2 : Nat}
    (hL : 0 < L) (hstride : 0 < stride)
    (hlane1 : lane1 < stride) (hlane2 : lane2 < stride)
    (hpos1 : pos1 < L) (hpos2 : pos2 < L)
    (hne : (block1, lane1) ≠ (block2, lane2)) :
    scanlineIndex L stride block1 lane1 pos1 ≠ scanlineIndex L stride block2 lane2 pos2 := by
  intro heq
  obtain ⟨hb, hl, _⟩ := scanline_index_injective hL hstride hlane1 hlane2 hpos1 hpos2 heq
  apply hne
  exact Prod.ext hb hl

end SlimCVProofs
