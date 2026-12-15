/-
SlimCVProofs.UsacSampling — Formalization of USAC / RANSAC parameter validity,
bounded iteration / adaptive trial cap, pairwise-distinct in-bounds subset
sampling (Uniform, PROSAC pool progression, coprime modular PRNG), and bounded
Wald SPRT termination in `src/usac.cpp`. Pure Lean 4 core (zero sorry).
-/

namespace SlimCVProofs

/-- Validated USAC solver parameters matching `usac_solve` guards in `src/usac.cpp`. -/
structure UsacParams where
  totalPoints : Nat
  minSamples : Nat
  maxIters : Nat
  thresholdNum : Nat
  thresholdDen : Nat
  confNum : Nat
  confDen : Nat

/-- Validity predicate for `UsacParams`:
    `1 ≤ minSamples ≤ totalPoints`, `1 ≤ maxIters`, `threshold > 0`, `confidence ∈ (0, 1)`. -/
def UsacParams.Valid (p : UsacParams) : Prop :=
  0 < p.minSamples ∧
  p.minSamples ≤ p.totalPoints ∧
  0 < p.maxIters ∧
  0 < p.thresholdNum ∧
  0 < p.thresholdDen ∧
  0 < p.confNum ∧
  p.confNum < p.confDen

/-- 1. Valid `UsacParams` enforces `max_iters ≥ 1`, `1 ≤ min_samples ≤ total_points`,
    positive threshold, and open unit interval confidence `0 < conf < 1`. -/
theorem usac_params_valid_bounds {p : UsacParams} (hv : p.Valid) :
    1 ≤ p.maxIters ∧ 1 ≤ p.minSamples ∧ p.minSamples ≤ p.totalPoints ∧
    0 < p.thresholdNum ∧ 0 < p.thresholdDen ∧ 0 < p.confNum ∧ p.confNum < p.confDen := by
  rcases hv with ⟨hms, hle, hmax, htn, htd, hcn, hcd⟩
  exact ⟨hmax, hms, hle, htn, htd, hcn, hcd⟩

/-- Adaptive RANSAC trial limit model matching `adaptive_trial_limit` in `src/usac.cpp`. -/
def adaptiveTrialLimit (inliers n m kEst maxIters : Nat) : Nat :=
  if inliers ≤ m ∨ n = 0 then maxIters
  else if n ≤ inliers then 1
  else min maxIters kEst

/-- Effective iteration bound matching `dynamic_max_iters` clamping in `usac_solve`. -/
def usacEffectiveMaxIters (n m minIters maxIters adaptiveK : Nat) : Nat :=
  if n = m then 1
  else min maxIters (max (min minIters maxIters) adaptiveK)

/-- 2. Adaptive trial count is always bounded in `[1, maxIters]` when `1 ≤ kEst` and `1 ≤ maxIters`. -/
theorem usac_adaptive_trial_bounds (inliers n m kEst maxIters : Nat)
    (hk : 1 ≤ kEst) (hmax : 1 ≤ maxIters) :
    1 ≤ adaptiveTrialLimit inliers n m kEst maxIters ∧
    adaptiveTrialLimit inliers n m kEst maxIters ≤ maxIters := by
  unfold adaptiveTrialLimit
  split
  · exact ⟨hmax, Nat.le_refl _⟩
  · split
    · exact ⟨Nat.le_refl 1, hmax⟩
    · omega

/-- Helper: `adaptiveTrialLimit` never exceeds `maxIters` for any `kEst`. -/
theorem usac_adaptive_trial_cap (inliers n m kEst maxIters : Nat) (hmax : 1 ≤ maxIters) :
    adaptiveTrialLimit inliers n m kEst maxIters ≤ maxIters := by
  unfold adaptiveTrialLimit
  split
  · exact Nat.le_refl _
  · split
    · exact hmax
    · exact Nat.min_le_left _ _

/-- 3. Effective USAC iteration bound stays within `[1, maxIters]`. -/
theorem usac_effective_iters_bounds (n m minIters maxIters adaptiveK : Nat)
    (hmin : 1 ≤ minIters) (hmax : 1 ≤ maxIters) :
    1 ≤ usacEffectiveMaxIters n m minIters maxIters adaptiveK ∧
    usacEffectiveMaxIters n m minIters maxIters adaptiveK ≤ maxIters := by
  unfold usacEffectiveMaxIters
  split
  · exact ⟨Nat.le_refl 1, hmax⟩
  · omega

/-- 4. Loop progress invariant: every executed iteration stays ≤ `maxIters`. -/
theorem usac_iter_step_bounded {iter dynamicMax maxIters : Nat}
    (hlt : iter < dynamicMax) (hcap : dynamicMax ≤ maxIters) :
    iter + 1 ≤ maxIters := by
  omega

/-- Subset sampling invariant: length ≤ `k`, pairwise distinct (`Nodup`), and all indices `< poolSize`. -/
def SampleInvariant (k poolSize : Nat) (s : List Nat) : Prop :=
  s.length ≤ k ∧ s.Nodup ∧ ∀ x ∈ s, x < poolSize

private theorem nodup_append_singleton {α : Type} {s : List α} {c : α}
    (hn : s.Nodup) (hc : c ∉ s) : (s ++ [c]).Nodup := by
  induction s with
  | nil => simp
  | cons a t ih =>
    simp only [List.cons_append, List.nodup_cons] at hn ⊢
    have hne : a ≠ c := by
      intro heq
      apply hc
      simp [heq]
    have hnt : c ∉ t := by
      intro hmem
      apply hc
      simp [hmem]
    refine ⟨?_, ih hn.2 hnt⟩
    intro hmem
    simp only [List.mem_append, List.mem_singleton] at hmem
    rcases hmem with ht | rfl
    · exact hn.1 ht
    · exact hne rfl

/-- 5. Appending a fresh in-bounds candidate preserves `SampleInvariant` (`length ≤ k`, `Nodup`, `< poolSize`). -/
theorem usac_sample_append_invariant {k poolSize : Nat} {s : List Nat} {c : Nat}
    (hinv : SampleInvariant k poolSize s) (hlen : s.length < k)
    (hc_lt : c < poolSize) (hc_fresh : c ∉ s) :
    SampleInvariant k poolSize (s ++ [c]) := by
  rcases hinv with ⟨hslen, hsnodup, hsbnd⟩
  refine ⟨?_, nodup_append_singleton hsnodup hc_fresh, ?_⟩
  · simp; omega
  · intro x hx
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hxs | rfl
    · exact hsbnd x hxs
    · exact hc_lt

/-- Initial PROSAC sample `[0, 1, ..., k - 1]` for `iter = 0`. -/
def prosacInitSample (k : Nat) : List Nat :=
  List.range k

/-- 6. Initial PROSAC sample has length `k`, pairwise distinct indices, all `< totalPoints`. -/
theorem usac_prosac_init_valid {k totalPoints : Nat} (hle : k ≤ totalPoints) :
    (prosacInitSample k).length = k ∧
    (prosacInitSample k).Nodup ∧
    ∀ x ∈ prosacInitSample k, x < totalPoints := by
  unfold prosacInitSample
  refine ⟨List.length_range, List.nodup_range, ?_⟩
  intro x hx
  have hlt : x < k := List.mem_range.mp hx
  omega

/-- PROSAC pool expansion step matching `ProsacSampler::draw` in `src/usac.cpp`. -/
def prosacPoolStep (n m iter horizon pool : Nat) : Nat :=
  let minPool := m + ((n - m) * min iter horizon) / horizon
  min n (max (pool + 1) minPool)

/-- 7. PROSAC pool size stays bounded in `[m, n]`. -/
theorem usac_prosac_pool_bounds {n m iter horizon pool : Nat}
    (_hhor : 0 < horizon) (hmn : m ≤ n) (hmp : m ≤ pool) (_hpn : pool ≤ n) :
    m ≤ prosacPoolStep n m iter horizon pool ∧ prosacPoolStep n m iter horizon pool ≤ n := by
  unfold prosacPoolStep
  dsimp only
  omega

/-- 8. PROSAC stratified sample (`draw_uniform_sample(pool - 1, m - 1)` ++ `[pool - 1]`)
    satisfies `length ≤ m`, pairwise distinctness, and `< n`. -/
theorem usac_prosac_draw_valid {n m pool : Nat} {s : List Nat}
    (hm : 1 ≤ m) (hpn : pool ≤ n) (hmp : m ≤ pool)
    (hinv : SampleInvariant (m - 1) (pool - 1) s) :
    SampleInvariant m n (s ++ [pool - 1]) := by
  rcases hinv with ⟨hslen, hsnodup, hsbnd⟩
  have hc_fresh : pool - 1 ∉ s := by
    intro hmem
    have hlt := hsbnd (pool - 1) hmem
    omega
  refine ⟨?_, nodup_append_singleton hsnodup hc_fresh, ?_⟩
  · simp; omega
  · intro x hx
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hxs | rfl
    · have hlt := hsbnd x hxs
      omega
    · omega

/-- Deterministic modular stride index `(i * stride) % n` for PRNG permutation sampling. -/
def modularIndex (n stride i : Nat) : Nat :=
  (i * stride) % n

private theorem nodup_map_of_inj {α β : Type} (f : α → β) :
    ∀ l : List α, l.Nodup → (∀ x ∈ l, ∀ y ∈ l, f x = f y → x = y) → (l.map f).Nodup
  | [], _, _ => List.nodup_nil
  | a :: t, hnd, hinj => by
    simp only [List.nodup_cons] at hnd
    simp only [List.map_cons, List.nodup_cons]
    refine ⟨?_, nodup_map_of_inj f t hnd.2 ?_⟩
    · intro hmem
      simp only [List.mem_map] at hmem
      rcases hmem with ⟨b, hbt, hfab⟩
      have heq : b = a := hinj b (by simp [hbt]) a (by simp) hfab
      subst heq
      exact hnd.1 hbt
    · intro x hx y hy hxy
      exact hinj x (by simp [hx]) y (by simp [hy]) hxy

private theorem mod_mul_coprime_inj {n stride i j : Nat}
    (hn : 0 < n) (hcop : Nat.Coprime stride n)
    (hi : i < n) (hj : j < n)
    (heq : (i * stride) % n = (j * stride) % n) : i = j := by
  suffices hle : ∀ a b : Nat, a ≤ b → a < n → b < n → (a * stride) % n = (b * stride) % n → a = b by
    rcases Nat.le_total i j with hij | hji
    · exact hle i j hij hi hj heq
    · exact (hle j i hji hj hi heq.symm).symm
  intro a b hab ha hb hmod
  have hsub_mul : (b - a) * stride = b * stride - a * stride := Nat.sub_mul b a stride
  have hdvd_diff : n ∣ (b - a) * stride := by
    rw [hsub_mul]
    have hq : b * stride = n * (b * stride / n) + (b * stride) % n := by
      rw [Nat.div_add_mod]
    have hp : a * stride = n * (a * stride / n) + (a * stride) % n := by
      rw [Nat.div_add_mod]
    have hsub_eq : b * stride - a * stride = n * (b * stride / n - a * stride / n) := by
      rw [Nat.mul_sub]
      omega
    rw [hsub_eq]
    exact Nat.dvd_mul_right n _
  have hdvd : n ∣ (b - a) := hcop.symm.dvd_of_dvd_mul_right hdvd_diff
  rcases hdvd with ⟨q, hq⟩
  cases q with
  | zero =>
    simp at hq
    omega
  | succ q' =>
    have hge : n ≤ b - a := by
      rw [hq, Nat.mul_succ]
      omega
    omega

/-- 9. Coprime modular stride produces pairwise distinct indices `< n` on `[0, k)` for `k ≤ n`. -/
theorem usac_modular_stride_distinct {n stride k : Nat}
    (hn : 0 < n) (hk : k ≤ n) (hcop : Nat.Coprime stride n) :
    let seq := (List.range k).map (modularIndex n stride)
    seq.length = k ∧ seq.Nodup ∧ ∀ x ∈ seq, x < n := by
  dsimp only
  refine ⟨by simp, ?_, ?_⟩
  · apply nodup_map_of_inj (modularIndex n stride) (List.range k) List.nodup_range
    intro i hi j hj heq
    have hin : i < n := Nat.lt_of_lt_of_le (List.mem_range.mp hi) hk
    have hjn : j < n := Nat.lt_of_lt_of_le (List.mem_range.mp hj) hk
    exact mod_mul_coprime_inj hn hcop hin hjn heq
  · intro x hx
    simp only [List.mem_map, List.mem_range] at hx
    rcases hx with ⟨i, _, rfl⟩
    exact Nat.mod_lt _ hn

/-- Bounded Wald SPRT evaluation loop matching `score_model` in `src/usac.cpp`. -/
def sprtChecked (minChecks threshold : Nat) (lrAt : Nat → Nat) : Nat → Nat → Nat → Nat
  | 0, tested, _ => tested
  | rem + 1, tested, lambda =>
    let tested' := tested + 1
    let lambda' := max 1 (lambda * lrAt tested)
    if lambda' > threshold ∧ tested' ≥ minChecks then tested'
    else sprtChecked minChecks threshold lrAt rem tested' lambda'

/-- 10. Wald SPRT evaluation count never exceeds `n` (terminates within `n` checks) and preserves positive likelihood. -/
theorem usac_sprt_terminates_bounded (minChecks threshold : Nat) (lrAt : Nat → Nat) :
    ∀ rem tested lambda : Nat,
      sprtChecked minChecks threshold lrAt rem tested lambda ≤ tested + rem
  | 0, tested, _ => by simp [sprtChecked]
  | rem + 1, tested, lambda => by
    unfold sprtChecked
    dsimp only
    split
    · omega
    · have ih := usac_sprt_terminates_bounded minChecks threshold lrAt rem (tested + 1)
        (max 1 (lambda * lrAt tested))
      omega

/-- 11. Clamped SPRT likelihood ratio `max 1 (lambda * lr)` stays strictly positive. -/
theorem usac_sprt_likelihood_pos (lambda lr : Nat) :
    0 < max 1 (lambda * lr) := by
  omega

end SlimCVProofs
