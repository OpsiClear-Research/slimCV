/-
SlimCVProofs.MaxFlowGraph — Formalization of CSR reverse-edge involution,
residual capacity non-negativity and conservation, and bounded flow updates
in `src/maxflow.cpp`. Pure Lean 4 core (zero external dependencies, zero sorry).
-/

namespace SlimCVProofs

/-- Reverse-edge involution over arc indices `< m` with no self-loops. -/
def RevInvolution (m : Nat) (rev : Nat → Nat) : Prop :=
  ∀ e, e < m → rev e < m ∧ rev (rev e) = e ∧ rev e ≠ e

/-- Inserting an opposite arc pair `(pu, pv)` into a reverse-index map. -/
def pairRev (rev : Nat → Nat) (pu pv e : Nat) : Nat :=
  if e = pu then pv else if e = pv then pu else rev e

/-- Residual capacity update when pushing `b` along forward arc and reverse arc. -/
def pushResidual (capFwd capRev b : Int) : Int × Int :=
  (capFwd - b, capRev + b)

/-- Clamped residual capacity update matching `if (cap <= eps) cap = 0.0`. -/
def pushResidualClamped (capFwd capRev b eps : Int) : Int × Int :=
  let fwd' := if capFwd - b ≤ eps then 0 else capFwd - b
  (fwd', capRev + b)

/-- Residual push along a list of edges. -/
def augmentEdges (b : Int) : List (Int × Int) → List (Int × Int)
  | [] => []
  | (cf, cr) :: rest => pushResidual cf cr b :: augmentEdges b rest

/-- 1. Reverse-edge involution property: `rev (rev e) = e` and `rev e ≠ e`. -/
theorem maxflow_rev_involution {m : Nat} {rev : Nat → Nat}
    (hinv : RevInvolution m rev) {e : Nat} (he : e < m) :
    rev e < m ∧ rev (rev e) = e ∧ rev e ≠ e :=
  hinv e he

/-- 2. Adding a fresh opposite arc pair `(pu, pv)` (`pu ≠ pv`) preserves `RevInvolution`. -/
theorem maxflow_pair_preserves_involution {m m' : Nat} {rev : Nat → Nat} {pu pv : Nat}
    (hinv : RevInvolution m rev) (hne : pu ≠ pv)
    (hpu_new : m ≤ pu) (hpv_new : m ≤ pv)
    (hpu_lt : pu < m') (hpv_lt : pv < m')
    (hdom : ∀ e, e < m' → e < m ∨ e = pu ∨ e = pv) :
    RevInvolution m' (pairRev rev pu pv) := by
  intro e he
  rcases hdom e he with hold | rfl | rfl
  · obtain ⟨hrev_lt, hrev_inv, hrev_ne⟩ := hinv e hold
    have he_pu : e ≠ pu := by omega
    have he_pv : e ≠ pv := by omega
    have hr_pu : rev e ≠ pu := by omega
    have hr_pv : rev e ≠ pv := by omega
    have hlt' : rev e < m' := by omega
    refine ⟨?_, ?_, ?_⟩
    · simp [pairRev, he_pu, he_pv, hlt']
    · simp [pairRev, he_pu, he_pv, hr_pu, hr_pv, hrev_inv]
    · simp [pairRev, he_pu, he_pv, hrev_ne]
  · refine ⟨?_, ?_, ?_⟩
    · simp [pairRev, hpv_lt]
    · simp [pairRev, Ne.symm hne]
    · simp [pairRev]; omega
  · refine ⟨?_, ?_, ?_⟩
    · simp [pairRev, Ne.symm hne, hpu_lt]
    · simp [pairRev, Ne.symm hne]
    · simp [pairRev]; omega

/-- 3. Forward/reverse residual capacities remain non-negative under a valid push `0 ≤ b ≤ capFwd`. -/
theorem maxflow_residual_nonneg {capFwd capRev b : Int}
    (_hfwd : 0 ≤ capFwd) (hrev : 0 ≤ capRev) (hb0 : 0 ≤ b) (hb1 : b ≤ capFwd) :
    0 ≤ (pushResidual capFwd capRev b).1 ∧ 0 ≤ (pushResidual capFwd capRev b).2 := by
  unfold pushResidual
  omega

/-- 4. Total forward + reverse residual capacity is conserved by every augmentation push. -/
theorem maxflow_residual_conservation (capFwd capRev b : Int) :
    (pushResidual capFwd capRev b).1 + (pushResidual capFwd capRev b).2 = capFwd + capRev := by
  unfold pushResidual
  omega

/-- 5. Epsilon-clamped residual update keeps both capacities non-negative. -/
theorem maxflow_clamped_residual_nonneg {capFwd capRev b eps : Int}
    (_heps : 0 ≤ eps) (hrev : 0 ≤ capRev) (hb0 : 0 ≤ b) (hb1 : b ≤ capFwd) :
    0 ≤ (pushResidualClamped capFwd capRev b eps).1 ∧
    0 ≤ (pushResidualClamped capFwd capRev b eps).2 := by
  unfold pushResidualClamped
  dsimp only
  split <;> omega

/-- 6. Pushing `b` along a forward edge preserves `0 ≤ flow' ≤ cap` and residual invariants. -/
theorem maxflow_flow_bounds_forward {cap revOrig flow b : Int}
    (_hcap : 0 ≤ cap) (_hrev : 0 ≤ revOrig)
    (hf0 : 0 ≤ flow) (_hf1 : flow ≤ cap)
    (hb0 : 0 ≤ b) (hb1 : b ≤ cap - flow) :
    let flow' := flow + b
    let pair := pushResidual (cap - flow) (revOrig + flow) b
    0 ≤ flow' ∧ flow' ≤ cap ∧
    pair.1 = cap - flow' ∧ pair.2 = revOrig + flow' ∧
    pair.1 + pair.2 = cap + revOrig := by
  unfold pushResidual
  dsimp only
  omega

/-- 7. Pushing `b` along a reverse edge (reducing flow by `b ≤ flow`) preserves `0 ≤ flow' ≤ cap`. -/
theorem maxflow_flow_bounds_backward {cap flow b : Int}
    (_hcap : 0 ≤ cap)
    (_hf0 : 0 ≤ flow) (hf1 : flow ≤ cap)
    (hb0 : 0 ≤ b) (hb1 : b ≤ flow) :
    let flow' := flow - b
    let pair := pushResidual flow (cap - flow) b
    0 ≤ flow' ∧ flow' ≤ cap ∧
    pair.1 = flow' ∧ pair.2 = cap - flow' ∧
    pair.1 + pair.2 = cap := by
  unfold pushResidual
  dsimp only
  omega

/-- 8. Multi-edge path augmentation preserves residual non-negativity and sum conservation on every edge. -/
theorem maxflow_augment_path_invariant {b : Int} (hb0 : 0 ≤ b) :
    ∀ edges : List (Int × Int),
      (∀ p ∈ edges, 0 ≤ p.1 ∧ 0 ≤ p.2 ∧ b ≤ p.1) →
      (augmentEdges b edges).length = edges.length ∧
      (∀ p ∈ augmentEdges b edges, 0 ≤ p.1 ∧ 0 ≤ p.2) ∧
      (∀ p ∈ List.zip edges (augmentEdges b edges), p.2.1 + p.2.2 = p.1.1 + p.1.2)
  | [], _ => by simp [augmentEdges]
  | (cf, cr) :: rest, h => by
    have hhead : 0 ≤ cf ∧ 0 ≤ cr ∧ b ≤ cf := h (cf, cr) (by simp)
    have hrest : ∀ p ∈ rest, 0 ≤ p.1 ∧ 0 ≤ p.2 ∧ b ≤ p.1 := fun p hp => h p (by simp [hp])
    obtain ⟨hlen, hnonneg, hsum⟩ := maxflow_augment_path_invariant hb0 rest hrest
    refine ⟨by simp [augmentEdges, hlen], ?_, ?_⟩
    · intro p hp
      simp only [augmentEdges, List.mem_cons] at hp
      rcases hp with rfl | hp_rest
      · exact maxflow_residual_nonneg hhead.1 hhead.2.1 hb0 hhead.2.2
      · exact hnonneg p hp_rest
    · intro p hp
      simp only [augmentEdges, List.zip_cons_cons, List.mem_cons] at hp
      rcases hp with rfl | hp_rest
      · exact maxflow_residual_conservation cf cr b
      · exact hsum p hp_rest

/-- 9. Terminal excess/deficit conservation across source and sink roots during `augment`. -/
theorem maxflow_terminal_balance {trS trT b : Int}
    (_hs : 0 ≤ trS) (_ht : trT ≤ 0) (_hb0 : 0 ≤ b) (hbs : b ≤ trS) (hbt : b ≤ -trT) :
    0 ≤ trS - b ∧ trT + b ≤ 0 ∧ (trS - b) + (trT + b) = trS + trT := by
  omega

end SlimCVProofs
