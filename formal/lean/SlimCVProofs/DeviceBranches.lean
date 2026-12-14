/- Structural ownership model for image fanout: program allocation and
   ImageChains.visit in pipeline.hpp, run_device in bind_pipeline.cpp,
   and the shared Storage destructor / buffer cache in pipeline_gpu.cpp. -/
namespace SlimCVProofs

/-- One decrement per reader. Repeated roots count separately in recount. -/
def branchRemaining (initial : Nat) : Nat → Nat
  | 0 => initial
  | n + 1 => branchRemaining initial n - 1

private theorem remaining_eq (initial n : Nat) : branchRemaining initial n = initial - n := by
  induction n with
  | zero => simp [branchRemaining]
  | succ n ih => rw [branchRemaining, ih]; omega

/-- A dependency cannot queue its slot for release while even one output
    is still to be published. The fixed input (slot 0) is never queued. -/
theorem branch_last_use {readers roots done slot : Nat} (hd : done ≤ readers) :
    branchRemaining (readers + roots) done = readers - done + roots ∧
    ((branchRemaining (readers + roots) done = 0 ∧ 1 ≤ slot) ↔
      done = readers ∧ roots = 0 ∧ slot ≠ 0) := by
  rw [remaining_eq]
  omega

/-- Collapsing a shared prefix replaces its one dependency by `steps`
    dependencies on the root, hence the planner's `+= steps - 1`. -/
theorem branch_prefix_rewrite {steps : Nat} (other : Nat) (hs : 2 ≤ steps) :
    branchRemaining (other + 1 + (steps - 1)) steps = other ∧
    ∀ i, i < steps → other < branchRemaining (other + 1 + (steps - 1)) i := by
  constructor
  · rw [remaining_eq]; omega
  · intro i hi; rw [remaining_eq]; omega

/-- Top of the allocator's free stack is the list head. Within one batch
    it can only shrink; if empty we allocate `fixed + peak_slots++`. -/
def branchClaims : Nat → Nat → List Nat → List Nat
  | 0, _, _ => []
  | n + 1, peak, [] => (peak + 1) :: branchClaims n (peak + 1) []
  | n + 1, peak, s :: rest => s :: branchClaims n peak rest

private theorem unclaimed {peak slot : Nat} {free : List Nat} (n : Nat)
    (hp : slot ≤ peak) (hf : slot ∉ free) : slot ∉ branchClaims n peak free := by
  induction n generalizing peak free with
  | zero => simp [branchClaims]
  | succ n ih =>
    cases free with
    | nil =>
      have ht := ih (peak := peak + 1) (free := []) (by omega) (by simp)
      simp [branchClaims, ht, show slot ≠ peak + 1 by omega]
    | cons s rest =>
      have hne : slot ≠ s := fun h => hf (List.mem_cons.mpr (Or.inl h))
      have hout : slot ∉ rest := fun h => hf (List.mem_cons.mpr (Or.inr h))
      have ht := ih hp hout
      simp [branchClaims, hne, ht]

/-- Releases collected while assigning this batch are pushed only at its
    end. A pending slot is unavailable to every step, even its last reader. -/
theorem branch_batch_barrier {peak slot : Nat} {free : List Nat} (pending : List Nat) (n : Nat)
    (hp : slot ≤ peak) (hf : slot ∉ free) :
    slot ∉ branchClaims n peak free ∧ (slot ∈ pending.reverse ++ free ↔ slot ∈ pending) := by
  exact ⟨unclaimed n hp hf, by simp [hf]⟩

theorem branch_batch_distinct {peak : Nat} {free : List Nat} (n : Nat)
    (hn : free.Nodup) (hb : ∀ s ∈ free, 0 < s ∧ s ≤ peak) :
    (branchClaims n peak free).Nodup := by
  induction n generalizing peak free with
  | zero => simp [branchClaims]
  | succ n ih =>
    cases free with
    | nil =>
      rw [branchClaims, List.nodup_cons]
      exact ⟨unclaimed n (Nat.le_refl _) (by simp), ih (by simp) (by simp)⟩
    | cons s rest =>
      rw [List.nodup_cons] at hn
      rw [branchClaims, List.nodup_cons]
      exact ⟨unclaimed n (hb s (by simp)).2 hn.1,
        ih hn.2 (fun x hx => hb x (by simp [hx]))⟩

private theorem claim_bounds {peak slot n : Nat} {free : List Nat}
    (hb : ∀ s ∈ free, 0 < s ∧ s ≤ peak) (hs : slot ∈ branchClaims n peak free) :
    0 < slot ∧ slot ≤ peak + (n - free.length) := by
  induction n generalizing peak free with
  | zero => simp [branchClaims] at hs
  | succ n ih =>
    cases free with
    | nil =>
      simp only [branchClaims, List.mem_cons] at hs
      simp only [List.length_nil]
      rcases hs with he | ht
      · omega
      · have h := ih (peak := peak + 1) (free := []) (by simp) ht
        simp only [List.length_nil] at h
        omega
    | cons s rest =>
      simp only [branchClaims, List.mem_cons] at hs
      simp only [List.length_cons]
      rcases hs with he | ht
      · have h := hb s (by simp); omega
      · have h := ih (peak := peak) (free := rest) (fun x hx => hb x (by simp [hx])) ht
        omega

/-- The final peak may include later batches. The prefix slot is outside
    the input and every destination, yet inside the `peak + 2` array.
    Its release follows every consumer, including the last one. -/
theorem branch_prefix_live {peak finalPeak steps slot done : Nat} {free : List Nat}
    (hb : ∀ s ∈ free, 0 < s ∧ s ≤ peak) (hs : slot ∈ branchClaims steps peak free)
    (hpeak : peak + (steps - free.length) ≤ finalPeak) (hd : done < steps) :
    0 < slot ∧ slot < finalPeak + 1 ∧ finalPeak + 1 < finalPeak + 2 ∧
    0 < branchRemaining steps done ∧ branchRemaining steps steps = 0 := by
  have h := claim_bounds hb hs
  rw [remaining_eq, remaining_eq]
  omega

/-- `aliases` counts handles remaining after dropping the current handle.
    Only the last one runs ~Storage. Unsafe allocations go to quarantine,
    oversized safe ones to free/deferred rather than the reuse cache. -/
inductive DeviceDisposition where
  | held | quarantine | reusable | dispose

def storageDrop (aliases capacity : Nat) (unsafeFlag : Bool) : DeviceDisposition :=
  if aliases ≠ 0 then .held
  else if unsafeFlag then .quarantine
  else if capacity ≤ 64 * 1024 * 1024 then .reusable else .dispose

theorem device_storage_retained {aliases : Nat} (capacity : Nat) (unsafeFlag : Bool)
    (ha : 0 < aliases) : storageDrop aliases capacity unsafeFlag = .held := by
  simp [storageDrop, show aliases ≠ 0 by omega]

/-- An empty chain copies an immutable DeviceImage. Even if the source
    slot is reset, any outstanding alias keeps the same Storage alive. -/
theorem device_alias_lifetime {copies released : Nat} (capacity : Nat) (unsafeFlag : Bool)
    (hr : released < 1 + copies) :
    storageDrop (branchRemaining (1 + copies) released) capacity unsafeFlag = .held := by
  apply device_storage_retained
  rw [remaining_eq]
  omega

def cacheFits (capacity required : Nat) : Prop :=
  required ≤ capacity ∧ capacity - required < required

theorem device_buffer_eligible (aliases capacity required : Nat) (unsafeFlag : Bool) :
    (storageDrop aliases capacity unsafeFlag = .reusable ∧ cacheFits capacity required) ↔
    aliases = 0 ∧ unsafeFlag = false ∧ capacity ≤ 64 * 1024 * 1024 ∧
    required ≤ capacity ∧ capacity < 2 * required := by
  cases unsafeFlag <;> by_cases ha : aliases = 0 <;> by_cases hc : capacity ≤ 64 * 1024 * 1024 <;>
    simp [storageDrop, cacheFits, ha, hc] <;> omega

/-- The selected best-fit cache entry is moved out under the mutex. -/
def takeBuffer (required : Nat) : Option Nat → Option Nat × Option Nat
  | none => (none, none)
  | some capacity =>
    if required ≤ capacity ∧ capacity - required < required then (some capacity, none)
    else (none, some capacity)

theorem device_cache_move {entry : Option Nat} {required capacity : Nat}
    (h : (takeBuffer required entry).1 = some capacity) :
    cacheFits capacity required ∧ (takeBuffer required entry).2 = none ∧
    (takeBuffer required (takeBuffer required entry).2).1 = none := by
  cases entry with
  | none => simp [takeBuffer] at h
  | some size =>
    by_cases hfit : required ≤ size ∧ size - required < required
    · have he : size = capacity := by simpa [takeBuffer, hfit] using h
      subst capacity
      simp [takeBuffer, cacheFits, hfit]
    · simp [takeBuffer, hfit] at h

/-- A failed stream drain marks both resident buffers unsafe. Whether or
    not aliases survive, neither can enter the reusable cache. -/
theorem device_failed_drain (sourceAliases destAliases sourceBytes destBytes : Nat) :
    storageDrop sourceAliases sourceBytes true ≠ .reusable ∧
    storageDrop destAliases destBytes true ≠ .reusable := by
  constructor <;> unfold storageDrop <;> split <;> simp

end SlimCVProofs
