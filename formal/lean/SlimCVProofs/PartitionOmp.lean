/-
SlimCVProofs.PartitionOmp — Formalization of partition_omp (src/execution.cpp:22-33).
Pure Lean 4 core (zero external dependencies, zero sorry).
-/

namespace SlimCVProofs

def partBegin (length team id : Nat) : Nat :=
  (length / team) * id + min id (length % team)

def partLen (length team id : Nat) : Nat :=
  length / team + (if id < length % team then 1 else 0)

def partEnd (length team id : Nat) : Nat :=
  partBegin length team id + partLen length team id

def sumPrefix (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => sumPrefix f k + f k

theorem partBegin_zero (length team : Nat) :
    partBegin length team 0 = 0 := by
  simp [partBegin]

theorem partBegin_succ (length team id : Nat) :
    partBegin length team (id + 1) = partEnd length team id := by
  simp only [partEnd, partBegin, partLen, Nat.mul_succ, Nat.min_def]
  by_cases h1 : id + 1 ≤ length % team <;> by_cases h2 : id < length % team <;> by_cases h3 : id ≤ length % team <;> simp [h1, h2, h3] <;> omega

theorem partBegin_le_partEnd (length team id : Nat) :
    partBegin length team id ≤ partEnd length team id := by
  unfold partEnd
  omega

theorem partBegin_mono (length team : Nat) {i j : Nat} (hij : i ≤ j) :
    partBegin length team i ≤ partBegin length team j := by
  unfold partBegin
  have hmul : (length / team) * i ≤ (length / team) * j := Nat.mul_le_mul_left _ hij
  omega

theorem disjoint_partitions (length team : Nat) {i j : Nat} (hij : i < j) :
    partEnd length team i ≤ partBegin length team j := by
  rw [← partBegin_succ]
  exact partBegin_mono length team (Nat.succ_le_of_lt hij)

theorem partBegin_team (length team : Nat) (hteam : 0 < team) :
    partBegin length team team = length := by
  unfold partBegin
  have hlt : length % team < team := Nat.mod_lt length hteam
  have hdiv : length % team + team * (length / team) = length := Nat.mod_add_div length team
  rw [Nat.min_eq_right (Nat.le_of_lt hlt)]
  rw [Nat.mul_comm]
  omega

theorem partEnd_last (length team : Nat) (hteam : 0 < team) :
    partEnd length team (team - 1) = length := by
  have hs : team - 1 + 1 = team := Nat.sub_add_cancel hteam
  rw [← partBegin_succ, hs]
  exact partBegin_team length team hteam

theorem partEnd_le_length (length team id : Nat) (hteam : 0 < team) (hid : id < team) :
    partEnd length team id ≤ length := by
  rw [← partBegin_succ]
  calc
    partBegin length team (id + 1) ≤ partBegin length team team :=
      partBegin_mono length team (Nat.succ_le_of_lt hid)
    _ = length := partBegin_team length team hteam

theorem sumPrefix_partLen (length team k : Nat) :
    sumPrefix (partLen length team) k = partBegin length team k := by
  induction k with
  | zero => simp [sumPrefix, partBegin_zero]
  | succ k ih =>
    simp only [sumPrefix, ih]
    exact (partBegin_succ length team k).symm

theorem sum_partLen_eq_length (length team : Nat) (hteam : 0 < team) :
    sumPrefix (partLen length team) team = length := by
  rw [sumPrefix_partLen]
  exact partBegin_team length team hteam

end SlimCVProofs
