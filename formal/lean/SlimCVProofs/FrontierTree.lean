/-
SlimCVProofs.FrontierTree — Formalization of `TournamentTree` 8-ary indexing and block bounds (`src/graph_paths_frontier.hpp:158-183`).
-/

namespace SlimCVProofs

def firstLeafPow (k : Nat) : Nat := (8 ^ k - 1) / 7

def parentOf (child : Nat) : Nat := (child - 1) / 8

def blockIndex (idx : Nat) : Nat := (idx + 7) / 8

def laneIndex (idx : Nat) : Nat := (idx + 7) % 8

def blockCount (firstLeaf cap : Nat) : Nat := (firstLeaf + cap + 14) / 8

theorem pow8_sub_one_mod7 (k : Nat) : (8 ^ k - 1) % 7 = 0 := by
  induction k with
  | zero => decide
  | succ k ih =>
    have hpos : 1 ≤ 8 ^ k := Nat.one_le_pow k 8 (by decide)
    have hpow : 8 ^ (k + 1) = 8 ^ k * 8 := Nat.pow_succ 8 k
    rw [hpow]
    omega

theorem firstLeaf_constants :
    firstLeafPow 2 = 9 ∧ firstLeafPow 3 = 73 ∧ firstLeafPow 4 = 585 := by
  unfold firstLeafPow
  decide

theorem parentOf_lt {child : Nat} (hc : 0 < child) : parentOf child < child := by
  unfold parentOf
  omega

theorem parentOf_child (p j : Nat) (hj : j < 8) :
    parentOf (8 * p + 1 + j) = p := by
  unfold parentOf
  omega

theorem children_same_block (p j : Nat) (hj : j < 8) :
    blockIndex (8 * p + 1 + j) = p + 1 ∧ laneIndex (8 * p + 1 + j) = j := by
  unfold blockIndex laneIndex
  omega

theorem leaf_block_in_bounds {firstLeaf cap pos : Nat} (hpos : pos < cap) :
    blockIndex (firstLeaf + pos) < blockCount firstLeaf cap := by
  unfold blockIndex blockCount
  omega

theorem node_block_and_lane_in_bounds {firstLeaf cap idx : Nat}
    (hidx : idx < firstLeaf + cap) :
    blockIndex idx < blockCount firstLeaf cap ∧ laneIndex idx < 8 := by
  unfold blockIndex laneIndex blockCount
  omega

end SlimCVProofs
