module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Tactic.Linarith

/-!
Sample entropy with a maximum norm tests every coordinate against the
same inclusive tolerance. The counter replaces each scalar comparison
with a test on the rank in the sorted target signal. These lemmas use
real values and natural counts. They do not model floating-point rounding,
shader scheduling or buffer transfers.
-/

@[expose] public section

namespace Nthwise.TemplateCounts

open Finset

/-- A downward-closed set in a finite order is an initial segment. -/
theorem initial_segment {n : ℕ} (p : Fin n → Prop) [DecidablePred p]
    (closed : ∀ i j, i ≤ j → p j → p i) (i : Fin n) :
    i.val < (univ.filter p).card ↔ p i := by
  constructor
  · intro h
    by_contra hp
    have sub : univ.filter p ⊆ Iio i := by
      intro j hj
      exact mem_Iio.mpr (lt_of_not_ge fun hle => hp (closed i j hle (mem_filter.mp hj).2))
    have bound := card_le_card sub
    rw [Fin.card_Iio] at bound
    exact (not_le_of_gt h) bound
  · intro hp
    have sub : Iic i ⊆ univ.filter p := by
      intro j hj
      exact mem_filter.mpr ⟨mem_univ _, closed j i (mem_Iic.mp hj) hp⟩
    have bound := card_le_card sub
    rw [Fin.card_Iic] at bound
    exact bound

/-- The two endpoints retain all ties, including at a zero radius.
Monotonicity allows repeated values in the sorted target signal. -/
theorem rank_window {n : ℕ} (y : Fin n → ℝ) (sorted : Monotone y)
    (x r : ℝ) (i : Fin n) :
    ((univ.filter fun j => r < x - y j).card ≤ i.val ∧
     i.val < (univ.filter fun j => y j - x ≤ r).card) ↔ |x - y i| ≤ r := by
  have lower := initial_segment (fun j => r < x - y j)
    (fun _ _ h h' => lt_of_lt_of_le h' (sub_le_sub_left (sorted h) _)) i
  have upper := initial_segment (fun j => y j - x ≤ r)
    (fun _ _ h h' => (sub_le_sub_right (sorted h) x).trans h') i
  rw [← not_lt, lower, not_lt, upper, abs_le]
  constructor <;> rintro ⟨h₁, h₂⟩ <;> constructor <;> linarith

/-- The unsigned subtraction in both counting kernels tests membership
in a half-open interval, including when the rank is below the lower bound. -/
theorem wrapped_interval (i lo hi : ℕ) (hi32 : hi < 4294967296)
    (i32 : i < 4294967296) (valid : lo ≤ hi) :
    ((i + 4294967296 - lo) % 4294967296 < hi - lo) ↔ (lo ≤ i ∧ i < hi) := by
  omega

/-- Each symmetric off-diagonal match contributes once in each direction.
The order can be any total order on template starts, including a tie-broken
order of the first observation. -/
theorem symmetric_pairs {α : Type} [Fintype α] [LinearOrder α]
    (hits : α → α → ℕ) (symm : ∀ i j, hits i j = hits j i) :
    (∑ i, ∑ j, if i ≠ j then hits i j else 0) =
      2 * ∑ i, ∑ j, if i < j then hits i j else 0 := by
  let half := fun i j => if i < j then hits i j else 0
  have pair (i j : α) : (if i ≠ j then hits i j else 0) = half i j + half j i := by
    rcases lt_trichotomy i j with h | h | h
    · simp [half, h, h.ne, not_lt_of_ge h.le]
    · subst j
      simp [half]
    · simp [half, h, h.ne', not_lt_of_ge h.le, symm i j]
  simp_rw [pair, sum_add_distrib]
  rw [show (∑ i, ∑ j, half j i) = ∑ i, ∑ j, half i j from sum_comm]
  exact (two_mul _).symm

/-- The absent result represents the infinite estimate when there are
no matches. Otherwise the logarithm uses the ratio of long to short counts. -/
noncomputable def estimate (short long : ℕ) : Option ℝ :=
  if short = 0 ∨ long = 0 then none
  else some (max 0 (-Real.log ((long : ℝ) / (short : ℝ))))

/-- Counting unordered instead of ordered pairs preserves the estimate,
including the zero-match cases. -/
theorem count_once (short long : ℕ) :
    estimate (2 * short) (2 * long) = estimate short long := by
  simp [estimate, mul_div_mul_left _ _ (two_ne_zero : (2 : ℝ) ≠ 0)]

end Nthwise.TemplateCounts
