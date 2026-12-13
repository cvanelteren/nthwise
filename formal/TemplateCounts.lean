module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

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

/-- Population variance from differences measured relative to an
arbitrary anchor. The counter keeps the numerator in these units until
the final comparison. -/
theorem centered_variance {ι : Type} (s : Finset ι) (x : ι → ℝ)
    (anchor mean : ℝ) (h : ∑ i ∈ s, x i = (s.card : ℝ) * mean) :
    (s.card : ℝ) * (∑ i ∈ s, (x i - anchor)^2) - (∑ i ∈ s, (x i - anchor))^2 =
      (s.card : ℝ) * ∑ i ∈ s, (x i - mean)^2 := by
  have expand (a : ℝ) : ∑ i ∈ s, (x i - a)^2 =
      (∑ i ∈ s, (x i)^2) - 2*a*(s.card * mean) + s.card*a^2 := by
    rw [← h, mul_sum, ← nsmul_eq_mul, ← sum_const, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [expand, expand, sum_sub_distrib, sum_const, nsmul_eq_mul, h]
  ring

/-- In a single signal a common translation cancels. Multiplying the
radius by the positive standard deviation preserves inclusive matches. -/
theorem standardize_distance (x y mean r : ℝ) {sd : ℝ} (h : 0 < sd) :
    |(x - mean)/sd - (y - mean)/sd| ≤ r ↔ |x - y| ≤ r * sd := by
  rw [← sub_div, sub_sub_sub_cancel_right, abs_div, abs_of_pos h, div_le_iff₀ h]

/-- If both templates share a positive denominator then comparing
their scaled numerators preserves equality at the boundary. -/
theorem common_denominator (x y r : ℝ) {a b d : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hd : 0 < d) :
    |x / (a*d) - y / (b*d)| ≤ r ↔ |b*x - a*y| ≤ r * (a*b*d) := by
  have eq : x/(a*d) - y/(b*d) = (b*x - a*y)/(a*b*d) := by
    field_simp
  have h := mul_pos (mul_pos ha hb) hd
  rw [eq, abs_div, abs_of_pos h, div_le_iff₀ h]

/-- Squaring with the sign retained is injective on the real line. -/
theorem signed_square_eq (x y : ℝ) : x * |x| = y * |y| ↔ x = y := by
  constructor
  · intro h
    have he : |x| = |y| := by
      apply (sq_eq_sq₀ (abs_nonneg x) (abs_nonneg y)).mp
      simpa only [abs_mul, abs_abs, sq] using congrArg abs h
    by_cases hy : y = 0
    · simpa [hy] using he
    · rw [he] at h
      exact mul_right_cancel₀ (abs_ne_zero.mpr hy) h
  · rintro rfl
    rfl

/-- Exact standardized equality can be decided by integer cross products
of variance numerators and signed squares, without taking any roots. -/
theorem standardized_key (x y : ℝ) {u v : ℝ} (hu : 0 < u) (hv : 0 < v) :
    x / Real.sqrt u = y / Real.sqrt v ↔ x * |x| * v = y * |y| * u := by
  have key (z w : ℝ) (hw : 0 < w) :
      z / Real.sqrt w * |z / Real.sqrt w| = z * |z| / w := by
    rw [abs_div, abs_of_nonneg (Real.sqrt_nonneg _), div_mul_div_comm,
      Real.mul_self_sqrt hw.le]
  rw [← signed_square_eq, key x u hu, key y v hv, div_eq_div_iff hu.ne' hv.ne']

/-- If distinct signed squares differ by more than 4br and both scores
are bounded in magnitude by b, unequal coordinates are over 2r apart. -/
theorem signed_square_gap {x y b r : ℝ} (hx : |x| ≤ b) (hy : |y| ≤ b)
    (h : 4 * b * r < abs (x * abs x - y * abs y)) : 2 * r < |x - y| := by
  have hb := (abs_nonneg x).trans hx
  have lower : abs (x * abs x - y * abs y) ≤ 2 * b * |x - y| := calc
    _ = abs (x * (abs x - abs y) + (x-y) * abs y) := by
      congr 1
      ring
    _ ≤ abs (x * (abs x - abs y)) + abs ((x-y) * abs y) := abs_add_le _ _
    _ ≤ b * |x - y| + |x - y| * b := by
      rw [abs_mul, abs_mul, abs_abs]
      exact add_le_add (mul_le_mul hx (abs_abs_sub_abs_le_abs_sub _ _) (abs_nonneg _) hb)
        (mul_le_mul_of_nonneg_left hy (abs_nonneg _))
    _ = _ := by ring
  by_contra! le
  have h' := mul_le_mul_of_nonneg_left le (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) hb)
  linarith

/-- For adjacent candidate radii r and s, a standardized norm is closer
to r exactly up to the squared midpoint. The two comparisons distinguish
whether a tie is assigned to the lower or the upper candidate. -/
theorem squared_endpoint {q v r s : ℝ} (hq : 0 ≤ q) (hv : 0 < v)
    (hr : 0 ≤ r) (hrs : r < s) :
    ((Real.sqrt (q / v) - r)^2 ≤ (Real.sqrt (q / v) - s)^2 ↔
      q ≤ ((r + s)/2)^2 * v) ∧
    ((Real.sqrt (q / v) - r)^2 < (Real.sqrt (q / v) - s)^2 ↔
      q < ((r + s)/2)^2 * v) := by
  let d := Real.sqrt (q / v)
  have hd : 0 ≤ d := Real.sqrt_nonneg _
  have hd2 : d^2 = q / v := Real.sq_sqrt (div_nonneg hq hv.le)
  have hm : 0 ≤ (r + s)/2 := by linarith
  have hpos : 0 < 2*(s-r) := by linarith
  have diff : (d-s)^2 - (d-r)^2 = 2*(s-r)*((r+s)/2-d) := by ring
  have closed := sq_le_sq₀ hd hm
  have strict := sq_lt_sq₀ hd hm
  rw [hd2, div_le_iff₀ hv] at closed
  rw [hd2, div_lt_iff₀ hv] at strict
  constructor
  · rw [closed, ← sub_nonneg, diff, mul_nonneg_iff_of_pos_left hpos, sub_nonneg]
  · rw [strict, ← sub_pos, diff, mul_pos_iff_of_pos_left hpos, sub_pos]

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
