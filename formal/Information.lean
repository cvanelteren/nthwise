module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Algebra.BigOperators.Group.Finset.Powerset
public import Mathlib.Analysis.SpecificLimits.Normed
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
Identities used in nthwise. Natural logs are used throughout. Division by log 2
converts each linear identity to bits. These results concern real numbers.
-/
@[expose] public section

namespace Nthwise

open Finset Real

noncomputable section

section Finite

variable {Ω X Y Z : Type} [Fintype Ω] [Fintype X] [Fintype Y] [Fintype Z]
  [DecidableEq X] [DecidableEq Y] [DecidableEq Z]

/-- Probability of the fibre of a projected variable. -/
def mass (p : Ω → ℝ) (x : Ω → X) (a : X) : ℝ := ∑ w with x w = a, p w

def entropy (p : Ω → ℝ) (x : Ω → X) : ℝ :=
  ∑ a, mass p x a * (-log (mass p x a))

/-- The expected local value can be evaluated before or after grouping by state. -/
theorem regroup (p : Ω → ℝ) (x : Ω → X) (g : X → ℝ) :
    ∑ a, mass p x a * g a = ∑ w, p w * g (x w) := by
  unfold mass
  rw [← sum_fiberwise univ x (fun w => p w * g (x w))]
  refine sum_congr rfl fun a _ => ?_
  rw [sum_mul]
  exact sum_congr rfl fun w hw => by rw [(mem_filter.mp hw).2]

theorem entropy_local (p : Ω → ℝ) (x : Ω → X) :
    entropy p x = ∑ w, p w * (-log (mass p x (x w))) :=
  regroup p x (fun a => -log (mass p x a))

omit [Fintype X] in
/-- On a positive-weight sample every projection used in a ratio has positive mass. -/
theorem mass_pos {p : Ω → ℝ} (hp : ∀ w, 0 ≤ p w) (x : Ω → X)
    {w : Ω} (hw : 0 < p w) : 0 < mass p x (x w) :=
  lt_of_lt_of_le hw (single_le_sum (f := p) (fun u _ => hp u)
    (mem_filter.mpr ⟨mem_univ w, rfl⟩))

def pair (x : Ω → X) (y : Ω → Y) (w : Ω) := (x w, y w)

/-- Conditional surprisal averaged with the joint law, including zero cells. -/
theorem conditional {p : Ω → ℝ} (hp : ∀ w, 0 ≤ p w) (x : Ω → X) (y : Ω → Y) :
    (∑ w, p w * (-log (mass p (pair x y) (pair x y w) / mass p y (y w)))) =
      entropy p (pair x y) - entropy p y := by
  rw [entropy_local, entropy_local, ← sum_sub_distrib]
  refine sum_congr rfl fun w _ => ?_
  rcases (hp w).eq_or_lt with h | h
  · simp [← h]
  rw [log_div (mass_pos hp (pair x y) h).ne' (mass_pos hp y h).ne']
  ring

/-- KL of the joint against the product equals the entropy formula for MI. -/
theorem mutual_information {p : Ω → ℝ} (hp : ∀ w, 0 ≤ p w) (x : Ω → X) (y : Ω → Y) :
    (∑ w, p w * log (mass p (pair x y) (pair x y w) /
      (mass p x (x w) * mass p y (y w)))) =
      entropy p x + entropy p y - entropy p (pair x y) := by
  rw [entropy_local, entropy_local, entropy_local, ← sum_add_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun w _ => ?_
  rcases (hp w).eq_or_lt with h | h
  · simp [← h]
  have hx := (mass_pos hp x h).ne'
  have hy := (mass_pos hp y h).ne'
  rw [log_div (mass_pos hp (pair x y) h).ne' (mul_ne_zero hx hy), log_mul hx hy]
  ring

/-- The conditional likelihood ratio gives the four-entropy form of CMI. -/
theorem conditional_mutual {p : Ω → ℝ} (hp : ∀ w, 0 ≤ p w)
    (x : Ω → X) (y : Ω → Y) (z : Ω → Z) :
    (∑ w, p w * log ((mass p (pair (pair x y) z) (pair (pair x y) z w) * mass p z (z w)) /
      (mass p (pair x z) (pair x z w) * mass p (pair y z) (pair y z w)))) =
      entropy p (pair x z) + entropy p (pair y z) - entropy p z -
        entropy p (pair (pair x y) z) := by
  rw [entropy_local, entropy_local, entropy_local, entropy_local,
      ← sum_add_distrib, ← sum_sub_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun w _ => ?_
  rcases (hp w).eq_or_lt with h | h
  · simp [← h]
  have hx := (mass_pos hp (pair x z) h).ne'
  have hy := (mass_pos hp (pair y z) h).ne'
  have hz := (mass_pos hp z h).ne'
  have ht := (mass_pos hp (pair (pair x y) z) h).ne'
  rw [log_div (mul_ne_zero ht hz) (mul_ne_zero hx hy), log_mul ht hz, log_mul hx hy]
  ring

end Finite

section HigherOrder

variable {ι : Type} [DecidableEq ι]

/-- H is an arbitrary set function. This covers entropy, local surprisal and rates. -/
def tc (H : Finset ι → ℝ) (s : Finset ι) := (∑ i ∈ s, H {i}) - H s

def dtc (H : Finset ι → ℝ) (s : Finset ι) := H s - ∑ i ∈ s, (H s - H (s.erase i))

def delta (H : Finset ι → ℝ) (s : Finset ι) (k : ℝ) :=
  (s.card - k) * tc H s - ∑ i ∈ s, tc H (s.erase i)

/-- The leave-one-out optimization is valid for any finite number of variables. -/
theorem delta_eq (H : Finset ι → ℝ) (s : Finset ι) (k : ℝ) :
    delta H s k = dtc H s + (1 - k) * tc H s := by
  have residual : (∑ i ∈ s, tc H (s.erase i)) =
      ∑ i ∈ s, (tc H s - H {i} + (H s - H (s.erase i))) := by
    refine sum_congr rfl fun i hi => ?_
    unfold tc
    rw [← sum_erase_add s (fun j => H {j}) hi]
    ring
  unfold delta dtc
  rw [residual, sum_add_distrib, sum_sub_distrib, sum_const, nsmul_eq_mul]
  unfold tc
  ring

theorem delta_specializations (H : Finset ι → ℝ) (s : Finset ι) :
    delta H s 1 = dtc H s ∧ delta H s 0 = tc H s + dtc H s ∧
    -delta H s 2 = tc H s - dtc H s := by
  simp only [delta_eq]
  constructor
  · ring
  constructor <;> ring

/-- For two or more variables all singleton terms cancel. With H ∅ = 0 the
empty set contributes zero to both sums. This gives the Gaussian evaluation
in terms of total correlations, even for arbitrarily small dependences. -/
theorem co_information_tc (H : Finset ι → ℝ) (s : Finset ι) (hs : 1 < s.card) :
    (∑ u ∈ s.powerset, (-1 : ℝ) ^ (u.card + 1) * H u) =
      ∑ u ∈ s.powerset, (-1 : ℝ) ^ u.card * tc H u := by
  obtain ⟨a, ha, b, hb, hab⟩ := one_lt_card.mp hs
  have hb' : b ∈ s.erase a := mem_erase.mpr ⟨hab.symm, hb⟩
  have cancel : (∑ u ∈ (s.erase a).powerset, (-1 : ℝ) ^ u.card * H {a}) = 0 := by
    rw [← insert_erase hb', sum_powerset_insert (notMem_erase _ _), ← sum_add_distrib]
    refine sum_eq_zero fun u hu => ?_
    rw [card_insert_of_notMem (notMem_mono (mem_powerset.mp hu) (notMem_erase _ _)),
      pow_succ]
    ring
  apply sub_eq_zero.mp
  rw [← sum_sub_distrib, ← insert_erase ha, sum_powerset_insert (notMem_erase _ _),
    ← sum_add_distrib, ← cancel]
  refine sum_congr rfl fun u hu => ?_
  have hau : a ∉ u := notMem_mono (mem_powerset.mp hu) (notMem_erase _ _)
  unfold tc
  rw [sum_insert hau, card_insert_of_notMem hau]
  simp only [pow_succ]
  ring

/-- Contribution for one subset in the TC definition of TSE complexity. -/
def tseGap (H : Finset ι → ℝ) (s u : Finset ι) :=
  (u.card : ℝ) / (s.card : ℝ) * tc H s - tc H u

/-- Complementary TC deficits add to the mutual information across the cut. -/
theorem tse_cut (H : Finset ι → ℝ) {s u : Finset ι} (hs : s.Nonempty) (hu : u ⊆ s) :
    tseGap H s u + tseGap H s (s \ u) = H u + H (s \ u) - H s := by
  have hc : ((s \ u).card : ℝ) + u.card = s.card := by
    exact_mod_cast card_sdiff_add_card_eq_card hu
  have hn : (s.card : ℝ) ≠ 0 := by exact_mod_cast (card_pos.mpr hs).ne'
  unfold tseGap
  rw [sub_add_sub_comm, ← add_mul, ← add_div, add_comm _ (_ : ℝ), hc, div_self hn, one_mul]
  have hsum := sum_sdiff (f := fun i => H {i}) hu
  unfold tc
  linarith

/-- Weighting the k-subsets by 1/choose(n,k) is complement-symmetric.
The identity holds for any such weights and any paired family of cuts. -/
theorem tse_average {A : Type} [Fintype A] (H : Finset ι → ℝ) {s : Finset ι}
    (hs : s.Nonempty) (u : A → Finset ι) (hu : ∀ a, u a ⊆ s)
    (flip : Equiv.Perm A) (hf : ∀ a, u (flip a) = s \ u a)
    (weight : A → ℝ) (hw : ∀ a, weight (flip a) = weight a) :
    (∑ a, weight a * tseGap H s (u a)) =
      (∑ a, weight a * (H (u a) + H (s \ u a) - H s)) / 2 := by
  let g (a : A) := weight a * tseGap H s (u a)
  have hperm := Fintype.sum_equiv flip (fun a => g (flip a)) g (fun _ => rfl)
  have hcut : (∑ a, weight a * (H (u a) + H (s \ u a) - H s)) =
      ∑ a, (g a + g (flip a)) := by
    refine sum_congr rfl fun a _ => ?_
    unfold g
    rw [hw, hf, ← mul_add, tse_cut H hs (hu a)]
  rw [hcut, sum_add_distrib, hperm]
  unfold g
  ring

omit [DecidableEq ι] in
/-- The change of TC gives the entropy drop under fixed singleton marginals. -/
theorem connected_tc (P Q : Finset ι → ℝ) (s : Finset ι)
    (same : ∀ i ∈ s, P {i} = Q {i}) :
    tc P s - tc Q s = Q s - P s := by
  unfold tc
  rw [sum_congr rfl same]
  ring

/-- Under a product law the local score of a subset given its complement
is a sum of univariate scores. No probability product needs to be stored. -/
theorem product_conditional (p : ι → ℝ) (s u : Finset ι) (hu : u ⊆ s)
    (pos : ∀ i ∈ s, 0 < p i) :
    -log ((∏ i ∈ s, p i) / ∏ i ∈ s \ u, p i) = ∑ i ∈ u, -log (p i) := by
  have nz : ∏ i ∈ s \ u, p i ≠ 0 :=
    (prod_pos fun i hi => pos i (mem_sdiff.mp hi).1).ne'
  rw [← prod_sdiff (f := p) hu, mul_div_cancel_left₀ _ nz,
    Real.log_prod (fun i hi => (pos i (hu hi)).ne'), sum_neg_distrib]

/-- Consecutive maximum-entropy gaps reconstruct the full dependence. -/
theorem connected_sum (H : ℕ → ℝ) (n : ℕ) :
    (∑ i ∈ range n, (H (i+1) - H (i+2))) = H 1 - H (n+1) := by
  simpa only [neg_sub_neg, Nat.add_assoc] using sum_range_sub (fun i => -H (i+1)) n

/-- Successive cumulative orders used for the entropy, KL, TC and MI spectra. -/
theorem spectrum_sum (A : ℕ → ℝ) (n : ℕ) (h : A 0 = 0) :
    (∑ i ∈ range n, (A (i+1) - A i)) = A n := by
  rw [sum_range_sub, h, sub_zero]

/-- PID reconstruction and the normalized conditional MI numerator in ePID. -/
theorem two_source (a b joint r : ℝ) :
    let ua := a - r
    let ub := b - r
    let syn := joint - a - b + r
    r + ua = a ∧ r + ub = b ∧ r + ua + ub + syn = joint ∧ ua + syn = joint - b := by
  dsimp
  constructor
  · ring
  constructor
  · ring
  constructor <;> ring

end HigherOrder

section Divergence

variable {Ω : Type} [Fintype Ω]

/-- Contribution in nats after removing the zero-sum first-order term. -/
def klCell (p q : ℝ) := p * log (p / q) - p + q

theorem klCell_nonneg {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q)
    (hs : 0 < p → 0 < q) : 0 ≤ klCell p q := by
  unfold klCell
  rcases hp.eq_or_lt with h | h
  · simp [← h, hq]
  have hl := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos (hs h) h)) hp
  rw [mul_sub, mul_div_cancel₀ _ h.ne', log_div (hs h).ne' h.ne'] at hl
  rw [log_div h.ne' (hs h).ne']
  linarith

/-- Polynomial used in the small-difference branch of kl_cell, with
x = (p-q)/q. Coefficients here are exact rationals in the real numbers. -/
def klSeries (x : ℝ) :=
  x^2 * (1/2 + x * (-1/6 + x * (1/12 + x * (-1/20 + x/30))))

/-- Real truncation error at the cutoff used in the implementation.
This does not include rounding in floating-point operations. -/
theorem kl_series_bound {q x : ℝ} (pos : 0 < q) (h : |x| ≤ 1/1000) :
    |klCell (q * (1+x)) q - q * klSeries x| ≤ q * (|x|^7 / 40) := by
  let e := (∑ i ∈ range 7, (-x) ^ (i + 1) / ((i : ℝ) + 1)) + log (1+x)
  have hl := Real.abs_log_sub_add_sum_range_le (x := -x) (by rw [abs_neg]; linarith) 7
  have he : |e| ≤ |x|^8 / (1 - |x|) := by
    simpa only [e, abs_neg, sub_neg_eq_add] using hl
  have h7 : 0 ≤ |x|^7 := pow_nonneg (abs_nonneg x) _
  have h8 : |x|^8 ≤ |x|^7 * (1/1000) := by
    rw [pow_succ]
    exact mul_le_mul_of_nonneg_left h h7
  have he' : |e| ≤ |x|^7 / 999 := by
    refine he.trans ((div_le_iff₀ (by linarith : 0 < 1 - |x|)).mpr ?_)
    rw [pow_succ] at h8 ⊢
    linarith
  have he'' : |(1+x)*e| ≤ (1001/1000) * (|x|^7/999) := by
    rw [abs_mul]
    apply mul_le_mul _ he' (abs_nonneg _) (by norm_num)
    exact (abs_add_le 1 x).trans (by rw [abs_one]; linarith)
  have decomp : klCell (q*(1+x)) q - q * klSeries x =
      q * ((1+x)*e - x^7/42 + x^8/7) := by
    unfold klCell klSeries e
    rw [mul_div_cancel_left₀ _ pos.ne']
    norm_num [Finset.sum_range_succ]
    ring
  rw [decomp, abs_mul, abs_of_pos pos]
  apply mul_le_mul_of_nonneg_left _ pos.le
  refine (abs_add_le _ _).trans ?_
  refine (add_le_add_left (abs_sub _ _) _).trans ?_
  rw [abs_div, abs_div, abs_pow, abs_pow, abs_of_pos (by norm_num : (0:ℝ) < 42),
    abs_of_pos (by norm_num : (0:ℝ) < 7)]
  linarith

/-- Normalization cancels the affine correction on the full grid. -/
theorem shifted_kl (p q : Ω → ℝ) (np : ∑ w, p w = 1) (nq : ∑ w, q w = 1) :
    ∑ w, klCell (p w) (q w) = ∑ w, p w * log (p w / q w) := by
  unfold klCell
  rw [sum_add_distrib, sum_sub_distrib, np, nq, sub_add_cancel]

/-- When a grid is sparse, its omitted q mass is exactly the required
correction, computable using just the represented cells of p. -/
theorem sparse_kl [DecidableEq Ω] (p q : Ω → ℝ) (s : Finset Ω)
    (complete : ∀ w ∉ s, p w = 0)
    (np : ∑ w, p w = 1) (nq : ∑ w, q w = 1) :
    (∑ w ∈ s, (p w - q w)) = (∑ w ∈ univ \ s, q w) ∧
    (∑ w ∈ s, klCell (p w) (q w)) + (∑ w ∈ s, (p w - q w)) =
      ∑ w, p w * log (p w / q w) := by
  have mass : ∑ w ∈ s, p w = 1 := (sum_subset (subset_univ s)
    (fun w _ hw => complete w hw)).trans np
  constructor
  · rw [sum_sub_distrib, mass, ← nq, ← sum_sdiff_eq_sub (subset_univ s)]
  · rw [← sum_add_distrib]
    refine Eq.trans ?_ (sum_subset (subset_univ s) (f := fun w => p w * log (p w / q w))
      (fun w _ hw => by simp [complete w hw]))
    exact sum_congr rfl fun w _ => by unfold klCell; ring

/-- Each omitted row has a first absent prefix. Summing probabilities
of these disjoint events gives the missing product mass without expanding
the entire grid. The identity works under any law on complete rows. -/
theorem first_absent [DecidableEq Ω] (q : Ω → ℝ)
    (present : ℕ → Finset Ω) (base : present 0 = univ)
    (nested : ∀ i, present (i+1) ⊆ present i) (n : ℕ) :
    (∑ w ∈ univ \ present n, q w) =
      ∑ i ∈ range n, ∑ w ∈ present i \ present (i+1), q w := by
  have step (i : ℕ) : (∑ w ∈ present i \ present (i+1), q w) =
      (∑ w ∈ present i, q w) - ∑ w ∈ present (i+1), q w :=
    sum_sdiff_eq_sub (nested i)
  rw [sum_sdiff_eq_sub (subset_univ _)]
  simp_rw [step]
  symm
  simpa only [neg_sub_neg, base] using
    sum_range_sub (fun i => -(∑ w ∈ present i, q w)) n

/-- In the missing-prefix calculation, take the k heaviest symbols
when k symbols have been seen. The discarded part of the tail cannot
exceed the omitted part of the head, avoiding subtraction from one. -/
theorem missing_split [DecidableEq Ω] (q : Ω → ℝ) (head seen : Finset Ω)
    (k : seen.card = head.card)
    (heavy : ∀ i ∈ head, ∀ j ∉ head, q j ≤ q i) :
    (∑ w ∈ univ \ seen, q w) =
      ((∑ w ∈ head \ seen, q w) - ∑ w ∈ seen \ head, q w) +
        ∑ w ∈ univ \ head, q w ∧
      (∑ w ∈ seen \ head, q w) ≤ ∑ w ∈ head \ seen, q w := by
  have same : (seen \ head).card = (head \ seen).card := by
    rw [card_sdiff, card_sdiff, k, inter_comm]
  constructor
  · rw [sum_sdiff_eq_sub (subset_univ _), sum_sdiff_eq_sub (subset_univ _),
      ← sdiff_inter_self_left head seen, ← sdiff_inter_self_right seen head,
      sum_sdiff_eq_sub inter_subset_left, sum_sdiff_eq_sub inter_subset_right]
    ring
  by_cases h : (seen \ head).Nonempty
  · obtain ⟨j, hj, hj'⟩ := exists_max_image (seen \ head) q h
    calc
      _ ≤ ∑ _w ∈ seen \ head, q j := sum_le_sum hj'
      _ = ∑ _w ∈ head \ seen, q j := by simp only [sum_const, same]
      _ ≤ _ := sum_le_sum fun i hi =>
        heavy i (mem_sdiff.mp hi).1 j (mem_sdiff.mp hj).2
  have he := not_nonempty_iff_eq_empty.mp h
  have hf := card_eq_zero.mp (same.symm.trans (card_eq_zero.mpr he))
  simp [he, hf]

/-- Gibbs inequality on the support domain accepted by finite KL. -/
theorem kl_nonneg (p q : Ω → ℝ)
    (hp : ∀ w, 0 ≤ p w) (hq : ∀ w, 0 ≤ q w)
    (hs : ∀ w, 0 < p w → 0 < q w)
    (np : ∑ w, p w = 1) (nq : ∑ w, q w = 1) :
    0 ≤ ∑ w, p w * log (p w / q w) := by
  rw [← shifted_kl p q np nq]
  exact sum_nonneg fun w _ => klCell_nonneg (hp w) (hq w) (hs w)

end Divergence

section Bounds

variable {Ω X Y Z : Type} [Fintype Ω] [Fintype X] [Fintype Y] [Fintype Z]
  [DecidableEq X] [DecidableEq Y] [DecidableEq Z] {p : Ω → ℝ}

omit [Fintype X] in
theorem mass_nonneg (hp : ∀ w, 0 ≤ p w) (x : Ω → X) (a : X) :
    0 ≤ mass p x a := sum_nonneg (fun w _ => hp w)

theorem mass_total (np : ∑ w, p w = 1) (x : Ω → X) :
    ∑ a, mass p x a = 1 := (sum_fiberwise univ x p).trans np

omit [Fintype X] [Fintype Y] in
theorem mass_projection (hp : ∀ w, 0 ≤ p w) (x : Ω → X) (f : X → Y) (a : X) :
    mass p x a ≤ mass p (f ∘ x) (f a) := by
  apply sum_le_sum_of_subset_of_nonneg _ (fun i _ _ => hp i)
  intro i hi
  exact mem_filter.mpr ⟨mem_univ i, congrArg f (mem_filter.mp hi).2⟩

/-- Discrete entropy cannot increase when outcomes are grouped. -/
theorem entropy_projection (hp : ∀ w, 0 ≤ p w) (x : Ω → X) (f : X → Y) :
    entropy p (f ∘ x) ≤ entropy p x := by
  rw [entropy_local, entropy_local]
  refine sum_le_sum fun w _ => ?_
  rcases (hp w).eq_or_lt with h | h
  · simp [← h]
  exact mul_le_mul_of_nonneg_left (neg_le_neg (log_le_log (mass_pos hp x h)
    (mass_projection hp x f (x w)))) h.le

/-- The two inequalities that bound finite MI in units of target entropy. -/
theorem mi_bounds (hp : ∀ w, 0 ≤ p w) (np : ∑ w, p w = 1) (x : Ω → X) (y : Ω → Y) :
    0 ≤ entropy p x + entropy p y - entropy p (pair x y) ∧
    entropy p x + entropy p y - entropy p (pair x y) ≤ entropy p y := by
  let r := mass p (pair x y)
  let q (a : X × Y) := mass p x a.1 * mass p y a.2
  have nq : ∑ a, q a = 1 := by
    rw [Fintype.sum_prod_type, show (∑ i, ∑ j, q (i, j)) =
        (∑ i, mass p x i) * ∑ j, mass p y j from (sum_mul_sum _ _ _ _).symm,
        mass_total np, mass_total np, one_mul]
  have hs : ∀ a, 0 < r a → 0 < q a := by
    intro a ha
    exact mul_pos (ha.trans_le (mass_projection hp (pair x y) Prod.fst a))
      (ha.trans_le (mass_projection hp (pair x y) Prod.snd a))
  constructor
  · have kl := kl_nonneg r q (mass_nonneg hp _) (fun _ =>
      mul_nonneg (mass_nonneg hp _ _) (mass_nonneg hp _ _)) hs (mass_total np _) nq
    rw [← mutual_information hp x y]
    exact kl.trans_eq (regroup p (pair x y) (fun a => log (r a / q a)))
  · have h : entropy p x ≤ entropy p (pair x y) :=
      entropy_projection hp (pair x y) Prod.fst
    linarith

theorem marginal_second (p : Ω → ℝ) (x : Ω → X) (y : Ω → Y) (b : Y) :
    ∑ a, mass p (pair x y) (a, b) = mass p y b := by
  have h := regroup p (pair x y) (fun a => if a.2 = b then 1 else 0)
  rw [Fintype.sum_prod_type] at h
  simp [pair] at h
  rw [h, mass, sum_filter]
  refine sum_congr rfl fun w _ => ?_
  by_cases hw : y w = b <;> simp [hw]

/-- Conditional independence model with exactly the two observed
source–condition and target–condition margins. Null fibres carry zero weight. -/
def conditionalProduct (p : Ω → ℝ) (x : Ω → X) (y : Ω → Y) (z : Ω → Z)
    (t : (X × Y) × Z) :=
  mass p (pair x z) (t.1.1, t.2) * mass p (pair y z) (t.1.2, t.2) / mass p z t.2

theorem conditionalProduct_total (np : ∑ w, p w = 1)
    (x : Ω → X) (y : Ω → Y) (z : Ω → Z) :
    ∑ t, conditionalProduct p x y z t = 1 := by
  rw [Fintype.sum_prod_type, sum_comm, ← mass_total np z]
  refine sum_congr rfl fun c _ => ?_
  rw [Fintype.sum_prod_type]
  let a := fun i => mass p (pair x z) (i, c)
  let b := fun j => mass p (pair y z) (j, c)
  calc
    _ = ((∑ i, a i) * ∑ j, b j) / mass p z c := by
      rw [sum_mul_sum, div_eq_mul_inv]
      simp only [conditionalProduct, div_eq_mul_inv, sum_mul, a, b]
    _ = _ := by
      unfold a b
      rw [marginal_second, marginal_second]
      by_cases h : mass p z c = 0
      · simp [h]
      exact mul_div_cancel_right₀ _ h

/-- The numerator used by normalized CMI lies in [0,H(Y)]. -/
theorem cmi_bounds (hp : ∀ w, 0 ≤ p w) (np : ∑ w, p w = 1)
    (x : Ω → X) (y : Ω → Y) (z : Ω → Z) :
    let cmi := entropy p (pair x z) + entropy p (pair y z) - entropy p z -
      entropy p (pair (pair x y) z)
    0 ≤ cmi ∧ cmi ≤ entropy p y := by
  let xyz := pair (pair x y) z
  let r := mass p xyz
  let q := conditionalProduct p x y z
  have hs : ∀ t, 0 < r t → 0 < q t := by
    intro t ht
    exact div_pos (mul_pos
        (ht.trans_le (mass_projection hp xyz (fun v => (v.1.1, v.2)) t))
        (ht.trans_le (mass_projection hp xyz (fun v => (v.1.2, v.2)) t)))
      (ht.trans_le (mass_projection hp xyz Prod.snd t))
  dsimp only
  constructor
  · have kl := kl_nonneg r q (mass_nonneg hp xyz) (fun _ => div_nonneg
      (mul_nonneg (mass_nonneg hp _ _) (mass_nonneg hp _ _))
      (mass_nonneg hp _ _)) hs (mass_total np xyz) (conditionalProduct_total np x y z)
    have h := kl.trans_eq (regroup p xyz (fun t => log (r t / q t)))
    rw [← conditional_mutual hp x y z]
    simp only [q, conditionalProduct, div_div_eq_mul_div] at h
    exact h
  · have proj : entropy p (pair x z) ≤ entropy p (pair (pair x y) z) :=
      entropy_projection hp xyz (fun v => (v.1.1, v.2))
    linarith [(mi_bounds hp np y z).1]

/-- Reordering or recoding states without changing the partition preserves H. -/
theorem entropy_recode (p : Ω → ℝ) (x : Ω → X) (y : Ω → Y)
    (same : ∀ a b, x a = x b ↔ y a = y b) :
    entropy p x = entropy p y := by
  rw [entropy_local, entropy_local]
  refine sum_congr rfl fun w _ => ?_
  have eq : mass p x (x w) = mass p y (y w) := by
    unfold mass
    simp only [same]
  rw [eq]

def MI (p : Ω → ℝ) (x : Ω → X) (y : Ω → Y) : ℝ :=
  entropy p x + entropy p y - entropy p (pair x y)

def CMI (p : Ω → ℝ) (x : Ω → X) (y : Ω → Y) (z : Ω → Z) : ℝ :=
  entropy p (pair x z) + entropy p (pair y z) - entropy p z -
    entropy p (pair (pair x y) z)

/-- The CMI numerator used by ePID and the two-source PID. -/
theorem mi_chain (p : Ω → ℝ) (x : Ω → X) (y : Ω → Y) (z : Ω → Z) :
    MI p (pair x z) y - MI p z y = CMI p x y z := by
  have swap := entropy_recode p (pair z y) (pair y z)
    (by intro a b; simp [pair, and_comm])
  have rot := entropy_recode p (pair (pair x z) y) (pair (pair x y) z)
    (by intro a b; simp [pair, and_left_comm, and_comm, and_assoc])
  unfold MI CMI
  rw [swap, rot]
  ring

/-- Conditional independence only needs to be checked on the joint support. -/
theorem cmi_zero (hp : ∀ w, 0 ≤ p w) (x : Ω → X) (y : Ω → Y) (z : Ω → Z)
    (indep : ∀ w, 0 < p w →
      mass p (pair (pair x y) z) (pair (pair x y) z w) * mass p z (z w) =
        mass p (pair x z) (pair x z w) * mass p (pair y z) (pair y z w)) :
    CMI p x y z = 0 := by
  unfold CMI
  rw [← conditional_mutual hp x y z]
  refine sum_eq_zero fun w _ => ?_
  rcases (hp w).eq_or_lt with h | h
  · rw [← h, zero_mul]
  rw [indep w h, div_self (mul_pos (mass_pos hp (pair x z) h)
    (mass_pos hp (pair y z) h)).ne', log_one, mul_zero]

/-- For X → Y → Z the node-to-system information cannot grow in one
Markov step. The initial law may already be restricted to a partition. -/
theorem data_processing (hp : ∀ w, 0 ≤ p w) (np : ∑ w, p w = 1)
    (x : Ω → X) (y : Ω → Y) (z : Ω → Z) (markov : CMI p x z y = 0) :
    MI p x z ≤ MI p x y := by
  have swap := entropy_recode p (pair z y) (pair y z)
    (by intro a b; simp [pair, and_comm])
  have rot := entropy_recode p (pair (pair x z) y) (pair (pair x y) z)
    (by intro a b; simp [pair, and_left_comm, and_comm, and_assoc])
  unfold MI
  unfold CMI at markov
  rw [swap, rot] at markov
  linarith [(cmi_bounds hp np x y z).1]

/-- Lost MI under deterministic coarsening is exactly a conditional MI. -/
theorem grouping_loss (hp : ∀ w, 0 ≤ p w) (np : ∑ w, p w = 1)
    (x : Ω → X) (y : Ω → Y) (f : X → Z) :
    MI p x y - MI p (f ∘ x) y = CMI p x y (f ∘ x) ∧ MI p (f ∘ x) y ≤ MI p x y := by
  have joint : MI p (pair x (f ∘ x)) y = MI p x y := by
    unfold MI
    have h₁ := entropy_recode p (pair x (f ∘ x)) x (by
      intro a b
      exact ⟨fun h => congrArg Prod.fst h, fun h => Prod.ext h (congrArg f h)⟩)
    have h₂ := entropy_recode p (pair (pair x (f ∘ x)) y) (pair x y) (by
      intro a b
      simp only [pair, Prod.mk.injEq, Function.comp_apply]
      exact ⟨fun h => ⟨h.1.1, h.2⟩, fun h => ⟨⟨h.1, congrArg f h.1⟩, h.2⟩⟩)
    rw [h₁, h₂]
  have gap := mi_chain p x y (f ∘ x)
  rw [joint] at gap
  exact ⟨gap, sub_nonneg.mp (gap.ge.trans' (cmi_bounds hp np x y (f ∘ x)).1)⟩

/-- A deterministic embedding can change CMI in either direction. Its
change is the difference of two separate nonnegative information losses. -/
theorem embedding_gap {E : Type} [Fintype E] [DecidableEq E]
    (hp : ∀ w, 0 ≤ p w) (np : ∑ w, p w = 1)
    (x : Ω → X) (y : Ω → Y) (z : Ω → Z) (f : Z → E) :
    CMI p x y z - CMI p x y (f ∘ z) =
      CMI p (pair x z) y (pair x (f ∘ z)) - CMI p z y (f ∘ z) := by
  have joint : MI p (pair x z) y - MI p (pair x (f ∘ z)) y =
      CMI p (pair x z) y (pair x (f ∘ z)) :=
    (grouping_loss hp np (pair x z) y (fun t => (t.1, f t.2))).1
  rw [← mi_chain p x y z, ← mi_chain p x y (f ∘ z), ← joint,
      ← (grouping_loss hp np z y f).1]
  ring

/-- Class-conditional scores compared with the correctly weighted mixture
are bounded by empirical label entropy, even for an imperfect density fit. -/
theorem mixture_mi_le (hp : ∀ w, 0 ≤ p w) (label : Ω → X)
    (score : Ω → X → ℝ) (pos : ∀ w a, 0 < score w a) :
    (∑ w, p w * log (score w (label w) / ∑ a, mass p label a * score w a)) ≤
      entropy p label := by
  rw [entropy_local]
  refine sum_le_sum fun w _ => ?_
  rcases (hp w).eq_or_lt with h | h
  · simp [← h]
  have hw := mass_pos hp label h
  have hterm := mul_pos hw (pos w (label w))
  have hs : mass p label (label w) * score w (label w) ≤
      ∑ a, mass p label a * score w a :=
    single_le_sum (f := fun a => mass p label a * score w a)
      (fun a _ => mul_nonneg (mass_nonneg hp label a) (pos w a).le) (mem_univ _)
  have hl := log_le_log hterm hs
  rw [log_mul hw.ne' (pos w _).ne'] at hl
  apply mul_le_mul_of_nonneg_left _ h.le
  rw [log_div (pos w _).ne' (hterm.trans_le hs).ne']
  linarith

/-- On posterior observations the mixed log ratio splits into the
discrete KL and the weighted conditional log ratio. The two density
functions are evaluated at the same data. -/
theorem mixed_ratio (hp : ∀ w, 0 ≤ p w) (label : Ω → X)
    (prior : X → ℝ) (support : ∀ a, 0 < mass p label a → 0 < prior a)
    (postScore priorScore : Ω → ℝ) (ha : ∀ w, 0 < postScore w) (hb : ∀ w, 0 < priorScore w) :
    (∑ w, p w * log ((mass p label (label w) * postScore w) /
      (prior (label w) * priorScore w))) =
    (∑ a, mass p label a * log (mass p label a / prior a)) +
    ∑ a, ∑ w with label w = a, p w * log (postScore w / priorScore w) := by
  rw [regroup p label (fun a => log (mass p label a / prior a)),
      sum_fiberwise, ← sum_add_distrib]
  refine sum_congr rfl fun w _ => ?_
  rcases (hp w).eq_or_lt with h | h
  · simp [← h]
  have hw := mass_pos hp label h
  have hq := support _ hw
  rw [log_div (mul_pos hw (ha w)).ne' (mul_pos hq (hb w)).ne',
    log_mul hw.ne' (ha w).ne', log_mul hq.ne' (hb w).ne',
    log_div hw.ne' hq.ne', log_div (ha w).ne' (hb w).ne']
  ring

end Bounds

/-- Entropy of an explicit table of masses, in nats. -/
def H {Ω : Type} [Fintype Ω] (p : Ω → ℝ) := ∑ w, p w * (-log (p w))

section Temporal

variable {Ω S A : Type} [Fintype Ω] [Fintype S] [Fintype A]
  [DecidableEq S] [DecidableEq A]

/-- For snapshot weights w and conditional responses q, the MI computed
from their joint law is the entropy of the mixture minus the weighted
conditional entropies. Zero-weight snapshots and empty cells are allowed. -/
theorem snapshot_mi (w : S → ℝ) (q : S → A → ℝ)
    (hw : ∀ s, 0 ≤ w s) (hq : ∀ s a, 0 ≤ q s a)
    (rows : ∀ s, ∑ a, q s a = 1) :
    let p : S × A → ℝ := fun t => w t.1 * q t.1 t.2
    MI p Prod.fst Prod.snd = H (fun a => ∑ s, w s * q s a) - ∑ s, w s * H (q s) := by
  intro p
  have hp : ∀ t, 0 ≤ p t := fun t => mul_nonneg (hw t.1) (hq t.1 t.2)
  have fst (s : S) : mass p Prod.fst s = w s := by
    rw [mass, sum_filter, Fintype.sum_prod_type, sum_comm]
    simp [p, ← mul_sum, rows]
  have snd (a : A) : mass p Prod.snd a = ∑ s, w s * q s a := by
    simp [mass, sum_filter, Fintype.sum_prod_type, p]
  have joint (s : S) (a : A) : mass p (pair Prod.snd Prod.fst) (a, s) = w s * q s a := by
    simp [mass, pair, sum_filter, Fintype.sum_prod_type, p, ite_and]
  have cond : entropy p (pair Prod.snd Prod.fst) - entropy p Prod.fst =
      ∑ s, w s * H (q s) := by
    rw [← conditional hp Prod.snd Prod.fst, Fintype.sum_prod_type]
    refine sum_congr rfl fun s _ => ?_
    unfold H
    rw [mul_sum]
    refine sum_congr rfl fun a _ => ?_
    change w s * q s a * (-log (mass p (pair Prod.snd Prod.fst) (a, s) /
      mass p Prod.fst s)) = _
    rw [joint, fst]
    by_cases h : w s = 0
    · simp [h]
    rw [mul_div_cancel_left₀ _ h, mul_assoc]
  have marg : entropy p Prod.snd = H (fun a => ∑ s, w s * q s a) := by
    simp only [entropy, H, snd]
  have swap := entropy_recode p (pair Prod.fst Prod.snd) (pair Prod.snd Prod.fst)
    (by rintro ⟨a, b⟩ ⟨c, d⟩; simp [pair, and_comm])
  unfold MI
  rw [swap, marg, ← cond]
  ring

/-- A numerically useful form of snapshot MI, including when a response
has zero probability under some or all of the conditional laws. -/
theorem snapshot_kl (w : S → ℝ) (q : S → A → ℝ)
    (hw : ∀ s, 0 ≤ w s) (hq : ∀ s a, 0 ≤ q s a)
    (nw : ∑ s, w s = 1) (rows : ∀ s, ∑ a, q s a = 1) :
    let m := fun a => ∑ s, w s * q s a
    let p : S × A → ℝ := fun t => w t.1 * q t.1 t.2
    MI p Prod.fst Prod.snd = ∑ s, w s * ∑ a, klCell (q s a) (m a) := by
  intro m p
  have nm : ∑ a, m a = 1 := by
    unfold m
    rw [sum_comm]
    simp only [← mul_sum, rows, mul_one, nw]
  have expand : H m = ∑ s, w s * ∑ a, q s a * (-log (m a)) := by
    unfold H
    simp only [mul_sum]
    rw [sum_comm (f := fun s a => w s * (q s a * (-log (m a))))]
    refine sum_congr rfl fun a _ => ?_
    simp only [← mul_assoc, ← sum_mul]
    rfl
  rw [snapshot_mi w q hw hq rows, show (fun a => ∑ s, w s * q s a) = m from rfl,
    expand, ← sum_sub_distrib]
  refine sum_congr rfl fun s _ => ?_
  rw [shifted_kl (q s) m (rows s) nm, ← mul_sub]
  rcases (hw s).eq_or_lt with h | hs
  · simp [← h]
  congr 1
  unfold H
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun a _ => ?_
  rcases (hq s a).eq_or_lt with h | ha
  · simp [← h]
  have hm : 0 < m a := lt_of_lt_of_le (mul_pos hs ha)
    (single_le_sum (f := fun t => w t * q t a)
      (fun t _ => mul_nonneg (hw t) (hq t a)) (mem_univ s))
  rw [log_div ha.ne' hm.ne']
  ring

/-- At lag zero a node is a deterministic function of the system state. -/
theorem node_at_zero (p : Ω → ℝ) (x : Ω → S) (node : S → A) :
    MI p (node ∘ x) x = entropy p (node ∘ x) := by
  have joint := entropy_recode p (pair (node ∘ x) x) x (by
    intro a b
    exact ⟨fun h => congrArg Prod.snd h, fun h => Prod.ext (congrArg node h) h⟩)
  unfold MI
  rw [joint, add_sub_cancel_right]

/-- A probability-preserving permutation of the sample space preserves
the distribution and hence the entropy of every observable. -/
theorem entropy_reindex (p : Ω → ℝ) (e : Ω ≃ Ω) (preserve : ∀ w, p (e w) = p w)
    (x : Ω → A) : entropy p (x ∘ e) = entropy p x := by
  have same : mass p (x ∘ e) = mass p x := by
    funext a
    unfold mass
    simp only [sum_filter]
    exact Fintype.sum_equiv e _ _ fun w => by simp only [Function.comp_apply, preserve]
  unfold entropy
  rw [same]

omit [DecidableEq S] in
/-- Detailed balance with a row-stochastic matrix makes the starting
distribution stationary, including when some states have weight zero. -/
theorem balance_stationary (π₀ : S → ℝ) (P : Matrix S S ℝ)
    (rows : ∀ x, ∑ y, P x y = 1)
    (balance : ∀ x y, π₀ x * P x y = π₀ y * P y x) (y : S) :
    (∑ x, π₀ x * P x y) = π₀ y := by
  calc
    _ = ∑ x, π₀ y * P y x := sum_congr rfl fun x _ => balance x y
    _ = π₀ y := by rw [← mul_sum, rows, mul_one]

/-- The two-time joint distribution is symmetric at every integer lag.
The proof uses no division by a stationary probability. -/
theorem balance_lag (π₀ : S → ℝ) (P : Matrix S S ℝ)
    (balance : ∀ x y, π₀ x * P x y = π₀ y * P y x) (t : ℕ) (x y : S) :
    π₀ x * (P ^ t) x y = π₀ y * (P ^ t) y x := by
  induction t generalizing x y with
  | zero =>
    by_cases h : x = y
    · rw [h]
    · simp [h, Ne.symm h]
  | succ n ih =>
    calc
      _ = ∑ z, π₀ x * (P ^ n) x z * P z y := by
        rw [pow_succ, Matrix.mul_apply, mul_sum]
        simp only [mul_assoc]
      _ = ∑ z, π₀ y * P y z * (P ^ n) z x := by
        refine sum_congr rfl fun z _ => ?_
        rw [ih x z, mul_right_comm, balance z y]
      _ = _ := by
        rw [pow_succ', Matrix.mul_apply, mul_sum]
        simp only [mul_assoc]

/-- Equality of the node-to-system and system-to-node MI curves under
detailed balance, as used in van Elteren et al. (2022), Section 2.3.2. -/
theorem reversible_information (π₀ : S → ℝ) (P : Matrix S S ℝ)
    (balance : ∀ x y, π₀ x * P x y = π₀ y * P y x) (t : ℕ) (node : S → A) :
    let p : S × S → ℝ := fun w => π₀ w.1 * (P ^ t) w.1 w.2
    MI p (node ∘ Prod.fst) Prod.snd = MI p Prod.fst (node ∘ Prod.snd) := by
  intro p
  let e := Equiv.prodComm S S
  have preserve : ∀ w, p (e w) = p w := fun w => balance_lag π₀ P balance t w.2 w.1
  have left : entropy p (node ∘ Prod.fst) = entropy p (node ∘ Prod.snd) :=
    entropy_reindex p e preserve (node ∘ Prod.snd)
  have right : entropy p Prod.snd = entropy p Prod.fst :=
    entropy_reindex p e preserve Prod.fst
  have joint : entropy p (pair (node ∘ Prod.fst) Prod.snd) =
      entropy p (pair Prod.fst (node ∘ Prod.snd)) := by
    rw [← entropy_reindex p e preserve (pair Prod.fst (node ∘ Prod.snd))]
    apply entropy_recode
    intro a b
    simp [pair, e, and_comm]
  unfold MI
  rw [left, right, joint, add_comm]

end Temporal

section MaximumEntropy

variable {Ω : Type} [Fintype Ω]

/-- Cross-entropy against the model is unchanged when its log-density is a
linear combination of features constrained to have the same expectation.
Features may be the cell indicators of the prescribed marginals. -/
theorem log_linear_moments {A : Type} [Fintype A] (p q : Ω → ℝ)
    (feature : A → Ω → ℝ) (θ : A → ℝ)
    (same : ∀ a, ∑ w, p w * feature a w = ∑ w, q w * feature a w)
    (model : ∀ w, log (q w) = ∑ a, θ a * feature a w) :
    ∑ w, p w * log (q w) = ∑ w, q w * log (q w) := by
  simp only [model, mul_sum]
  rw [sum_comm, sum_comm (f := fun w a => q w * (θ a * feature a w))]
  refine sum_congr rfl fun a _ => ?_
  simpa only [mul_sum, mul_left_comm] using congrArg (θ a * ·) (same a)

/-- A certificate for a maximum-entropy fit. Matching the log moment
identifies each entropy drop as D(p || q), including zero cells of p. -/
theorem maxent_gap (p q : Ω → ℝ)
    (hp : ∀ w, 0 ≤ p w) (hq : ∀ w, 0 ≤ q w)
    (hs : ∀ w, 0 < p w → 0 < q w)
    (np : ∑ w, p w = 1) (nq : ∑ w, q w = 1)
    (same : ∑ w, p w * log (q w) = ∑ w, q w * log (q w)) :
    H q - H p = ∑ w, p w * log (p w / q w) ∧ H p ≤ H q := by
  have gap : H q - H p = ∑ w, p w * log (p w / q w) := by
    unfold H
    simp only [mul_neg, sum_neg_distrib]
    rw [← same, neg_sub_neg, ← sum_sub_distrib]
    refine sum_congr rfl fun w _ => ?_
    rcases (hp w).eq_or_lt with h | h
    · simp [← h]
    rw [log_div h.ne' (hs w h).ne', mul_sub]
  exact ⟨gap, sub_nonneg.mp (gap.symm ▸ kl_nonneg p q hp hq hs np nq)⟩

end MaximumEntropy

section Inversion

variable {A : Type}

/-- The implementation stores all strictly lower elements of each atom.
A decreasing rank is supplied by the bottom-up ordering. -/
def invert (lower : A → Finset A) (rank : A → ℕ)
    (h : ∀ i j, j ∈ lower i → rank j < rank i) (total : A → ℝ) (i : A) : ℝ :=
  total i - ∑ j ∈ (lower i).attach, invert lower rank h total j.val
termination_by rank i
decreasing_by exact h i _ j.property

def cumulative (lower : A → Finset A) (atom : A → ℝ) (i : A) : ℝ :=
  atom i + ∑ j ∈ lower i, atom j

/-- At every node, summing the atoms recovers the original redundancy. -/
theorem reconstruct (lower : A → Finset A) (rank : A → ℕ)
    (h : ∀ i j, j ∈ lower i → rank j < rank i) (total : A → ℝ) :
    cumulative lower (invert lower rank h total) = total := by
  funext i
  unfold cumulative
  rw [invert, sum_attach, sub_add_cancel]

/-- Hence both ordinary and product-lattice reconstructions are unique. -/
theorem unique_atoms (lower : A → Finset A) (rank : A → ℕ)
    (h : ∀ i j, j ∈ lower i → rank j < rank i)
    {a b : A → ℝ} (eq : cumulative lower a = cumulative lower b) : a = b := by
  have aux : ∀ (n : ℕ) (i : A), rank i < n → a i = b i := by
    intro n
    induction n with
    | zero =>
      intro i hi
      exact False.elim (Nat.not_lt_zero _ hi)
    | succ n ih =>
      intro i hi
      have sums : ∑ j ∈ lower i, a j = ∑ j ∈ lower i, b j :=
        sum_congr rfl fun j hj => ih j (lt_of_lt_of_le (h i j hj) (Nat.le_of_lt_succ hi))
      have e := congrFun eq i
      unfold cumulative at e
      rw [sums] at e
      exact add_right_cancel e
  funext i
  exact aux _ i (Nat.lt_succ_self _)

/-- Subtracting posterior PED from prior PED decomposes the local log ratio. -/
theorem inversion_difference (lower : A → Finset A) (rank : A → ℕ)
    (h : ∀ i j, j ∈ lower i → rank j < rank i) (prior posterior : A → ℝ) :
    invert lower rank h (prior - posterior) =
      invert lower rank h prior - invert lower rank h posterior := by
  apply unique_atoms lower rank h
  rw [reconstruct]
  funext i
  have p := congrFun (reconstruct lower rank h prior) i
  have q := congrFun (reconstruct lower rank h posterior) i
  unfold cumulative at *
  simp only [Pi.sub_apply, sum_sub_distrib]
  linarith

end Inversion

section Binary

variable {ι : Type} [DecidableEq ι]

/-- Encode a binary state by its set of ones. With all leave-one-out
marginals fixed, a single parity contrast is the only free parameter. -/
theorem binary_fibre (p q : Finset ι → ℝ)
    (h : ∀ s i, i ∉ s → q s + q (insert i s) = p s + p (insert i s)) (s : Finset ι) :
    q s - p s = (-1 : ℝ) ^ s.card * (q ∅ - p ∅) := by
  induction s using Finset.induction_on with
  | empty => simp
  | @insert i s hi ih =>
    rw [card_insert_of_notMem hi, pow_succ]
    linarith [h s i hi]

/-- A zero in each parity class forces the entire law, as for the AND gate. -/
theorem binary_boundary (p q : Finset ι → ℝ)
    (h : ∀ s i, i ∉ s → q s + q (insert i s) = p s + p (insert i s))
    (hq : ∀ s, 0 ≤ q s) (s t : Finset ι) (ps : p s = 0) (pt : p t = 0)
    (hs : (-1 : ℝ) ^ s.card = 1) (ht : (-1 : ℝ) ^ t.card = -1) : q = p := by
  have a := binary_fibre p q h s
  have b := binary_fibre p q h t
  rw [hs, ps] at a
  rw [ht, pt] at b
  have base : q ∅ - p ∅ = 0 := by linarith [hq s, hq t]
  funext u
  apply sub_eq_zero.mp
  rw [binary_fibre p q h u, base, mul_zero]

/-- Interior stopping equation of the binary solver. Zero alternating
log sum certifies that q maximizes entropy over every feasible p. -/
theorem binary_optimum [Fintype ι] (p q : Finset ι → ℝ)
    (h : ∀ s i, i ∉ s → q s + q (insert i s) = p s + p (insert i s))
    (hp : ∀ s, 0 ≤ p s) (hq : ∀ s, 0 < q s)
    (np : ∑ s, p s = 1) (nq : ∑ s, q s = 1)
    (balance : ∑ s, (-1 : ℝ) ^ s.card * log (q s) = 0) :
    H p ≤ H q := by
  have same : ∑ s, p s * log (q s) = ∑ s, q s * log (q s) := by
    symm
    apply sub_eq_zero.mp
    rw [← sum_sub_distrib]
    calc
      _ = (q ∅ - p ∅) * ∑ s, (-1 : ℝ) ^ s.card * log (q s) := by
        rw [mul_sum]
        refine sum_congr rfl fun s _ => ?_
        rw [← sub_mul, binary_fibre p q h s]
        ring
      _ = 0 := by rw [balance, mul_zero]
  exact (maxent_gap p q hp (fun s => (hq s).le) (fun s _ => hq s) np nq same).2

end Binary

section Corrections

/-- Horvitz–Thompson correction for fixed contributions and inclusion
probabilities. The Chao–Shen plug-in replaces the probabilities by estimates. -/
theorem inclusion_weight {Ω A : Type} [Fintype Ω] [Fintype A]
    (p : Ω → ℝ) (seen : A → Ω → Bool) (value inclusion : A → ℝ)
    (h : ∀ a, ∑ w with seen a w, p w = inclusion a) (pos : ∀ a, 0 < inclusion a) :
    (∑ w, p w * ∑ a, if seen a w then value a / inclusion a else 0) = ∑ a, value a := by
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun a _ => ?_
  simp only [mul_ite, mul_zero, ← sum_filter, ← sum_mul, h]
  exact mul_div_cancel₀ _ (pos a).ne'

/-- The stable expm1/log1p expression computes the chance of at least
one observation. A certain category is handled by the p = 1 limit. -/
theorem inclusion_probability {p : ℝ} (hp : p < 1) (n : ℕ) :
    -(exp ((n : ℝ) * log (1 - p)) - 1) = 1 - (1 - p) ^ n := by
  rw [neg_sub, exp_nat_mul, exp_log (sub_pos.mpr hp)]

/-- The scaled computation of an Lp distance is exact over the reals.
The implementation takes s to be the largest absolute coordinate and
returns zero separately for coincident points. -/
theorem lp_rescale {ι : Type} [Fintype ι] (x : ι → ℝ) {p s : ℝ}
    (hp : 0 < p) (hs : 0 < s) :
    s * (∑ i, (|x i| / s) ^ p) ^ p⁻¹ = (∑ i, |x i| ^ p) ^ p⁻¹ := by
  have move : (∑ i, (|x i| / s) ^ p) = (∑ i, |x i| ^ p) / s ^ p := by
    rw [div_eq_mul_inv, sum_mul]
    exact sum_congr rfl fun i _ => by rw [div_rpow (abs_nonneg _) hs.le, div_eq_mul_inv]
  have h : 0 ≤ ∑ i, |x i| ^ p :=
    sum_nonneg fun i _ => rpow_nonneg (abs_nonneg _) _
  rw [move, div_rpow h (rpow_nonneg hs.le _), rpow_rpow_inv hs.le hp.ne',
      mul_div_cancel₀ _ hs.ne']

/-- A common positive scale preserves both the strict event in KSG-1
and the inclusive event in KSG-2 and sample entropy, even with ties. -/
theorem radius_events {ι : Type} (points : Finset ι) (d : ι → ℝ) (r : ℝ)
    {c : ℝ} (hc : 0 < c) :
    points.filter (fun i => c * d i < c * r) = points.filter (fun i => d i < r) ∧
    points.filter (fun i => c * d i ≤ c * r) = points.filter (fun i => d i ≤ r) := by
  simp [mul_lt_mul_iff_right₀ hc, mul_le_mul_iff_right₀ hc]

/-- At fixed dimension, sample size, neighbor order and ball volume,
a change of length units shifts each local entropy score by d log c. -/
theorem knn_entropy_scale (a : ℝ) (d : ℕ) {c r : ℝ} (hc : 0 < c) (hr : 0 < r) :
    a + d * log (c * r) = (a + d * log r) + d * log c := by
  rw [log_mul hc.ne' hr.ne']
  ring

/-- The same p-ball volume cancels in the ratio of two nearest-neighbour
densities, leaving the sample size and radius terms of WKV. -/
theorem wkv_ratio (d : ℕ) (rho nu n m volume : ℝ)
    (hr : 0 < rho) (hu : 0 < nu) (hn : 0 < n) (hm : 0 < m) (hv : 0 < volume) :
    log ((m * volume * nu ^ d) / (n * volume * rho ^ d)) =
      log (m / n) + (d : ℝ) * (log nu - log rho) := by
  have a := mul_pos hm hv
  have b := mul_pos hn hv
  have r := pow_pos hr d
  have u := pow_pos hu d
  rw [log_div (mul_pos a u).ne' (mul_pos b r).ne', log_mul a.ne' u.ne',
      log_mul b.ne' r.ne', log_pow, log_pow, log_mul hm.ne' hv.ne',
      log_mul hn.ne' hv.ne', log_div hm.ne' hn.ne']
  ring

/-- The first-order support term from combining three Miller–Madow
entropies. The joint support size need not be the product of its margins. -/
theorem pt_support (hx hy hxy rx ry rxy n : ℝ) :
    (hx + (rx - 1) / (2 * n)) + (hy + (ry - 1) / (2 * n)) -
      (hxy + (rxy - 1) / (2 * n)) =
    hx + hy - hxy - (rxy - rx - ry + 1) / (2 * n) := by ring

/-- The common full-support expression holds precisely when every
pair of marginal states is represented. -/
theorem pt_full_support (rx ry rxy : ℝ) :
    rxy - rx - ry + 1 = (rx - 1) * (ry - 1) ↔ rxy = rx * ry := by
  constructor <;> intro h <;> linarith

/-- A two-sided density per Hz is divided by fs. For a d-dimensional
spectrum the correction to the log determinant is d log(fs) per bin. -/
theorem spectral_units {ι : Type} [Fintype ι] [DecidableEq ι]
    (S : Matrix ι ι ℂ) (hs : S.det ≠ 0) (fs : ℝ) (hf : 0 < fs) :
    log ‖((fs : ℂ)⁻¹ • S).det‖ + (Fintype.card ι : ℝ) * log fs =
      log ‖S.det‖ := by
  rw [Matrix.det_smul, norm_mul, norm_pow, norm_inv, Complex.norm_real,
      Real.norm_eq_abs, abs_of_pos hf, log_mul (pow_ne_zero _ (inv_ne_zero hf.ne'))
        (norm_ne_zero_iff.mpr hs), log_pow, log_inv]
  ring

/-- Even with coverage one, a category with mass strictly between 0 and
1 has a strictly larger corrected term for every finite positive sample size. -/
theorem chao_coverage_one {p : ℝ} (pos : 0 < p) (lt : p < 1) {n : ℕ} (hn : 0 < n) :
    -(p * log p) < -(p * log p) / (1 - (1 - p) ^ n) := by
  have ht := neg_pos.mpr (mul_neg_of_pos_of_neg pos (log_neg pos lt))
  have h := pow_lt_one₀ (sub_pos.mpr lt).le (sub_lt_self (1 : ℝ) pos) hn.ne'
  rw [lt_div_iff₀ (sub_pos.mpr h)]
  exact mul_lt_of_lt_one_right ht (sub_lt_self _ (pow_pos (sub_pos.mpr lt) n))

/-- The upstream compatibility example has two counts of two. Coverage
is one and each inclusion probability is 15/16. -/
theorem chao_two_pairs :
    let estimate := 2 * (-((1/2 : ℝ) * log (1/2)) / (1 - (1-1/2)^4))
    estimate = 16/15 * log 2 ∧ log 2 < estimate := by
  have val : log (1/2 : ℝ) = -log 2 := by rw [one_div, log_inv]
  dsimp only
  rw [val]
  constructor
  · ring
  · ring_nf
    linarith [Real.log_two_gt_d9]

/-- Closing every trapezoid on a periodic grid gives the full bin sum. -/
theorem periodic_quadrature {ι : Type} [Fintype ι] (v : ι → ℝ) (next : ι ≃ ι) :
    (∑ i, (v i + v (next i)) / 2) = ∑ i, v i := by
  simp only [div_eq_mul_inv]
  rw [← sum_mul, sum_add_distrib, Fintype.sum_equiv next (fun i => v (next i)) v
    (fun _ => rfl)]
  ring

end Corrections

/-- In Kay and Ince, Example 4, both source-target correlations have
absolute value 7/10. The common Gaussian MI in bits rounds to 0.4857.
The error certificate uses the log series at 1.02 and bounds on log 2. -/
theorem kay_ince_mmi :
    let red := -log (1 - (7 / 10 : ℝ) ^ 2) / (2 * log 2)
    0.4857154 < red ∧ red < 0.4857155 := by
  have series := Real.abs_log_sub_add_sum_range_le
    (x := -(1 / 50 : ℝ)) (by norm_num) 4
  norm_num [Finset.sum_range_succ] at series
  have split : log (1 - (7 / 10 : ℝ) ^ 2) = log (51 / 50) - log 2 := by
    rw [← log_div (by norm_num : (51 / 50 : ℝ) ≠ 0) (by norm_num : (2 : ℝ) ≠ 0)]
    norm_num
  have h : 0 < 2 * log 2 := by linarith [Real.log_two_gt_d9]
  dsimp only
  rw [split, lt_div_iff₀ h, div_lt_iff₀ h]
  constructor <;> linarith [(abs_le.mp series).1, (abs_le.mp series).2,
    Real.log_two_gt_d9, Real.log_two_lt_d9]

/-- The finite geometric sum includes the final lag, also for a single point. -/
theorem finite_impact (b c : ℝ) (hc : 0 < c) (last : ℕ) :
    (∑ t ∈ range (last + 1), b * exp (-c * t)) =
      b * ((1 - exp (-c * ((last + 1 : ℕ) : ℝ))) / (1 - exp (-c))) := by
  have h := exp_lt_one_iff.mpr (neg_lt_zero.mpr hc)
  simp only [mul_comm (-c), exp_nat_mul, ← mul_sum, geom_sum_eq h.ne]
  rw [← neg_div_neg_eq (1 - _ : ℝ) (1 - _ : ℝ), neg_sub, neg_sub]


/-- A unit-step sum of transient information is a geometric series. -/
theorem impact_sum (b c : ℝ) (hc : 0 < c) :
    HasSum (fun t : ℕ => b * exp (-c * t)) (b / (1 - exp (-c))) := by
  have h := hasSum_geometric_of_lt_one (exp_pos (-c)).le
    (exp_lt_one_iff.mpr (neg_lt_zero.mpr hc))
  simpa only [div_eq_mul_inv, ← exp_nat_mul, mul_comm (-c)] using h.mul_left b

end
end Nthwise

end
