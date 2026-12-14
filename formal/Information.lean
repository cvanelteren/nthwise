module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.Complex.Trigonometric
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Algebra.BigOperators.Group.Finset.Powerset
public import Mathlib.Data.Finset.Lattice.Fold
public import Mathlib.Analysis.SpecificLimits.Normed
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Abel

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

/-- Growing the prefix by one variable adds its mutual information with
the prefix. This also applies pointwise with surprisal in place of H. -/
theorem tc_insert (H : Finset ι → ℝ) (s : Finset ι) {x : ι} (hx : x ∉ s) :
    tc H (insert x s) = tc H s + (H s + H {x} - H (insert x s)) := by
  unfold tc
  rw [sum_insert hx]
  ring

def dtc (H : Finset ι → ℝ) (s : Finset ι) := H s - ∑ i ∈ s, (H s - H (s.erase i))

/-- Removing the first variable contributes its MI with the suffix.
The next step uses the conditional entropy given that first variable. -/
theorem dtc_insert (H : Finset ι → ℝ) (s : Finset ι) {x : ι} (hx : x ∉ s) :
    dtc H (insert x s) = H {x} + H s - H (insert x s) +
      dtc (fun a => H (insert x a) - H {x}) s := by
  have suffix : (∑ j ∈ s, (H (insert x s) - H ((insert x s).erase j))) =
      ∑ j ∈ s, ((H (insert x s) - H {x}) - (H (insert x (s.erase j)) - H {x})) := by
    refine sum_congr rfl fun j hj => ?_
    have neq : x ≠ j := by rintro rfl; exact hx hj
    rw [erase_insert_of_ne neq]
    ring
  unfold dtc
  rw [sum_insert hx, erase_insert hx, suffix]
  ring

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

/-- Under diminishing conditional entropy, dual total correlation
dominates the information one coordinate shares with the rest. The
argument telescopes conditional entropies along any growing subset. -/
theorem dtc_mi_lower_bound (H : Finset ι → ℝ) {s : Finset ι} {x : ι} (hx : x ∈ s)
    (diminishing : ∀ i ∈ s, ∀ t ⊆ s.erase i,
      H s - H (s.erase i) ≤ H (insert i t) - H t) :
    H {x} + H (s.erase x) - H s ≤ dtc H s := by
  have remaining : ∀ t ⊆ s.erase x,
      (∑ i ∈ t, (H s - H (s.erase i))) ≤ H (insert x t) - H {x} := by
    intro t
    induction t using Finset.induction_on with
    | empty => intro _; simp
    | @insert j t hj ih =>
      intro ht
      obtain ⟨hne, hjs⟩ := mem_erase.mp (ht (mem_insert_self j t))
      have small : t ⊆ s.erase x := fun k hk => ht (mem_insert_of_mem hk)
      have prev := ih small
      have cond : insert x t ⊆ s.erase j := by
        intro k hk
        rcases mem_insert.mp hk with rfl | mem
        · exact mem_erase.mpr ⟨hne.symm, hx⟩
        · exact mem_erase.mpr ⟨fun eq => hj (eq ▸ mem), (mem_erase.mp (small mem)).2⟩
      rw [sum_insert hj, insert_comm x j]
      linarith [diminishing j hjs _ cond]
  have bound := remaining _ (Subset.refl (s.erase x))
  rw [insert_erase hx] at bound
  unfold dtc
  rw [← sum_erase_add s (fun i => H s - H (s.erase i)) hx]
  linarith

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

/-- The two relevant dependency edges are the conditional-product edge
`a - shared` and the pairwise maximum-entropy edge `k`. Here `a` is the weaker
source MI, `b` the stronger and `c` the observed CMI of the weaker source.
The numerical clamps are inactive for exact probabilities. -/
theorem idep_atoms {a b shared k c : ℝ} (hab : a ≤ b) (hs : 0 ≤ shared)
    (hsa : shared ≤ a) (hk : 0 ≤ k) (hkc : k ≤ c) :
    let cap := min k c
    let r := min (max shared (a - cap)) a
    let u := min (max (a - shared) 0) cap
    let v := b - r
    let s := c - u
    u = min (a - shared) k ∧ 0 ≤ r ∧ 0 ≤ u ∧ 0 ≤ v ∧ 0 ≤ s ∧
      r + u = a ∧ r + v = b ∧ r + u + v + s = b + c := by
  dsimp
  rw [min_eq_left hkc, max_eq_left (sub_nonneg.mpr hsa),
    min_eq_left (max_le hsa (sub_le_self a hk))]
  rcases le_total (a - shared) k with h | h
  · rw [min_eq_left h, max_eq_left (show a - k ≤ shared by linarith)]
    exact ⟨rfl, hs, by linarith, by linarith, by linarith, by ring, by ring, by ring⟩
  · rw [min_eq_right h, max_eq_right (show shared ≤ a - k by linarith)]
    exact ⟨rfl, by linarith, hk, by linarith, by linarith, by ring, by ring, by ring⟩

/-- The source maximizing the complementary surprisal can change between
laws. Score each log ratio with the gap to the old maximum. -/
theorem max_contrast {A : Type} (s : Finset A) (hs : s.Nonempty) (a b : A → ℝ) :
    s.sup' hs a - s.sup' hs b =
      s.inf' hs (fun i => (a i - b i) + (s.sup' hs a - a i)) := by
  apply le_antisymm
  · refine (le_inf'_iff _ _).mpr (fun i hi => ?_)
    linarith [le_sup' b hi]
  obtain ⟨i, hi, h⟩ := exists_mem_eq_sup' hs b
  refine (inf'_le _ hi).trans ?_
  rw [h]
  exact le_of_eq (by ring)

/-- The dual formula applies to minimum surprisal and GID. -/
theorem min_contrast {A : Type} (s : Finset A) (hs : s.Nonempty) (a b : A → ℝ) :
    s.inf' hs a - s.inf' hs b =
      s.sup' hs (fun i => (a i - b i) - (a i - s.inf' hs a)) := by
  apply le_antisymm
  · obtain ⟨i, hi, h⟩ := exists_mem_eq_inf' hs b
    refine le_trans ?_ (le_sup' _ hi)
    rw [h]
    exact le_of_eq (by ring)
  refine (sup'_le_iff _ _).mpr (fun i hi => ?_)
  linarith [inf'_le b hi]

/-- Local minimum-surprisal redundancy in a product lattice, written as
local mutual information and two marginal gaps. The two minima can occur
at a different source pair from the minimum of the joint surprisal. -/
theorem ipm_contrast {A B : Type} (s : Finset A) (t : Finset B)
    (hs : s.Nonempty) (ht : t.Nonempty) (a : A → ℝ) (b : B → ℝ) (joint : A → B → ℝ) :
    s.inf' hs a + t.inf' ht b - s.inf' hs (fun i => t.inf' ht (joint i)) =
      s.sup' hs (fun i => t.sup' ht (fun j =>
        (a i + b j - joint i j) - (a i - s.inf' hs a) - (b j - t.inf' ht b))) := by
  apply le_antisymm
  · obtain ⟨i, hi, h⟩ := exists_mem_eq_inf' hs (fun i => t.inf' ht (joint i))
    obtain ⟨j, hj, g⟩ := exists_mem_eq_inf' ht (joint i)
    refine le_trans ?_ (le_sup' _ hi)
    refine le_trans ?_ (le_sup' _ hj)
    rw [h, g]
    exact le_of_eq (by ring)
  refine (sup'_le_iff _ _).mpr (fun i hi => (sup'_le_iff _ _).mpr (fun j hj => ?_))
  have pair := (inf'_le (fun i => t.inf' ht (joint i)) hi).trans (inf'_le (joint i) hj)
  linarith

/-- The extrema in a local alpha entropy range over the actual drawn
groups. The same identities hold for exhaustive and sampled orders. -/
theorem complementary_extrema {A : Type} (s : Finset A) (hs : s.Nonempty)
    (h : ℝ) (c : A → ℝ) :
    s.inf' hs (fun i => h - c i) = h - s.sup' hs c ∧
    s.sup' hs (fun i => h - c i) = h - s.inf' hs c := by
  constructor
  · apply le_antisymm
    · obtain ⟨i, hi, e⟩ := exists_mem_eq_sup' hs c
      rw [e]
      exact inf'_le (fun j => h - c j) hi
    · exact (le_inf'_iff _ _).mpr fun i hi => sub_le_sub_left (le_sup' c hi) h
  · apply le_antisymm
    · exact (sup'_le_iff _ _).mpr fun i hi => sub_le_sub_left (inf'_le c hi) h
    · obtain ⟨i, hi, e⟩ := exists_mem_eq_inf' hs c
      rw [e]
      exact le_sup' (fun j => h - c j) hi

end HigherOrder

section Divergence

variable {Ω : Type} [Fintype Ω]

/-- For joint mass p and margins x and y, evaluate p - xy from the
smaller complementary cells when either or both events are common. -/
theorem complementary_residual (p x y : ℝ) :
    p - x * y = (1 - x - y + p) - (1 - x) * (1 - y) ∧
    p - x * y = (1 - x) * y - (y - p) ∧
    p - x * y = (1 - y) * x - (x - p) := by
  constructor
  · ring
  constructor <;> ring

/-- A two-by-two event table, in arbitrary mass units. The four
entries are both, only the first, only the second and neither. -/
theorem event_determinant (p a b c : ℝ) :
    p * (p + a + b + c) - (p + a) * (p + b) = p * c - a * b := by
  ring

/-- All four event weights may be expressed on one integer grid before
taking the local log ratio. The common probability unit cancels. -/
theorem event_log_ratio {p x y n : ℝ}
    (hp : 0 < p) (hx : 0 < x) (hy : 0 < y) (hn : 0 < n) :
    -log (x/n) - log (y/n) + log (p/n) = log ((p*n)/(x*y)) := by
  rw [log_div hx.ne' hn.ne', log_div hy.ne' hn.ne', log_div hp.ne' hn.ne',
      log_div (mul_pos hp hn).ne' (mul_pos hx hy).ne', log_mul hp.ne' hn.ne',
      log_mul hx.ne' hy.ne']
  ring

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

/-- The state entropy cancels when comparing two ACIB prototypes.
The hypothesis covers every positive-weight target cell. -/
theorem assignment_order {S : Type} [Fintype S] (w : S → ℝ) (p q r : S → Ω → ℝ)
    (support : ∀ s t, w s * p s t ≠ 0 → 0 < q s t ∧ 0 < r s t) :
    (∑ s, w s * ∑ t, p s t * log (p s t / q s t)) ≤
      (∑ s, w s * ∑ t, p s t * log (p s t / r s t)) ↔
    (∑ s, ∑ t, -(w s * p s t) * log (q s t)) ≤
      (∑ s, ∑ t, -(w s * p s t) * log (r s t)) := by
  conv_lhs => rw [← sub_nonpos, ← sum_sub_distrib]
  conv_rhs => rw [← sub_nonpos, ← sum_sub_distrib]
  apply iff_of_eq
  congr 1
  apply sum_congr rfl
  intro s _
  rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intro t _
  by_cases h : w s * p s t = 0
  · simp only [← mul_assoc, h, neg_zero, zero_mul]
  obtain ⟨hq,hr⟩ := support s t h
  have hp := right_ne_zero_of_mul h
  rw [log_div hp hq.ne', log_div hp hr.ne']
  ring

/-- Two shifted KL cells yield the weighted Jensen–Shannon contribution
exactly, even for an unobserved cell of one of the source profiles. -/
theorem js_cell (p q u v : ℝ) (norm : u + v = 1) :
    let m := u*p + v*q
    u*klCell p m + v*klCell q m =
      u*p*log (p/m) + v*q*log (q/m) := by
  dsimp
  unfold klCell
  have hv : v = 1-u := by linarith
  rw [hv]
  ring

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

/-- Each source keeps its observed joint distribution with the target in
the conditional-product model used by the dependency decomposition. -/
theorem conditionalProduct_margins (hp : ∀ w, 0 ≤ p w)
    (x : Ω → X) (y : Ω → Y) (z : Ω → Z) (a : X) (b : Y) (c : Z) :
    (∑ j, conditionalProduct p x y z ((a, j), c)) = mass p (pair x z) (a, c) ∧
    (∑ i, conditionalProduct p x y z ((i, b), c)) = mass p (pair y z) (b, c) := by
  simp only [conditionalProduct, div_eq_mul_inv]
  rw [← sum_mul, ← mul_sum, marginal_second, ← sum_mul, ← sum_mul, marginal_second,
    ← div_eq_mul_inv, ← div_eq_mul_inv]
  by_cases h : mass p z c = 0
  · have hx : mass p (pair x z) (a, c) ≤ mass p z c :=
      mass_projection hp (pair x z) Prod.snd (a, c)
    have hy : mass p (pair y z) (b, c) ≤ mass p z c :=
      mass_projection hp (pair y z) Prod.snd (b, c)
    rw [h, mul_zero, zero_mul, zero_div]
    exact ⟨le_antisymm (mass_nonneg hp _ _) (hx.trans h.le),
      le_antisymm (mass_nonneg hp _ _) (hy.trans h.le)⟩
  exact ⟨mul_div_cancel_right₀ _ h, mul_div_cancel_left₀ _ h⟩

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

/-- In the difference between window MI and past MI, first add the
present value of Y and then the present value of X. The two pasts can
have different alphabets, and the argument allows deterministic labels. -/
theorem window_mi {T : Type} [Fintype T] [DecidableEq T]
    (p : Ω → ℝ) (x : Ω → X) (y : Ω → Y) (xp : Ω → Z) (yp : Ω → T) :
    MI p (pair x xp) (pair y yp) - MI p xp yp =
      CMI p x (pair y yp) xp + CMI p xp y yp := by
  rw [← mi_chain p x (pair y yp) xp]
  have rot := entropy_recode p (pair xp (pair y yp)) (pair (pair xp y) yp)
    (by intro a b; simp [pair, and_assoc])
  unfold MI CMI
  rw [rot]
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

/-- The dependency edge can be evaluated without cancelling two large joint
informations. In the model where the sources are independent given the
target, it is the source MI with the target minus the MI between sources. -/
theorem idep_conditional_edge (hp : ∀ w, 0 ≤ p w) (np : ∑ w, p w = 1)
    (x : Ω → X) (y : Ω → Y) (z : Ω → Z) (indep : CMI p x z y = 0) :
    CMI p x y z = MI p x y - MI p x z ∧ 0 ≤ MI p x z ∧ MI p x z ≤ MI p x y := by
  have swap := entropy_recode p (pair z y) (pair y z)
    (by intro a b; simp [pair, and_comm])
  have rot := entropy_recode p (pair (pair x z) y) (pair (pair x y) z)
    (by intro a b; simp [pair, and_left_comm, and_comm, and_assoc])
  refine ⟨?_, (mi_bounds hp np x z).1, data_processing hp np x y z indep⟩
  unfold MI CMI
  unfold CMI at indep
  rw [swap, rot] at indep
  linarith

/-- In the average spectrum, taking a mean commutes with subtracting the
information in each complementary set. The complements need not be distinct. -/
theorem pis_complement {ι : Type} [Fintype ι] (p : Ω → ℝ)
    (x : ι → Ω → X) (y : Ω → Y) (z : ι → Ω → Z) (joint : ℝ)
    (fixed : ∀ i, MI p (pair (x i) (z i)) y = joint) :
    ∑ i, CMI p (x i) y (z i) =
      Fintype.card ι * joint - ∑ i, MI p (z i) y := by
  simp_rw [← mi_chain, fixed]
  rw [sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]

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

section Mixtures

/-- A projected entropy comprises the mass of its discrete label,
the within-class continuous score, and the density change from
marginalizing all labels that are absent from this projection. -/
theorem projected_cmi {ι : Type} (xz yz z xyz : ι) (d f marginal : ι → ℝ)
    (hf : ∀ i, 0 < f i) (hm : ∀ i, 0 < marginal i) :
    let c := fun h : ι → ℝ => h xz + h yz - h z - h xyz
    c (fun i => d i - log (marginal i)) =
      c d + c (fun i => -log (f i)) + c (fun i => log (f i / marginal i)) := by
  have ratio (i : ι) := log_div (hf i).ne' (hm i).ne'
  dsimp
  simp only [ratio]
  ring

/-- Separate the linear part of each log ratio. For a fitted Gaussian
its expectation is available from the moments without cancellation. -/
theorem mixture_remainder {ι : Type} [Fintype ι] (w r : ι → ℝ)
    (total : ∑ i, w i = 1) :
    let u := ∑ i, w i * (exp (r i) - 1)
    (-log (∑ i, w i * exp (r i))) =
      (∑ i, w i * (-r i)) - (∑ i, w i * (exp (r i) - 1 - r i)) + (u - log (1+u)) := by
  intro u
  have shift : (∑ i, w i * exp (r i)) = 1 + u := by
    dsimp [u]
    simp only [mul_sub, mul_one, sum_sub_distrib, total]
    ring
  have linear : (∑ i, w i * (-r i)) - (∑ i, w i * (exp (r i) - 1 - r i)) = -u := by
    unfold u
    rw [← sum_sub_distrib, ← sum_neg_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [shift, linear]
  ring

/-- When a factor is common to all the hidden states, summing over
those states preserves conditional independence. -/
theorem mixture_factor {ι : Type} [Fintype ι] (w joint given : ι → ℝ) {a : ℝ}
    (ha : 0 < a) (hj : 0 < ∑ i, w i * joint i) (hg : 0 < ∑ i, w i * given i) :
    log (((∑ i, a * (w i * joint i)) * ∑ i, w i * given i) /
      ((∑ i, w i * joint i) * ∑ i, a * (w i * given i))) = 0 := by
  rw [← mul_sum, ← mul_sum]
  have pos := mul_pos hj (mul_pos ha hg)
  rw [mul_assoc, mul_left_comm a, div_self pos.ne', log_one]

/-- Conditional label surprisal computed from the competing mass,
including the case of no competing label. -/
theorem posterior_surprisal {a b : ℝ} (ha : 0 < a) (hb : 0 ≤ b) :
    -log (a / (a + b)) = log (1 + b / a) := by
  have pos := add_pos_of_pos_of_nonneg ha hb
  rw [← div_self ha.ne', ← add_div, log_div ha.ne' pos.ne', log_div pos.ne' ha.ne']
  ring

/-- For two equally probable classes, half the log likelihood ratio
gives the local information without taking a logarithm close to one. -/
theorem binary_log_score {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    let u := (log p - log q) / 2
    log (2 * p / (p + q)) = u - log (cosh u) := by
  intro u
  have pos := cosh_pos u
  have e : exp u * exp u = p / q := by
    rw [← exp_add, show u + u = log p - log q by unfold u; ring,
        exp_sub, exp_log hp, exp_log hq]
  have e' : exp u * exp u * q = p := (eq_div_iff hq.ne').mp e
  have ratio : 2 * p / (p + q) = exp u / cosh u := by
    rw [div_eq_div_iff (add_pos hp hq).ne' pos.ne', cosh_eq, exp_neg]
    have hu := (exp_pos u).ne'
    field_simp
    linarith
  rw [ratio, log_div (exp_pos u).ne' pos.ne', log_exp]

/-- At fixed variance the equal mixture of two normals has a single
hyperbolic cosine factor, with the common density constant omitted. -/
theorem symmetric_normal (x h : ℝ) :
    (exp (-(x - h)^2 / 2) + exp (-(x + h)^2 / 2)) / 2 =
      exp (-(x^2 + h^2) / 2) * cosh (h*x) := by
  rw [cosh_eq, ← mul_div_assoc, mul_add, ← exp_add, ← exp_add]
  ring_nf

/-- Pair the opposite shifts before taking their mean to retain the
quadratic term in the projected Gaussian mixture check. -/
theorem paired_log_cosh (x d : ℝ) :
    log (cosh (x+d)) + log (cosh (x-d)) - 2*log (cosh x) =
      log (1 + (sinh d / cosh x)^2) := by
  have pair : cosh (x+d) * cosh (x-d) = cosh x ^ 2 + sinh d ^ 2 := by
    rw [cosh_add, cosh_sub, ← sq_sub_sq, mul_pow, mul_pow, cosh_sq d, sinh_sq x]
    ring
  have ratio : (cosh x ^ 2 + sinh d ^ 2) / cosh x ^ 2 = 1 + (sinh d / cosh x)^2 := by
    rw [add_div, div_self (pow_ne_zero 2 (cosh_pos x).ne'), div_pow]
  rw [← log_mul (cosh_pos _).ne' (cosh_pos _).ne', pair, ← ratio,
      log_div (by positivity) (pow_ne_zero 2 (cosh_pos x).ne'), log_pow]
  norm_num

end Mixtures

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
/-- One step of the source-channel propagation. The common transition
mass and the common part of the predicted row may both be removed
before advancing the remaining conditional mass. -/
theorem channel_step (h r k : S → ℝ) (base common : ℝ)
    (total : ∑ i, (h i + r i) = 1) :
    (∑ i, (h i + r i) * (base + k i)) =
      (base + (∑ i, h i * k i) + common) + ((∑ i, r i * k i) - common) := by
  simp only [mul_add, sum_add_distrib, ← sum_mul, add_mul]
  simp only [sum_add_distrib] at total
  rw [← add_mul, total, one_mul]
  ring

omit [Fintype S] in
/-- In the presence of a bidirectional hub, checking only triangles
through the hub suffices for detailed balance. Self-loops are optional. -/
theorem hub_balance (P : Matrix S S ℝ) (r : S)
    (incoming : ∀ i, i ≠ r → 0 < P i r)
    (triangles : ∀ i j, i ≠ r → j ≠ r →
      P r i * P i j * P j r = P r j * P j i * P i r) :
    let w := fun i => if i = r then 1 else P r i / P i r
    ∀ x y, w x * P x y = w y * P y x := by
  intro w x y
  by_cases hx : x = r
  · subst x
    by_cases hy : y = r
    · rw [hy]
    · simp [w, hy, (incoming y hy).ne']
  by_cases hy : y = r
  · subst y
    simp [w, hx, (incoming x hx).ne']
  simp only [w, ite_eq_right hx, ite_eq_right hy, div_mul_eq_mul_div]
  exact (div_eq_div_iff (incoming x hx).ne' (incoming y hy).ne').mpr (triangles x y hx hy)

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

/-- Eliminating one nonabsorbing state preserves the stationarity equations
on all surviving states. The exit rate is a sum of off-diagonal entries. -/
theorem eliminate_state {ι : Type} [Fintype ι] (πv incoming outgoing : ι → ℝ)
    (P : ι → ι → ℝ) (w : ℝ) (exit_pos : 0 < ∑ j, outgoing j)
    (balance : w * ∑ j, outgoing j = ∑ i, πv i * incoming i) (j : ι) :
    ∑ i, πv i * (P i j + incoming i * (outgoing j / ∑ t, outgoing t)) =
      (∑ i, πv i * P i j) + w * outgoing j := by
  simp_rw [mul_add, ← mul_assoc]
  rw [sum_add_distrib, ← sum_mul, ← balance, mul_assoc, mul_div_cancel₀ _ exit_pos.ne']

/-- In the reverse step, the new state and its class are normalized
together. This avoids forming the possibly very large ratio of incoming
mass to exit rate. -/
theorem insert_state {ι : Type} [Fintype ι] (πv incoming : ι → ℝ)
    (normal : ∑ i, πv i = 1) {rate : ℝ} (pos : 0 < rate)
    (nonneg : 0 ≤ ∑ i, πv i * incoming i) :
    let m := ∑ i, πv i * incoming i
    let out := fun i => πv i * (rate / (rate + m))
    let w := m / (rate + m)
    (∑ i, out i) + w = 1 ∧ w * rate = ∑ i, out i * incoming i := by
  intro m out w
  have h : 0 < rate + m := add_pos_of_pos_of_nonneg pos nonneg
  dsimp only [out, w]
  constructor
  · rw [← sum_mul, normal, one_mul, ← add_div, div_self h.ne']
  · simp_rw [mul_right_comm (πv _) (rate / (rate + m))]
    rw [← sum_mul, div_mul_eq_mul_div, mul_div_assoc']

end Temporal

section MaximumEntropy

variable {Ω : Type} [Fintype Ω]

/-- One step of iterative proportional fitting sets every supported
fibre to its prescribed mass. -/
theorem ipf_margin {A : Type} [DecidableEq A] (q : Ω → ℝ)
    (x : Ω → A) (target : A → ℝ) (a : A) (h : 0 < mass q x a) :
    mass (fun w => q w * (target (x w) / mass q x (x w))) x a = target a := by
  calc
    _ = mass q x a * (target a / mass q x a) := by
      unfold mass
      rw [sum_mul]
      refine sum_congr rfl fun w hw => ?_
      dsimp only
      rw [(mem_filter.mp hw).2]
    _ = target a := by rw [mul_comm, div_mul_cancel₀ _ h.ne']

/-- Two laws satisfying a marginal constraint agree on the added log
moment after a positive rescaling of each fibre of that marginal. -/
theorem ipf_log_moment {A : Type} [Fintype A] [DecidableEq A]
    (p r q : Ω → ℝ) (x : Ω → A) (factor : A → ℝ)
    (hq : ∀ w, 0 < q w) (hf : ∀ a, 0 < factor a)
    (margin : mass p x = mass r x)
    (same : ∑ w, p w * log (q w) = ∑ w, r w * log (q w)) :
    ∑ w, p w * log (q w * factor (x w)) =
      ∑ w, r w * log (q w * factor (x w)) := by
  have split (w : Ω) : log (q w * factor (x w)) =
      log (q w) + log (factor (x w)) := log_mul (hq w).ne' (hf (x w)).ne'
  simp only [split, mul_add, sum_add_distrib, same]
  have add := regroup p x (fun a => log (factor a))
  rw [margin, regroup] at add
  exact congrArg (_ + ·) add.symm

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

/-- For nested maximum-entropy fits q and r, the gain from r to q
equals the decrease in the remaining divergence from the observations.
It is itself a nonnegative divergence. The moment assumptions follow
from the prescribed marginals and the log-linear form of each fit. -/
theorem connected_divergences (p q r : Ω → ℝ)
    (hp : ∀ w, 0 ≤ p w) (hq : ∀ w, 0 ≤ q w) (hr : ∀ w, 0 ≤ r w)
    (pq : ∀ w, 0 < p w → 0 < q w) (qr : ∀ w, 0 < q w → 0 < r w)
    (np : ∑ w, p w = 1) (nq : ∑ w, q w = 1) (nr : ∑ w, r w = 1)
    (a : ∑ w, p w * log (q w) = ∑ w, q w * log (q w))
    (b : ∑ w, p w * log (r w) = ∑ w, r w * log (r w))
    (c : ∑ w, q w * log (r w) = ∑ w, r w * log (r w)) :
    (∑ w, p w * log (p w / r w)) - (∑ w, p w * log (p w / q w)) =
      ∑ w, q w * log (q w / r w) ∧
      0 ≤ ∑ w, q w * log (q w / r w) := by
  have pr : ∀ w, 0 < p w → 0 < r w := fun w h => qr w (pq w h)
  rw [← (maxent_gap p r hp hr pr np nr b).1,
      ← (maxent_gap p q hp hq pq np nq a).1,
      ← (maxent_gap q r hq hr qr nq nr c).1]
  exact ⟨by ring, sub_nonneg.mpr (maxent_gap q r hq hr qr nq nr c).2⟩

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

/-- A sufficient error bound for the fast Euclidean count. If the two
squared values have relative errors at most 3u, a gap beyond 8u times
the squared threshold decides both strict and inclusive tests. The
implementation evaluates the original norm inside that band. -/
theorem squared_radius_filter {u s t x r : ℝ} (hu : 0 ≤ u) (small : 12*u ≤ 1)
    (hx : 0 ≤ x) (hr : 0 ≤ r) (hs : |s-x^2| ≤ 3*u*x^2)
    (ht : |t-r^2| ≤ 3*u*r^2) (apart : 8*u*t < |s-t|) :
    (s < t ↔ x < r) ∧ (s < t ↔ x ≤ r) := by
  obtain ⟨ls, us⟩ := abs_le.mp hs
  obtain ⟨lt, ut⟩ := abs_le.mp ht
  have lower : 3*r^2 ≤ 4*t := by
    linarith [mul_le_mul_of_nonneg_right small (sq_nonneg r)]
  have margin : 6*u*r^2 ≤ 8*u*t := by
    linarith [mul_le_mul_of_nonneg_left lower hu]
  have inside (h : s < t) : x < r := by
    by_contra! hxr
    rw [abs_of_neg (sub_neg.mpr h)] at apart
    have order : r^2 ≤ x^2 := by nlinarith
    linarith [mul_le_mul_of_nonneg_left order (show 0 ≤ 1 - 3*u by linarith)]
  have outside (h : t ≤ s) : r < x := by
    by_contra! hxr
    rw [abs_of_nonneg (sub_nonneg.mpr h)] at apart
    have order : x^2 ≤ r^2 := by nlinarith
    linarith [mul_le_mul_of_nonneg_left order (show 0 ≤ 1 + 3*u by linarith)]
  have closed (h : x ≤ r) : s < t := lt_of_not_ge fun st => h.not_gt (outside st)
  exact ⟨⟨inside, fun h => closed h.le⟩, ⟨fun h => (inside h).le, closed⟩⟩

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

section GaussianDelta

/-- Write each Gaussian deletion gain as half the log of a precision
diagonal. Its two positive factors give the global interaction formula
used by the triangular solve. -/
theorem gaussian_delta_precision {α : Type} [DecidableEq α]
    (H : Finset α → ℝ) (s : Finset α) (k : ℝ) (g q : α → ℝ)
    (hg : ∀ i ∈ s, 0 ≤ g i) (hq : ∀ i ∈ s, 0 ≤ q i)
    (joint : tc H s = (∑ i ∈ s, log (1 + g i)) / 2)
    (gain : ∀ i ∈ s, tc H s - tc H (s.erase i) =
      log ((1 + g i) * (1 + q i)) / 2) :
    delta H s k = (∑ i ∈ s, (log (1 + q i) - log (1 + g i))) / 2 +
      (2 - k) * tc H s := by
  have leave : (∑ i ∈ s, tc H (s.erase i)) =
      ∑ i ∈ s, (tc H s - (log (1 + g i) + log (1 + q i)) / 2) := by
    refine sum_congr rfl fun i hi => ?_
    have h := gain i hi
    rw [log_mul (by linarith [hg i hi] : 1 + g i ≠ 0)
      (by linarith [hq i hi] : 1 + q i ≠ 0)] at h
    linarith
  unfold delta
  rw [leave, sum_sub_distrib, sum_const, nsmul_eq_mul, joint]
  simp only [div_eq_mul_inv, ← Finset.sum_mul, sum_add_distrib, sum_sub_distrib]
  ring

/-- For unit triangular factors I+B and I+S that are inverses, the
strictly lower parts satisfy B+S = -B S. The difference of their
squared norms then needs no subtraction of nearly equal squares. -/
theorem gaussian_delta_remainder {α : Type} [Fintype α]
    (B S : α → α → ℝ) (g q : α → ℝ)
    (rows : ∀ i, g i = ∑ j, (B i j)^2) (cols : ∀ j, q j = ∑ i, (S i j)^2)
    (inv : ∀ i j, B i j + S i j = -(∑ r, B i r * S r j)) :
    (∑ i, (log (1 + q i) - log (1 + g i))) =
      (∑ i, ((g i - log (1 + g i)) - (q i - log (1 + q i)))) +
      ∑ i, ∑ j, (∑ r, B i r * S r j) * (B i j - S i j) := by
  have sq : ∀ i j, (∑ r, B i r * S r j) * (B i j - S i j) =
      (S i j)^2 - (B i j)^2 := by
    intro i j
    rw [show (∑ r, B i r * S r j) = -(B i j + S i j) by rw [inv, neg_neg]]
    ring
  simp only [sq, sum_sub_distrib, ← rows]
  rw [sum_comm (f := fun i j => (S i j)^2)]
  simp only [← cols]
  ring

/-- If the precision matrix has diagonal p and off-diagonal part F,
then A = F diag(p)⁻¹ F determines the pointwise quadratic correction.
Use the column of the correlation matrix C to recover its diagonal
without subtracting nearly equal contributions. -/
theorem gaussian_delta_diagonal {α : Type} [Fintype α] [DecidableEq α]
    (F C A : α → α → ℝ) (p : α → ℝ) (i : α) (k : ℝ)
    (hp : ∀ r, p r ≠ 0) (zero : F i i = 0) (unit : C i i = 1)
    (inv : ∀ r, (∑ j, F r j * C j i) + p r * C r i = if r = i then 1 else 0)
    (form : ∀ j, A i j = ∑ r, (F i r / p r) * F r j) :
    (k - 1) * (p i - 1) - A i i = (k - 2) * (p i - 1) +
      ∑ j ∈ univ.erase i, A i j * C j i := by
  have prod : (∑ j, A i j * C j i) = p i - 1 := by
    simp only [form, Finset.sum_mul, mul_assoc]
    rw [sum_comm]
    have entry : ∀ r, (∑ j, F i r / p r * (F r j * C j i)) =
        -(F i r * C r i) := by
      intro r
      rw [← Finset.mul_sum]
      by_cases h : r = i
      · subst r
        simp [zero]
      · have row := inv r
        rw [ite_eq_right h] at row
        rw [show (∑ j, F r j * C j i) = -(p r * C r i) by linarith,
          mul_neg, ← mul_assoc, div_mul_cancel₀ _ (hp r)]
    simp only [entry, sum_neg_distrib]
    have row := inv i
    rw [ite_eq_left rfl, unit] at row
    linarith
  rw [Finset.sum_erase_eq_sub (mem_univ i), prod, unit]
  ring

/-- For nullity d, a deletion removes either zero or one relation.
The sum of these rank changes fixes the logarithmic coefficient in
the singular interaction, including ties. -/
theorem gaussian_delta_nullity {α : Type} (s : Finset α) (k d : ℝ)
    (loss : α → ℝ) :
    (s.card - k) * d - (∑ i ∈ s, (d - loss i)) = (∑ i ∈ s, loss i) - k * d := by
  rw [sum_sub_distrib, sum_const, nsmul_eq_mul]
  ring

end GaussianDelta


section FittedGaussian

/-- A componentwise error bound for the variance of a linear combination.
Adding an independent coordinate with zero coefficient adds no uncertainty. -/
theorem gaussian_variance_error {ι : Type} [Fintype ι]
    (e : ι → ι → ℝ) (s b : ι → ℝ) (u : ℝ)
    (bound : ∀ i j, |e i j| ≤ u * s i * s j) :
    |∑ i, ∑ j, b i * e i j * b j| ≤ u * (∑ i, |b i| * s i)^2 := by
  calc
    _ ≤ ∑ i, |∑ j, b i * e i j * b j| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, ∑ j, u * (|b i| * s i) * (|b j| * s j) := by
      refine sum_le_sum fun i _ => (abs_sum_le_sum_abs _ _).trans ?_
      refine sum_le_sum fun j _ => ?_
      rw [abs_mul, abs_mul]
      calc
        _ ≤ |b i| * (u * s i * s j) * |b j| :=
          mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left (bound i j) (abs_nonneg _)) (abs_nonneg _)
        _ = _ := by ring
    _ = _ := by
      simp only [← mul_sum, ← sum_mul]
      ring

/-- The quadratic form of an inverse column is the corresponding
diagonal entry of the inverse. -/
theorem gaussian_precision_variance {ι : Type} [Fintype ι] [DecidableEq ι]
    (c : ι → ι → ℝ) (b : ι → ℝ) (k : ι)
    (column : ∀ i, ∑ j, c i j * b j = if i = k then 1 else 0) :
    (∑ i, ∑ j, b i * c i j * b j) = b k := by
  simp only [mul_assoc, ← mul_sum, column]
  simp

/-- For a column of the precision matrix, strictly clearing the
rounding bound certifies positive variance for the tested direction. -/
theorem gaussian_variance_positive {ι : Type} [Fintype ι] [DecidableEq ι]
    (c e : ι → ι → ℝ) (s b : ι → ℝ) (u : ℝ) (k : ι)
    (column : ∀ i, ∑ j, c i j * b j = if i = k then 1 else 0)
    (bound : ∀ i j, |e i j| ≤ u * s i * s j)
    (resolved : u * (∑ i, |b i| * s i)^2 < b k) :
    0 < ∑ i, ∑ j, b i * (c i j + e i j) * b j := by
  have h := abs_lt.mp ((gaussian_variance_error e s b u bound).trans_lt resolved)
  simp only [mul_add, add_mul, sum_add_distrib, gaussian_precision_variance c b k column]
  linarith [h.1]

open scoped Matrix in
/-- If A embeds a basis into the support and L factors the covariance
in that basis, the ratio of squared volumes is independent of L. Thus
conditioning in the basis preserves the embedding's volume correction. -/
theorem gaussian_support_volume {m n : Type} [Fintype m] [Fintype n] [DecidableEq n]
    (A : Matrix m n ℝ) (L : Matrix n n ℝ) (hL : L.det ≠ 0) :
    ((A * L)ᵀ * (A * L)).det / (L * Lᵀ).det = (Aᵀ * A).det := by
  have gram : (A * L)ᵀ * (A * L) = Lᵀ * (Aᵀ * A) * L := by
    rw [Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]
  rw [gram, Matrix.det_mul, Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose]
  field_simp

open scoped Matrix in
/-- B contains centered, normalized observations in a retained basis.
R is a change to innovations of determinant ±1. The squared volume
can be computed from cross moments with those innovations alone. -/
theorem gaussian_cross_volume {m n T : Type}
    [Fintype m] [Fintype n] [Fintype T] [DecidableEq n]
    (A : Matrix m n ℝ) (B : Matrix n T ℝ) (R : Matrix n n ℝ)
    (hB : (B * Bᵀ).det ≠ 0) (hR : R.det ^ 2 = 1) :
    let Q := (A * B) * (R * B)ᵀ
    (Qᵀ * Q).det / (B * Bᵀ).det ^ 2 = (Aᵀ * A).det := by
  intro Q
  let L := (B * Bᵀ) * Rᵀ
  have cross : Q = A * L := by
    simp only [Q, L, Matrix.transpose_mul, Matrix.mul_assoc]
  have volume : (L * Lᵀ).det = (B * Bᵀ).det ^ 2 := by
    rw [Matrix.det_mul, Matrix.det_transpose, ← sq]
    simp only [L, Matrix.det_mul, Matrix.det_transpose, mul_pow, hR, mul_one]
  have nz : L.det ≠ 0 := by
    rw [Matrix.det_mul, Matrix.det_transpose] at volume
    exact left_ne_zero_of_mul (volume ▸ pow_ne_zero 2 hB)
  rw [cross, ← volume]
  exact gaussian_support_volume A L nz

open scoped Matrix in
/-- The Gaussian information ratio is unchanged if a marginal and its
conditional law are both expressed in the same invertible coordinates. -/
theorem gaussian_coordinate_ratio {n : Type} [Fintype n] [DecidableEq n]
    (A C K : Matrix n n ℝ) (hA : A.det ≠ 0) :
    (A * C * Aᵀ).det / (A * K * Aᵀ).det = C.det / K.det := by
  simp only [Matrix.det_mul, Matrix.det_transpose]
  rw [mul_div_mul_right _ _ hA, mul_div_mul_left _ _ hA]

/-- In the fast check for an unresolved measurement, one pair of
observations can rule out a small centered sum of squares. An arbitrary
offset cancels in the difference. -/
theorem measurement_distance_filter {T : Type} [Fintype T]
    (d : T → ℝ) (offset : ℝ) (i j : T) :
    (d i - d j)^2 ≤ 2 * ∑ t, (d t - offset)^2 := by
  classical
  by_cases h : i = j
  · simp only [h, sub_self, zero_pow (by decide : 2 ≠ 0)]
    exact mul_nonneg (by norm_num) (sum_nonneg fun _ _ => sq_nonneg _)
  have pair : ∑ t ∈ ({i, j} : Finset T), (d t - offset)^2 ≤
      ∑ t, (d t - offset)^2 :=
    sum_le_sum_of_subset_of_nonneg (subset_univ _) fun t _ _ => sq_nonneg _
  rw [sum_pair h] at pair
  nlinarith [sq_nonneg (d i + d j - 2 * offset)]

/-- Removing the projection on a centered row gives an orthogonal
innovation and an additive decomposition of the sum of squares. -/
theorem gaussian_residual {T : Type} [Fintype T] (x p : T → ℝ)
    (hp : (∑ i, p i ^ 2) ≠ 0) :
    let b := (∑ i, p i * x i) / ∑ i, p i ^ 2
    (∑ i, p i * (x i - b * p i)) = 0 ∧
    (∑ i, x i ^ 2) = b ^ 2 * (∑ i, p i ^ 2) + ∑ i, (x i - b * p i) ^ 2 := by
  intro b
  have orth : (∑ i, p i * (x i - b * p i)) = 0 := by
    simp only [mul_sub, sum_sub_distrib]
    rw [show (∑ i, p i * (b * p i)) = b * ∑ i, p i ^ 2 by
      rw [mul_sum]
      exact sum_congr rfl fun i _ => by ring]
    exact sub_eq_zero.mpr (div_mul_cancel₀ _ hp).symm
  refine ⟨orth, ?_⟩
  conv_rhs => rw [← add_zero (_ + _), ← mul_zero (2 * b), ← orth]
  simp only [mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/-- Among all multiples of the same centered channel, the regression
slope uniquely minimizes the reconstruction error. The excess loss
is explicit, even for arbitrarily close competing slopes. -/
theorem gaussian_projection_loss {T : Type} [Fintype T] (x p : T → ℝ)
    (hp : 0 < ∑ i, p i ^ 2) (c : ℝ) :
    let b := (∑ i, p i * x i) / ∑ i, p i ^ 2
    let loss := fun a : ℝ => ∑ i, (x i - a * p i) ^ 2
    loss c = loss b + (c - b)^2 * (∑ i, p i^2) ∧
      (c ≠ b → loss b < loss c) := by
  intro b loss
  have orth : (∑ i, p i * (x i - b * p i)) = 0 :=
    (gaussian_residual x p hp.ne').1
  have gap : loss c = loss b + (c - b)^2 * (∑ i, p i^2) := by
    conv_rhs => rw [← add_zero (_ + _), ← mul_zero (2 * (b - c)), ← orth]
    simp only [loss, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  refine ⟨gap, fun h => ?_⟩
  rw [gap]
  exact lt_add_of_pos_right _ (mul_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr h)) hp)

/-- If distinct fits tie on squared error, their pointwise mean has
no larger error. This also applies when more than two fits tie. -/
theorem gaussian_projection_average {T S : Type} [Fintype T] [Fintype S] [Nonempty S]
    (x : T → ℝ) (fit : S → T → ℝ) (L : ℝ)
    (htie : ∀ j, ∑ i, (x i - fit j i) ^ 2 = L) :
    let m := fun i => (∑ j, fit j i) / Fintype.card S
    ∑ i, (x i - m i) ^ 2 ≤ L := by
  intro m
  have hn : (0 : ℝ) < Fintype.card S := Nat.cast_pos.mpr Fintype.card_pos
  have center : ∀ i, ∑ j, (fit j i - m i) = 0 := by
    intro i
    rw [sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
    exact sub_eq_zero.mpr (mul_div_cancel₀ _ hn.ne').symm
  have bound : ∀ i, ∑ _j : S, (x i - m i)^2 ≤ ∑ j, (x i - fit j i)^2 := by
    intro i
    calc
      _ = ∑ j, ((x i - m i)^2 - 2 * (x i - m i) * (fit j i - m i)) := by
        rw [sum_sub_distrib, ← mul_sum, center, mul_zero, sub_zero]
      _ ≤ _ := sum_le_sum fun j _ => by nlinarith [sq_nonneg (fit j i - m i)]
  have total := sum_le_sum (s := (univ : Finset T)) fun i _ => bound i
  rw [sum_comm, sum_comm (f := fun i j => (x i - fit j i)^2)] at total
  simp only [htie, sum_const, card_univ, nsmul_eq_mul] at total
  exact le_of_mul_le_mul_left total hn

open scoped Matrix in
/-- A projection and its residual preserve each within-source Gram block. -/
theorem gaussian_projection_gram {m n : Type} [Fintype n]
    (A : Matrix m n ℝ) (P : Matrix n n ℝ) (hs : Pᵀ = P) (hp : P * P = P) :
    (A * P) * (A * P)ᵀ + (A - A * P) * (A - A * P)ᵀ = A * Aᵀ := by
  rw [Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub,
    Matrix.transpose_mul, hs]
  simp only [← Matrix.mul_assoc, Matrix.mul_assoc A P P, hp]
  abel

open scoped Matrix in
/-- In the conditional product, the two residuals occupy disjoint columns.
Each source keeps its Gram matrix and only the target projections
contribute to the cross block. -/
theorem gaussian_product_blocks {m k n : Type} [Fintype n]
    (A : Matrix m n ℝ) (B : Matrix k n ℝ) (P : Matrix n n ℝ)
    (hs : Pᵀ = P) (hp : P * P = P) :
    let U := Matrix.fromCols (A * P) (Matrix.fromCols (A - A * P) (0 : Matrix m n ℝ))
    let V := Matrix.fromCols (B * P) (Matrix.fromCols (0 : Matrix k n ℝ) (B - B * P))
    U * Uᵀ = A * Aᵀ ∧ V * Vᵀ = B * Bᵀ ∧ U * Vᵀ = A * P * Bᵀ := by
  intro U V
  simp only [U, V, Matrix.transpose_fromCols, Matrix.fromCols_mul_fromRows,
    Matrix.transpose_zero, Matrix.mul_zero, Matrix.zero_mul, add_zero, zero_add]
  refine ⟨gaussian_projection_gram A P hs hp, gaussian_projection_gram B P hs hp, ?_⟩
  rw [Matrix.transpose_mul, hs, ← Matrix.mul_assoc, Matrix.mul_assoc A P P, hp]

/-- Integer-grid cross products can be centered before any rounding
or division. This preserves a zero covariance of the observed sample. -/
theorem centered_product {T : Type} [Fintype T] (x y : T → ℝ) (a b : ℝ)
    (hx : ∑ i, x i = Fintype.card T * a) (hy : ∑ i, y i = Fintype.card T * b) :
    Fintype.card T * ∑ i, (x i - a)*(y i - b) =
      Fintype.card T * (∑ i, x i*y i) - (∑ i, x i)*(∑ i, y i) := by
  simp only [sub_mul, mul_sub, sum_sub_distrib, ← sum_mul, ← mul_sum, sum_const,
    card_univ, nsmul_eq_mul, hx, hy]
  ring

variable {Ω ι : Type} [Fintype Ω] [Fintype ι] [DecidableEq ι]

/-- In standardized posterior coordinates, each row of the whitening
map for the other fit has a directly computable mean squared norm.
Only the measured first and second moments of the data are required. -/
theorem gaussian_second_moment (p : Ω → ℝ) (z : ι → Ω → ℝ)
    (total : ∑ w, p w = 1) (center : ∀ i, ∑ w, p w * z i w = 0)
    (white : ∀ i j, ∑ w, p w * z i w * z j w = if i = j then 1 else 0)
    (b : ι → ℝ) (d : ℝ) :
    (∑ w, p w * (d + ∑ i, b i * z i w)^2) = d^2 + ∑ i, (b i)^2 := by
  let f := fun w => d + ∑ i, b i * z i w
  have linear (q : Ω → ℝ) :
      (∑ w, q w * f w) = (∑ w, q w) * d + ∑ i, b i * ∑ w, q w * z i w := by
    simp only [f, mul_add, sum_add_distrib, mul_sum, sum_mul]
    congr 1
    rw [sum_comm]
    exact sum_congr rfl fun i _ => sum_congr rfl fun w _ => by ring
  have mean : (∑ w, p w * f w) = d := by
    simp [linear, total, center]
  have cross (i : ι) : (∑ w, p w * f w * z i w) = b i := by
    calc
      _ = ∑ w, (p w * z i w) * f w := sum_congr rfl fun w _ => by ring
      _ = b i := by
        rw [linear (fun w => p w * z i w)]
        simp [white, center]
  calc
    _ = ∑ w, (p w * f w) * f w := sum_congr rfl fun w _ => by dsimp [f]; ring
    _ = _ := by
      rw [linear (fun w => p w * f w)]
      simp only [mean, cross, sq]

/-- The mean log-density ratio on the fitted posterior observations
equals the analytic Gaussian KL expression. Here B and d are the
linear map and offset from posterior to prior standardized coordinates.
The same calculation applies within each discrete class of a mixture. -/
theorem gaussian_fitted_kl (p : Ω → ℝ) (z : ι → Ω → ℝ)
    (total : ∑ w, p w = 1) (center : ∀ i, ∑ w, p w * z i w = 0)
    (white : ∀ i j, ∑ w, p w * z i w * z j w = if i = j then 1 else 0)
    (B : ι → ι → ℝ) (d : ι → ℝ) (logRatio : ℝ) :
    let y := fun i w => d i + ∑ j, B i j * z j w
    (∑ w, p w * (logRatio + (∑ i, ((y i w)^2 - (z i w)^2)) / 2)) =
      logRatio + (∑ i, ((d i)^2 + (∑ j, (B i j)^2) - 1)) / 2 := by
  intro y
  have square (i : ι) : ∑ w, p w * (z i w)^2 = 1 := by
    simp only [sq, ← mul_assoc, white, ↓reduceIte]
  simp only [mul_add, sum_add_distrib, ← sum_mul, total, one_mul, div_eq_mul_inv,
    ← mul_assoc, mul_sum]
  rw [sum_comm]
  congr 2
  refine sum_congr rfl fun i _ => ?_
  simp only [mul_sub, sum_sub_distrib, square, y, gaussian_second_moment p z total center white]

/-- A Gaussian score is a quadratic plus a log volume. Forming the
quotient before taking logs keeps the same difference in exact arithmetic. -/
theorem gaussian_score_gap {u v : ℝ} (hu : 0 < u) (hv : 0 < v) (a b : ℝ) :
    (a + log u)/2 - (b + log v)/2 = (a-b + log (u/v))/2 := by
  rw [log_div hu.ne' hv.ne']
  ring

end FittedGaussian

/-- Given a unit-norm row of the transform from joint to marginal
standardized innovations, the small off-diagonal energy specifies both
the log determinant contribution and the change in the diagonal. -/
theorem gaussian_innovation {d r₂ : ℝ} (hd : 0 < d) (norm : d^2 + r₂ = 1)
    (z off : ℝ) :
    let change := off - r₂ / (d + 1) * z
    (-log d) = -log (1 - r₂) / 2 ∧
    ((d*z + off)^2 - z^2) / 2 = change * (z + change/2) := by
  have diag : r₂ / (d+1) = 1-d := by
    apply (div_eq_iff (by linarith : d + 1 ≠ 0)).mpr
    linarith
  dsimp only
  constructor
  · rw [show 1 - r₂ = d^2 by linarith, Real.log_pow]
    norm_num
    ring
  · rw [diag]
    ring

/-- For a scalar target and an independent conditional completion,
factoring out the weaker source's unexplained variance avoids
subtracting a product of two near-unit explained fractions from one. -/
theorem gaussian_completion {a : ℝ} (ha : 0 ≤ a) (b : ℝ) :
    let u := exp (-2*a)
    let v := exp (-2*b)
    (-log (1 - (1-u)*(1-v))) / 2 =
      a - log (1 + (1-u)*exp (2*(a-b))) / 2 := by
  intro u v
  have hu : 0 < u := exp_pos _
  have le : u ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have pos : 0 < 1 + (1-u)*exp (2*(a-b)) :=
    add_pos_of_pos_of_nonneg zero_lt_one (mul_nonneg (sub_nonneg.mpr le) (exp_pos _).le)
  have product : v = u * exp (2*(a-b)) := by
    dsimp [v,u]
    rw [← Real.exp_add]
    congr 1
    ring
  rw [product, show 1 - (1-u)*(1-u*exp (2*(a-b))) =
      u * (1+(1-u)*exp (2*(a-b))) by ring, Real.log_mul hu.ne' pos.ne',
      show log u = -2*a from Real.log_exp _]
  ring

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

/-- Rationalizing the Hellinger difference preserves every squared term,
including cells on the boundary of the probability simplex. -/
theorem hellinger_cell {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    (x - y) / (√x + √y) = √x - √y := by
  by_cases eq : x = y
  · simp [eq]
  have nonzero : √x + √y ≠ 0 := by
    intro zero
    have left : √x = 0 := by linarith [sqrt_nonneg x, sqrt_nonneg y]
    have right : √y = 0 := by linarith
    exact eq (by rw [← sq_sqrt hx, ← sq_sqrt hy, left, right])
  apply (div_eq_iff nonzero).mpr
  rw [mul_comm (√x - √y), ← sq_sub_sq, sq_sqrt hx, sq_sqrt hy]

/-- Fitting on normalized time and undoing the scale preserves the decay
curve and multiplies the transient area by both unit scales. -/
theorem decay_scale (a b t : ℝ) {c scale : ℝ} (hc : 0 < c) (hs : 0 < scale)
    (amplitude : ℝ) :
    amplitude * (a + b * exp (-c * (t / scale))) =
      amplitude * a + amplitude * b * exp (-(c / scale) * t) ∧
    amplitude * b / (c / scale) = amplitude * scale * (b / c) := by
  have rate : 0 < c / scale := div_pos hc hs
  constructor
  · rw [mul_add, mul_assoc amplitude b]
    have h : -c * (t / scale) = -(c / scale) * t := by ring
    rw [h]
  · apply (div_eq_iff rate.ne').mpr
    rw [mul_assoc, div_mul_div_comm, mul_comm c scale, mul_div_mul_right _ _ hc.ne',
      mul_assoc, mul_div_cancel₀ _ hs.ne']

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

/-- The two-mode decay has a second-order recurrence on uniform grids.
Differences remove the constant floor without changing either root. -/
theorem decay_recurrence (w b d r s : ℝ) (k : ℕ) :
    let f := fun j : ℕ => b * r ^ j + d * s ^ j
    f (k+2) = (r+s) * f (k+1) - r*s * f k ∧
    (w + f k) - (w + f (k+1)) = b*(1-r)*r^k + d*(1-s)*s^k := by
  dsimp
  simp only [pow_succ]
  constructor <;> ring

/-- The determinant and gap formulas avoid subtracting the squares
of two nearly equal root estimates in the two-mode candidate. -/
theorem decay_roots (b d r s : ℝ) :
    let u := b + d
    let v := b*r + d*s
    let w := b*r^2 + d*s^2
    let z := b*r^3 + d*s^3
    u*w - v^2 = b*d*(r-s)^2 ∧
    u*z - v*w = (r+s)*(u*w - v^2) ∧
    u^2*(r-s)^2 = ((r+s)*u - 2*v)^2 + 4*(u*w - v^2) := by
  dsimp
  constructor
  · ring
  constructor <;> ring

end
end Nthwise

end
