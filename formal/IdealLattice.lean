module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Finset.Lattice.Fold
public import Mathlib.Data.Finset.Erase
public import Mathlib.Order.Cover

/-!
The redundancy lattice is represented by downward closed sets of
join-irreducible elements. The numerical inverse subtracts across covers,
starting with the last bit of a linear extension. Here we verify the
algorithm for any finite family of order ideals in that representation.
-/
@[expose] public section

namespace Nthwise.IdealLattice

open Finset

noncomputable section

/-- Each cover in a product lattice changes one coordinate by a cover.
This specializes mathlib's result to the pair of nodes used in Φ-ID. -/
theorem product_cover {A B : Type} [PartialOrder A] [PartialOrder B] (x y : A × B) :
    x ⋖ y ↔ (x.1 ⋖ y.1 ∧ x.2 = y.2) ∨ (x.1 = y.1 ∧ x.2 ⋖ y.2) := by
  obtain ⟨a,b⟩ := x
  obtain ⟨c,d⟩ := y
  rw [Prod.mk_covBy_mk_iff]
  exact or_congr Iff.rfl and_comm

variable {ι : Type} [DecidableEq ι]

/-- Every subset closed under predecessors occurs once. -/
def represents (nodes : Finset (Finset ι)) (ground : Finset ι) (pred : ι → ι → Prop) : Prop :=
  ∀ x, x ∈ nodes ↔ x ⊆ ground ∧ ∀ i ∈ x, ∀ b, pred b i → b ∈ x

/-- Process successors before their predecessors. -/
def ordered (pred : ι → ι → Prop) : List ι → Prop
  | [] => True
  | b :: rest => b ∉ rest ∧ (∀ i ∈ rest, ¬ pred b i) ∧ ordered pred rest

/-- At this point the only bits allowed to differ are those still to process. -/
def partialZeta (nodes : Finset (Finset ι)) (bits : Finset ι) (f : Finset ι → ℝ)
    (x : Finset ι) : ℝ :=
  ∑ y ∈ nodes, if y ⊆ x ∧ x ⊆ y ∪ bits then f y else 0

def clearBit (nodes : Finset (Finset ι)) (b : ι) (g : Finset ι → ℝ) (x : Finset ι) : ℝ :=
  g x - if b ∈ x ∧ x.erase b ∈ nodes then g (x.erase b) else 0

variable {nodes : Finset (Finset ι)} {allBits bits : Finset ι} {pred : ι → ι → Prop}
    {x y : Finset ι} {b : ι}

/-- When an admissible lower node differs in the current bit, removing
that bit alone also gives an admissible node. -/
theorem valid_cover (rep : represents nodes allBits pred)
    (earlier : ∀ i ∈ bits, ¬ pred b i) (hx : x ∈ nodes) (hy : y ∈ nodes)
    (hb : b ∉ y) (h : x ⊆ y ∪ insert b bits) : x.erase b ∈ nodes := by
  obtain ⟨sub, closed⟩ := (rep x).mp hx
  apply (rep _).mpr
  refine ⟨Subset.trans (erase_subset _ _) sub, ?_⟩
  intro i hi j hj
  obtain ⟨ne, mem⟩ := mem_erase.mp hi
  refine mem_erase.mpr ⟨?_, closed i mem j hj⟩
  rintro rfl
  rcases mem_union.mp (h mem) with hiy | his
  · exact hb (((rep y).mp hy).2 i hiy j hj)
  · exact earlier i ((mem_insert.mp his).resolve_left ne) hj

/-- A subtraction acts only on nodes containing the bit. Each child
therefore still holds its value from the start of this step. -/
theorem clear_step (rep : represents nodes allBits pred) (fresh : b ∉ bits)
    (earlier : ∀ i ∈ bits, ¬ pred b i) (hx : x ∈ nodes) (f : Finset ι → ℝ) :
    clearBit nodes b (partialZeta nodes (insert b bits) f) x = partialZeta nodes bits f x := by
  have keep (y : Finset ι) : (y ⊆ x ∧ x ⊆ y ∪ bits) ↔
      (y ⊆ x ∧ x ⊆ y ∪ insert b bits) ∧ (b ∈ x → b ∈ y) := by
    constructor
    · rintro ⟨sub, h⟩
      refine ⟨⟨sub, ?_⟩, fun m => (mem_union.mp (h m)).resolve_right fresh⟩
      intro i hi
      exact mem_union.mpr ((mem_union.mp (h hi)).imp_right (fun v => mem_insert_of_mem v))
    · rintro ⟨⟨sub, h⟩, hb⟩
      refine ⟨sub, ?_⟩
      intro i hi
      rcases mem_union.mp (h hi) with yi | other
      · exact mem_union_left _ yi
      rcases mem_insert.mp other with rfl | m
      · exact mem_union_left _ (hb hi)
      · exact mem_union_right _ m
  unfold clearBit
  by_cases edge : b ∈ x ∧ x.erase b ∈ nodes
  · rw [ite_eq_left edge]
    unfold partialZeta
    rw [← sum_sub_distrib]
    apply sum_congr rfl
    intro y _
    have omitted : (y ⊆ x.erase b ∧ x.erase b ⊆ y ∪ insert b bits) ↔
        (y ⊆ x ∧ x ⊆ y ∪ insert b bits) ∧ b ∉ y := by
      constructor
      · rintro ⟨sub,h⟩
        refine ⟨⟨Subset.trans sub (erase_subset _ _), ?_⟩,
          fun m => (notMem_erase _ _) (sub m)⟩
        intro i hi
        by_cases eq : i = b
        · exact mem_union_right _ (mem_insert.mpr (.inl eq))
        exact h (mem_erase.mpr ⟨eq,hi⟩)
      · rintro ⟨⟨sub,h⟩,hb⟩
        refine ⟨?_, Subset.trans (erase_subset _ _) h⟩
        intro i hi
        exact mem_erase.mpr ⟨fun eq => hb (eq ▸ hi), sub hi⟩
    simp only [omitted, keep y, edge.1, true_implies]
    by_cases q : b ∈ y <;> simp [q]
  · rw [ite_eq_right edge, sub_zero]
    apply sum_congr rfl
    intro y hy
    simp only [keep y]
    by_cases h : y ⊆ x ∧ x ⊆ y ∪ insert b bits
    · have stay : b ∈ x → b ∈ y := by
        intro mem
        by_contra hb
        exact edge ⟨mem,valid_cover rep earlier hx hy hb h.2⟩
      rw [ite_eq_left h, ite_eq_left (And.intro h stay)]
    rw [ite_eq_right h, ite_eq_right (fun hs => h hs.1)]

/-- Inverting all covers recovers every atom from its cumulative sum. -/
theorem inverse_covers (rep : represents nodes allBits pred) (order : List ι)
    (extension : ordered pred order) (complete : order.toFinset = allBits)
    (f : Finset ι → ℝ) (hx : x ∈ nodes) :
    order.foldl (fun g b => clearBit nodes b g)
      (fun z => ∑ y ∈ nodes, if y ⊆ z then f y else 0) x = f x := by
  suffices inv : ∀ (bits : List ι), ordered pred bits → ∀ g : Finset ι → ℝ,
      (∀ z ∈ nodes, g z = partialZeta nodes bits.toFinset f z) →
      bits.foldl (fun h b => clearBit nodes b h) g x = f x by
    apply inv order extension
    intro z hz
    unfold partialZeta
    rw [complete]
    apply sum_congr rfl
    intro y _
    have h : z ⊆ y ∪ allBits := fun _ m => mem_union_right _ (((rep z).mp hz).1 m)
    simp [h]
  intro bits
  induction bits with
  | nil =>
    intro _ g hg
    rw [List.foldl_nil, hg x hx]
    simp only [List.toFinset_nil, partialZeta, union_empty]
    rw [sum_eq_single_of_mem x hx]
    · simp
    intro y _ ne
    exact ite_eq_right fun h => ne (Subset.antisymm h.1 h.2)
  | cons b rest ih =>
    rintro ⟨fresh,earlier,legal⟩ g hg
    rw [List.foldl_cons]
    apply ih legal
    intro z hz
    rw [← clear_step rep (b := b) (by simpa using fresh)
      (by simpa using earlier) hz f]
    unfold clearBit
    rw [hg z hz,List.toFinset_cons]
    split
    · rename_i h
      rw [hg _ h.2,List.toFinset_cons]
    rfl

end

end Nthwise.IdealLattice

end
