# Verified identities for nthwise

[Information.lean](Information.lean) states and proves the real-arithmetic
identities used in the [measure audit](../MEASURE_AUDIT.md). The Lean
toolchain and mathlib are pinned to 4.36.0. From this directory, with Lean
and Lake installed, run

```sh
lake exe cache get
lake build
lake env lean -DwarningAsError=true AxiomAudit.lean
```

The first build needs the packages locked in `lake-manifest.json`.
[AxiomAudit.lean](AxiomAudit.lean) checks all theorems in both compiled
modules, including generated lemmas, and prints dependencies for the named
results in `Nthwise`. It fails on new axioms or a proof that depends on
any axiom beyond `propext`, `Classical.choice` and `Quot.sound`. The
audit covers 69 named theorems in the measure audit and five in
[TemplateCounts.lean](TemplateCounts.lean) for the experimental sample entropy
counter. These five results concern exact ranks and counts. Tests check the
floating-point comparisons and GPU execution.

| What is checked | Where to start |
|---|---|
| Projection of a finite law, local scores and expected entropy, MI and CMI | `regroup`, `entropy_local`, `conditional`, `mutual_information`, `conditional_mutual` |
| Finite KL on the common support and upper bounds by the target entropy | `kl_nonneg`, `entropy_projection`, `mi_bounds`, `conditionalProduct_total`, `cmi_bounds` |
| Stable KL summation, omitted product mass and the truncation bound for the sixth-degree polynomial | `klCell_nonneg`, `shifted_kl`, `sparse_kl`, `first_absent`, `missing_split`, `kl_series_bound` |
| Recoding, the MI chain rule, conditional independence and Markov data processing | `entropy_recode`, `mi_chain`, `cmi_zero`, `data_processing` |
| Conditional snapshot tensors, the weighted KL formula and node information at lag zero | `snapshot_mi`, `snapshot_kl`, `node_at_zero` |
| Stationarity and equality of both directions of lagged MI under detailed balance | `entropy_reindex`, `balance_stationary`, `balance_lag`, `reversible_information` |
| Information lost under deterministic grouping and the signed change in ePID conditioning | `grouping_loss`, `embedding_gap` |
| Class-conditional mixture MI bounded by label entropy and the mixed KL split | `mixture_mi_le`, `mixed_ratio` |
| TC, DTC, O, S, co-information and the two TSE formulas | `delta_eq`, `delta_specializations`, `co_information_tc`, `tse_cut`, `tse_average` |
| Connected-information and order spectra, two-source PID and its CMI term | `connected_tc`, `connected_sum`, `product_conditional`, `spectrum_sum`, `two_source` |
| Reconstruction on any ranked finite downsets, uniqueness and the difference used for GID | `invert`, `reconstruct`, `unique_atoms`, `inversion_difference` |
| Maximum entropy given matching log-linear moments | `log_linear_moments`, `maxent_gap` |
| Binary distributions fixed up to parity by their leave-one-out marginals | `binary_fibre`, `binary_boundary`, `binary_optimum` |
| Inclusion weights, strict correction at unit coverage and finite-support MI bias | `inclusion_weight`, `inclusion_probability`, `chao_coverage_one`, `chao_two_pairs`, `pt_support`, `pt_full_support` |
| Nearest-neighbor distances, open and closed balls, length units and the WKV density ratio | `lp_rescale`, `radius_events`, `knn_entropy_scale`, `wkv_ratio` |
| Inclusive rank intervals and counting each unordered pair once in sample entropy | `initial_segment`, `rank_window`, `wrapped_interval`, `symmetric_pairs`, `count_once` |
| Spectral units and closing a periodic grid | `spectral_units`, `periodic_quadrature` |
| Certified MMI interval in Kay and Ince's Gaussian Example 4 | `kay_ince_mmi` |
| Geometric sums of sampled exponentials | `finite_impact`, `impact_sum` |

### Scope

The finite probability proofs allow zero-weight states. Each ratio that
contributes positive weight has positive required masses. Lean's convention
for `Real.log 0` is used only in terms of weight zero. Natural logarithms
give nats. Dividing by `Real.log 2` converts information quantities to bits.

The inversion results require a strictly decreasing rank on each list of
predecessors. Tests independently enumerate the antichains and check the
order. The maximum-entropy theorems give conditions on candidate solutions.
The solver's convergence and its residual tolerances are checked numerically.
The inclusion argument uses fixed inclusion probabilities. Chao–Shen
estimates these from data, so unbiasedness of the plug-in estimator does
not follow. The geometric series requires a positive decay rate.

The proofs apply to the formulas. The Rust and Python implementations,
floating-point operations, optimization routines and statistical accuracy
are outside the Lean model.
