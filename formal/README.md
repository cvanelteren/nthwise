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
[AxiomAudit.lean](AxiomAudit.lean) checks all theorems in the compiled
modules, including generated lemmas, and prints dependencies for the named
results in `Nthwise`. It fails on new axioms or a proof that depends on
any axiom beyond `propext`, `Classical.choice` and `Quot.sound`. The
audit covers 127 named theorems in [Information.lean](Information.lean),
four in [IdealLattice.lean](IdealLattice.lean) and twelve in
[TemplateCounts.lean](TemplateCounts.lean). Tests check floating-point
comparisons and GPU execution for the experimental sample entropy counter.

| What is checked | Where to start |
|---|---|
| Projection of a finite law, local scores and expected entropy, MI and CMI | `regroup`, `entropy_local`, `conditional`, `mutual_information`, `conditional_mutual` |
| Finite KL on the common support and upper bounds by the target entropy | `kl_nonneg`, `entropy_projection`, `mi_bounds`, `conditionalProduct_total`, `cmi_bounds` |
| Stable KL summation, omitted product mass and the truncation bound for the sixth-degree polynomial | `klCell_nonneg`, `shifted_kl`, `sparse_kl`, `first_absent`, `missing_split`, `kl_series_bound` |
| Weighted KL assignment and the Jensen–Shannon merge cost in ePID | `assignment_order`, `js_cell` |
| Recoding, the MI chain rule, conditional independence and Markov data processing | `entropy_recode`, `mi_chain`, `cmi_zero`, `data_processing` |
| Conditional chain rules for DTC and finite-history MI rates | `dtc_insert`, `window_mi` |
| Class marginalization, independent mixture factors and label uncertainty | `projected_cmi`, `mixture_remainder`, `mixture_factor`, `posterior_surprisal` |
| Local information and the paired mean for overlapping Gaussian mixtures | `binary_log_score`, `symmetric_normal`, `paired_log_cosh` |
| Exact centered cross products | `centered_product` |
| Gaussian interactions from precision diagonals, small terms in the log ratio, local quadratic scores and the singular rank coefficient | `gaussian_delta_precision`, `gaussian_delta_remainder`, `gaussian_delta_diagonal`, `gaussian_delta_nullity` |
| Gaussian residual variance and sensitivity to errors in the covariance entries | `gaussian_variance_error`, `gaussian_precision_variance`, `gaussian_variance_positive` |
| Volume change for a Gaussian density on a linear support and its calculation from cross moments | `gaussian_support_volume`, `gaussian_cross_volume` |
| Common change of coordinates for a marginal and its conditional law, and screening of repeated measurements | `gaussian_coordinate_ratio`, `measurement_distance_filter` |
| Orthogonal innovations, least-squares optimality, averaging tied projections and preservation of both source covariance blocks in the fitted conditional product | `gaussian_residual`, `gaussian_projection_loss`, `gaussian_projection_average`, `gaussian_projection_gram`, `gaussian_product_blocks` |
| Conditional-product margins, the dependency edge and nonnegative two-source PID reconstruction | `conditionalProduct_margins`, `idep_conditional_edge`, `idep_atoms` |
| Equivalent extrema for local spectra, GID and minimum-surprisal redundancy | `complementary_extrema`, `max_contrast`, `min_contrast`, `ipm_contrast` |
| Mean complementary information in the average partial information spectrum | `pis_complement` |
| Conditional snapshot tensors, the weighted KL formula and node information at lag zero | `snapshot_mi`, `snapshot_kl`, `node_at_zero` |
| Stationarity and equality of both directions of lagged MI under detailed balance | `entropy_reindex`, `balance_stationary`, `balance_lag`, `reversible_information` |
| State elimination, propagation with common mass removed and the triangular cycle condition for detailed balance | `eliminate_state`, `insert_state`, `channel_step`, `hub_balance` |
| Information lost under deterministic grouping and the signed change in ePID conditioning | `grouping_loss`, `embedding_gap` |
| Class-conditional mixture MI bounded by label entropy and the mixed KL split | `mixture_mi_le`, `mixed_ratio` |
| TC, DTC, O, S, co-information and the two TSE formulas | `tc_insert`, `delta_eq`, `delta_specializations`, `dtc_mi_lower_bound`, `co_information_tc`, `tse_cut`, `tse_average` |
| Connected-information and order spectra, two-source PID and its CMI term | `connected_tc`, `connected_sum`, `product_conditional`, `spectrum_sum`, `two_source` |
| Reconstruction on any ranked finite downsets, uniqueness and the difference used for GID | `invert`, `reconstruct`, `unique_atoms`, `inversion_difference` |
| Product covers and inversion by subtracting along covers of order ideals | `product_cover`, `valid_cover`, `clear_step`, `inverse_covers` |
| Shared-exclusion tables and log ratios from integer weights | `event_determinant`, `event_log_ratio` |
| Marginal rescaling and maximum entropy given matching log-linear moments | `ipf_margin`, `ipf_log_moment`, `log_linear_moments`, `maxent_gap`, `connected_divergences` |
| Binary distributions fixed up to parity by their leave-one-out marginals | `binary_fibre`, `binary_boundary`, `binary_optimum` |
| Inclusion weights, strict correction at unit coverage and finite-support MI bias | `inclusion_weight`, `inclusion_probability`, `chao_coverage_one`, `chao_two_pairs`, `pt_support`, `pt_full_support` |
| Nearest-neighbor distances, open and closed balls, length units and the WKV density ratio | `lp_rescale`, `radius_events`, `squared_radius_filter`, `knn_entropy_scale`, `wkv_ratio` |
| Distances under standardization, common denominators and squared midpoint comparisons | `centered_variance`, `standardize_distance`, `common_denominator`, `squared_endpoint` |
| Exact standardized equality and a lower bound for unequal coordinates | `signed_square_eq`, `standardized_key`, `signed_square_gap` |
| Inclusive rank intervals and counting each unordered pair once in sample entropy | `initial_segment`, `rank_window`, `wrapped_interval`, `symmetric_pairs`, `count_once` |
| Spectral units and closing a periodic grid | `spectral_units`, `periodic_quadrature` |
| Certified MMI interval in Kay and Ince's Gaussian Example 4 | `kay_ince_mmi` |
| Gaussian log ratios, the scalar-target completion and averaging over the observations used to fit a Gaussian | `gaussian_innovation`, `gaussian_completion`, `gaussian_second_moment`, `gaussian_fitted_kl`, `gaussian_score_gap` |
| Geometric sums of sampled exponentials | `finite_impact`, `impact_sum` |
| Stable Hellinger differences and the effect of unit changes on exponential decay | `hellinger_cell`, `decay_scale` |
| Estimating two exponential rates from uniformly spaced observations | `decay_recurrence`, `decay_roots` |

### Scope

The finite probability proofs allow zero-weight states. Each ratio that
contributes positive weight has positive required masses. Lean's convention
for `Real.log 0` is used only in terms of weight zero. Natural logarithms
give nats. Dividing by `Real.log 2` converts information quantities to bits.

The inversion results require a strictly decreasing rank on each list of
predecessors. The accelerated inverse assumes the nodes encode all order
ideals and processes successors first. Tests independently check the
antichain order and apply the Rust inverse to every column of the incidence
matrix through four inputs and three targets. The maximum-entropy theorems
give conditions on candidate solutions.
The solver's convergence and its residual tolerances are checked numerically.
The inclusion argument uses fixed inclusion probabilities. Chao–Shen
estimates these from data, so unbiasedness of the plug-in estimator does
not follow. The geometric series requires a positive decay rate.

The proofs apply to the formulas. The Rust and Python implementations,
floating-point operations, optimization routines and statistical accuracy
are outside the Lean model.
