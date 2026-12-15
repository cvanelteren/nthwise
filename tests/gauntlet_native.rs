//! Public Rust entry points that the Python extension does not exercise directly.
use ndarray::{Array2, array};
use nthwise::{core_math as math, discrete as d, gaussian as g, kdtree::KdTree, lattices, neural};
use num_complex::Complex64;
use std::f64::consts::{LN_2, LOG2_E};

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 2e-13 * expected.abs().max(1.0),
        "{value:e} != {expected:e}"
    );
}

#[test]
fn product_and_projection_conserve_probability() {
    let a = d::DiscreteDist::from_pairs(vec![
        (vec![8], 0.125),
        (vec![2], 0.75),
        (vec![8], 0.125),
        (vec![3], 0.0),
    ]);
    assert_eq!(a.len(), 3);
    let b = a.clean();
    assert_eq!(b.len(), 2);
    assert!(!b.is_empty());
    assert_eq!(b.get(&[8]), Some(0.25));
    assert_eq!(b.get(&[3]), None);
    let p = d::product_distribution(&b, &b);
    assert_eq!(p.len(), 4);
    assert_eq!(p.get(&[8, 2]), Some(0.1875));
    let marginals = d::get_all_marginal_distributions(&p);
    assert_eq!(marginals.len(), 3);
    for (group, law) in marginals {
        assert_eq!(law.probs.iter().sum::<f64>(), 1.0);
        if group.len() == 1 {
            assert_eq!(law.get(&[8]), b.get(&[8]));
            assert_eq!(d::marginalize_out(&group, &p).get(&[2]), b.get(&[2]));
        }
    }
    assert_eq!(d::mutual_information(&[0], &[1], &p).1, 0.0);
}

#[test]
fn local_discrete_helpers_keep_the_exceptional_state() {
    let atom = vec![vec![0], vec![1]];
    let pair = (atom.clone(), atom.clone());
    let (x, y) = ([3, 1], [2, 0]);
    for power in [53, 60, 110, 500] {
        let r = 2.0_f64.powi(-power);
        let mut rows = vec![(vec![1, 1, 1, 1], r)];
        for a in 0..=1 {
            for b in 0..=1 {
                rows.push((vec![0, a, 0, b], 0.25 * (1.0 - r)));
            }
        }
        let p = d::DiscreteDist::from_pairs(rows);
        let h = d::local_precompute_sources(&p);
        for s in &p.states[1..] {
            let excluded = s[1] == 0 && s[3] == 0;
            let pm = if excluded { LOG2_E } else { -LOG2_E };
            let sx = if excluded { LOG2_E } else { -LOG2_E / 3.0 };
            close(
                d::ipm_discrete_redundancy_pid(&atom, &x, &y, s, &h, &p) / r,
                pm,
            );
            close(
                d::ipm_discrete_redundancy_phiid(&pair, &x, &y, s, &h, &p) / r,
                pm,
            );
            close(
                d::isx_discrete_redundancy_pid(&atom, &x, &y, s, &h, &p) / r,
                sx,
            );
            close(
                d::isx_discrete_redundancy_phiid(&pair, &x, &y, s, &p) / r,
                sx,
            );
        }
        let off = [0, 0, 1, 1];
        assert_eq!(
            d::ipm_discrete_redundancy_pid(&atom, &x, &y, &off, &h, &p),
            0.0
        );
        assert_eq!(
            d::isx_discrete_redundancy_phiid(&pair, &x, &y, &off, &p),
            0.0
        );
    }
    let copy = d::DiscreteDist::from_pairs(vec![(vec![0; 4], 0.5), (vec![1; 4], 0.5)]);
    let h = d::local_precompute_sources(&copy);
    close(
        d::hmin_discrete_redundancy(&vec![vec![3, 1]], &[0; 4], &h, &copy),
        1.0,
    );
    close(d::hsx_discrete_redundancy(&atom, &[0; 4], &copy), 1.0);
    close(d::mmi_discrete_redundancy_pid(&atom, &x, &y, &copy), 1.0);
    close(d::mmi_discrete_redundancy_phiid(&pair, &x, &y, &copy), 1.0);
}

#[test]
fn representational_complexity_uses_source_sizes_and_signed_weights() {
    let a = vec![vec![0], vec![1, 2]];
    let b = vec![vec![0, 1, 2]];
    for scale in [1.0, 1e-300, 1e307] {
        let weights = [(a.clone(), 3.0 * scale), (b.clone(), -scale)];
        close(d::representational_complexity(&weights, false), 0.0);
        close(d::representational_complexity(&weights, true), 1.5);
    }
    assert!(d::representational_complexity(&[(a, 1.0), (b, -1.0)], true).is_nan());
}

#[test]
fn gaussian_event_helpers_accept_permuted_groups_and_preserve_residuals() {
    let h = [
        (vec![0, 1], array![[1e18, 0.5, 1.2e308]]),
        (vec![2], array![[0.5, 1e18, 1.2e308]]),
        (vec![0, 1, 2], array![[1e18, 1e18, 1.2e308]]),
    ]
    .into_iter()
    .collect();
    let atom = vec![vec![1, 0]];
    let product = (atom.clone(), vec![vec![0]]);
    let want = vec![0.5, 0.5, 1.2e308];
    assert_eq!(g::ipm_differential_redundancy_pid(&atom, 2, 1, &h), want);
    assert_eq!(
        g::ipm_differential_redundancy_phiid(&product, 2, 1, &h),
        want
    );
    // Only the first input is correlated with the target.
    let cov = array![[1.0, 0.0, 0.5], [0.0, 1.0, 0.0], [0.5, 0.0, 1.0]];
    let expected = -0.5 * 0.75_f64.ln();
    close(
        g::mmi_differential_redundancy_pid(&atom, &[1, 0], &[2], &cov.view()),
        expected,
    );
    close(
        g::mmi_differential_redundancy_phiid(&product, &[1, 0], &[2], &cov.view()),
        expected,
    );
}

#[test]
fn vector_inversion_recovers_large_cancellations_and_all_product_atoms() {
    let two = lattices::build_single_lattice(2).unwrap();
    let x = 2.0_f64.powi(60);
    let mut totals = vec![vec![x, -x]; 4];
    totals[two.top_idx] = vec![2.0 * x, -2.0 * x];
    totals[two.bottom_idx] = vec![1.0, -1.0];
    let partial = lattices::mobius_inversion_vec(&two, &totals);
    assert_eq!(partial[two.top_idx], [1.0, -1.0]);
    let lattice = lattices::build_product_lattice(
        &lattices::build_single_lattice(4).unwrap(),
        &lattices::build_single_lattice(3).unwrap(),
    );
    let values: Vec<_> = (0..lattice.atoms.len())
        .map(|i| vec![(i % 7) as f64 - 3.0, (i % 13) as f64 - 6.0])
        .collect();
    let mut sums = values.clone();
    for (row, descendants) in sums.iter_mut().zip(&lattice.descendants) {
        for &j in descendants {
            row[0] += values[j][0];
            row[1] += values[j][1];
        }
    }
    assert_eq!(lattices::mobius_inversion_vec(&lattice, &sums), values);
}

#[test]
fn single_knn_query_breaks_distance_ties_by_original_index() {
    let data = Array2::from_shape_fn((2, 129), |(i, j)| if i == 0 { (j % 5) as f64 } else { 0.0 });
    let tree = KdTree::from_cols(&data.view());
    assert_eq!((tree.dim(), tree.n_points()), (2, 129));
    for p in [1.3, 2.0, f64::INFINITY] {
        for k in [0, 1, 15, 51, 129, 130] {
            let (ds, ids) = tree.query_one_knn(&[0.5, 0.0], k, p);
            let mut reference: Vec<_> = (0..129).map(|i| ((data[[0, i]] - 0.5).abs(), i)).collect();
            reference.sort_by(|a, b| a.partial_cmp(b).unwrap());
            reference.truncate(k);
            assert_eq!(ds.into_iter().zip(ids).collect::<Vec<_>>(), reference);
        }
    }
}

#[test]
fn held_out_base_flow_sources_equal_gaussian_surprisals() {
    let train = array![[-1.0, 1.0], [-1.0, 5.0], [1.0, 1.0], [1.0, 5.0]];
    let eval = array![[0.0, 3.0], [2.0, 5.0]];
    let flow = neural::FlowConfig {
        num_layers: 0,
        ..Default::default()
    };
    let cfg = neural::TrainConfig {
        num_epochs: 0,
        ..Default::default()
    };
    let h = neural::local_precompute_sources(&train.view(), Some(&eval.view()), &flow, &cfg);
    assert_eq!(h.len(), 3);
    for t in 0..2 {
        let x = 0.5 * (math::LN_TWO_PI + eval[[t, 0]].powi(2));
        let y = 0.5 * (math::LN_TWO_PI + ((eval[[t, 1]] - 3.0) / 2.0).powi(2)) + LN_2;
        close(h[&vec![0]][[0, t]], x);
        close(h[&vec![1]][[0, t]], y);
        close(h[&vec![0, 1]][[0, t]], x + y);
    }
}

#[test]
fn real_and_complex_log_determinants_respect_units() {
    for s in [1e-200, 1e-14, 1.0, 1e200] {
        let a = array![[s, 5.0 * s], [0.5 * s, s]];
        let (sign, logdet) = math::slogdet(&a.view());
        close(sign, -1.0);
        let expected = 1.5_f64.ln() + 2.0 * s.ln();
        close(logdet, expected);
        // Multiply the first column by i. The determinant becomes -1.5 i s^2.
        let z = Array2::from_shape_fn((2, 2), |(i, j)| {
            if j == 0 {
                Complex64::new(0.0, a[[i, j]])
            } else {
                Complex64::new(a[[i, j]], 0.0)
            }
        });
        let (phase, logdet) = math::complex_slogdet(&z.view());
        close(phase.re, 0.0);
        close(phase.im, -1.0);
        close(logdet, expected);
    }
}

#[test]
fn linear_solutions_and_uniform_quadrature() {
    let a = array![[0.0, 2.0], [1.0, -1.0]];
    assert_eq!(
        math::solve_vec(&a.view(), &array![4.0, 1.0].view()).unwrap(),
        array![3.0, 2.0]
    );
    assert!(math::solve_vec(&a.view(), &array![1.0].view()).is_err());
    assert!(math::solve_mat(&a.view(), &Array2::eye(3).view()).is_err());
    assert_eq!(
        math::submatrix_rect(&a.view(), &[1, 0], &[1]),
        array![[-1.0], [2.0]]
    );
    for n in 3..=17 {
        let y: Vec<_> = (0..n).map(|i| (i as f64 * 0.25).powi(2)).collect();
        close(
            math::simpson_uniform(&y, 0.25),
            ((n - 1) as f64 * 0.25).powi(3) / 3.0,
        );
    }
}

#[test]
fn normal_quantiles_resolve_the_tails_and_center() {
    // Independent 400-decimal evaluations of sqrt(2) * erfinv(2p-1).
    for (p, z) in [
        (f64::from_bits(1), -38.467405617144344),
        (1e-300, -37.0470962993612),
        (1.0 - f64::EPSILON / 2.0, 8.209536151601387),
        (0.5 - f64::EPSILON / 4.0, -1.3914582123358836e-16),
    ] {
        assert!((math::norm_ppf(p) / z - 1.0).abs() < 3e-15, "p={p:e}");
    }
    assert_eq!(math::norm_ppf(0.0), f64::NEG_INFINITY);
    assert_eq!(math::norm_ppf(1.0), f64::INFINITY);
    for outside in [-0.5, 1.1, f64::NAN] {
        assert!(math::norm_ppf(outside).is_nan());
    }
    assert_eq!(math::erfc(27.2), f64::from_bits(2));
    assert_eq!(math::erfc(28.0), 0.0);
    close(math::erf(-0.25), -math::erf(0.25));
}

#[test]
fn digamma_reflection_does_not_round_away_the_fractional_part() {
    // For e small and positive, psi(-1-e) = 1/e + 1 - gamma + O(e).
    let e = f64::EPSILON;
    close(e * math::digamma(-1.0 - e), 1.0);
    close(-e * math::digamma(-1.0 + e), 1.0);
    close(math::digamma(-0.5), 2.0 + math::digamma(0.5));
    close(math::digamma(-1e14 + 0.125), 24.651715710168485);
    // The adjacent binary64 arguments on either side of the positive root.
    for (x, y) in [
        (1.4616321449683622, -9.241265521729427e-17),
        (1.4616321449683625, 1.2245374622004068e-16),
    ] {
        assert!((math::digamma(x) / y - 1.0).abs() < 2e-15);
    }
    for pole in [-2.0, 0.0, f64::NEG_INFINITY] {
        assert!(math::digamma(pole).is_nan());
    }
}

#[test]
fn normal_density_uses_the_affine_support_and_the_supplied_mean() {
    // The line (3+z, -4+2z) has length element sqrt(5) dz.
    let x = array![[3., 4., 4.], [-4., -2., 2.]];
    let c = array![[1., 2.], [2., 4.]];
    let mu = [3., -4.];
    let h = math::multivariate_normal_logpdf(&x.view(), &mu, &c.view(), true).unwrap();
    let base = -0.5 * (math::LN_TWO_PI + 5.0_f64.ln());
    close(h[0], base);
    close(h[1], base - 0.5);
    assert_eq!(h[2], f64::NEG_INFINITY);
    assert!(math::multivariate_normal_logpdf(&x.view(), &mu, &c.view(), false).is_err());
    assert!(math::multivariate_normal_logpdf(&x.view(), &mu[..1], &c.view(), true).is_err());
    let q = array![[1., 0.], [0., 4.]];
    let logp = math::multivariate_normal_logpdf(&x.view(), &mu, &q.view(), false).unwrap();
    close(logp[0], -math::LN_TWO_PI - LN_2);
    close(logp[1], logp[0] - 1.);
    let invalid = array![[1., 1.], [0., 1.]];
    assert!(math::multivariate_normal_logpdf(&x.view(), &mu, &invalid.view(), true).is_err());
    assert!(
        math::multivariate_normal_logpdf(&x.view(), &[3., f64::NAN], &q.view(), false).is_err()
    );
}

#[test]
fn knn_rates_and_static_estimators_share_input_restrictions() {
    use nthwise::knn as k;
    let data = array![[0., 1., 2., 3., 4.], [3., 1., 2., 5., 7.]];
    let x = data.view();
    for (count, p) in [(0, 1.), (usize::MAX, 1.), (1, f64::NAN), (1, 0.5)] {
        assert!(k::mutual_information(&[0], &[1], count, &x, 1, p).is_err());
        assert!(k::differential_entropy_rate(&[1], &x, count, 1, p).is_err());
        assert!(k::partial_entropy_decomposition(&x, count, None, p).is_err());
        assert!(k::partial_information_spectra(&[0], &[1], &x, count, None, "min", p, 0).is_err());
    }
    assert!(k::total_correlation(&x, 1, Some(&[0, 2]), 1).is_err());
    assert!(k::mutual_information(&[0], &[0], 1, &x, 1, 2.).is_err());
    assert!(k::differential_entropy_rate(&[2], &x, 1, 1, 2.).is_err());
    assert!(k::differential_entropy_rate(&[0], &x, 4, 1, 2.).is_err());
    assert!(k::differential_entropy_rate(&[0], &x, 3, 1, 2.).is_ok());
    assert!(k::o_information_rate(&[0], &x, 0, 1, 2.).is_err());
    assert!(k::o_information_rate(&[2], &x, 1, 1, 2.).is_err());
    assert_eq!(
        k::sample_entropy(0, &x, 2, -1.0, false, f64::INFINITY),
        f64::INFINITY
    );
    assert_eq!(
        k::sample_entropy(0, &x, 2, f64::NAN, false, f64::INFINITY),
        f64::INFINITY
    );
}

#[test]
fn sample_entropy_rejects_bad_rows_and_zero_length_templates() {
    use nthwise::knn as k;
    let data = array![[0., 1., 2., 3., 4.], [3., 1., 2., 5., 7.]];
    let x = data.view();
    for (row, len, p) in [(2, 1, 1.), (0, 0, 1.), (0, 2, 0.5), (0, 1, f64::NAN)] {
        assert!(k::sample_entropy(row, &x, len, 1., false, p).is_nan());
        assert!(k::cross_sample_entropy(0, row, &x, len, 1., p).is_nan());
        assert!(k::cross_sample_entropy(row, 0, &x, len, 1., p).is_nan());
    }
    let bad = array![[1., 2., 3.], [1., f64::NAN, 1.]];
    assert!(k::sample_entropy(1, &bad.view(), 1, 0.2, true, 2.).is_nan());
    assert!(k::cross_sample_entropy(0, 1, &bad.view(), 1, 0.2, 2.).is_nan());
    assert_eq!(k::sample_entropy(0, &x, 2, 0., false, 1.), f64::INFINITY);
    assert_eq!(k::cross_sample_entropy(0, 1, &x, 2, 0., 1.), f64::INFINITY);
}

#[test]
fn kdtree_lp_norm_is_monotonic_and_propagates_nan() {
    use nthwise::kdtree::KdTree;
    use nthwise::knn as k;

    // Exact non-monotonicity trigger: p = 1.5, x = 1.643716885653872.
    // Previously [x, 1e-300] rounded 1 ULP below [x, 0.0], causing false
    // pruning in KSG-2 and false bulk-acceptance in KSG-1.
    let x = 1.643716885653872_f64;
    let pts = array![[0.0, x, x], [0.0, 0.0, 1e-300]];
    let tree = KdTree::from_cols(&pts.view());
    let (dists, _) = tree.query_one_knn(&[0.0, 0.0], 3, 1.5);
    assert_eq!(dists[0], 0.0);
    assert!(
        dists[1] >= x && dists[2] >= x,
        "Lp norm must stay >= max coordinate: {:?}",
        dists
    );

    // KSG-1 and KSG-2 with many points at distance x must match brute force
    // without false bulk-acceptance or false subtree pruning.
    let n = 60;
    let mut data = Array2::<f64>::zeros((4, n));
    for i in 1..n {
        data[[0, i]] = x;
        data[[1, i]] = if i == 1 { 0.0 } else { 1e-300 * (i as f64) };
        data[[2, i]] = x + (i as f64) * 1e-6;
        data[[3, i]] = (i as f64) * 1e-3;
    }
    let (_, mi1) = k::mutual_information(&[0, 1], &[2, 3], 1, &data.view(), 1, 1.5).unwrap();
    let (_, mi2) = k::mutual_information(&[0, 1], &[2, 3], 1, &data.view(), 2, 1.5).unwrap();
    assert!(mi1.is_finite(), "KSG-1 MI must be finite, got {mi1}");
    assert!(mi2.is_finite(), "KSG-2 MI must be finite, got {mi2}");

    // Strict count_within_radii with radius x around [0, 0] must exclude every point at distance >= x.
    let q = array![[0.0], [0.0]];
    let strict_counts = tree.count_within_radii(&q.view(), &[x], true, true, 1.5);
    assert_eq!(strict_counts, vec![0]);

    // NaN axis must propagate in Chebyshev and Lp norms, never be silently dropped.
    let nan_pts = array![[0.0, 1.0], [0.0, f64::NAN]];
    let nan_tree = KdTree::from_cols(&nan_pts.view());
    let (d_cheb, _) = nan_tree.query_one_knn(&[0.0, 0.0], 2, f64::INFINITY);
    assert!(d_cheb.iter().any(|d| d.is_nan()));
    let (d_l2, _) = nan_tree.query_one_knn(&[0.0, 0.0], 2, 2.0);
    assert!(d_l2.iter().any(|d| d.is_nan()));
}

#[test]
fn discrete_zero_mass_states_maxent_underflow_and_empty_edges() {
    use nthwise::discrete::{self as d, DiscreteDist};

    // An off-grid 0.0-mass state must not break exact independence in MI or CMI.
    let dist = DiscreteDist::from_pairs(vec![
        (vec![0, 0, 0], 0.25),
        (vec![0, 1, 0], 0.25),
        (vec![1, 0, 0], 0.25),
        (vec![1, 1, 0], 0.25),
        (vec![9, 9, 0], 0.0),
    ]);
    assert_eq!(d::mutual_information(&[0], &[1], &dist).1, 0.0);
    assert_eq!(d::conditional_mutual_information(&[0], &[1], &[2], &dist).1, 0.0);

    // local_precompute_sources skips 0.0-mass states just like shannon_entropy.
    let sources = d::local_precompute_sources(&dist);
    assert!(!sources.contains_key(&vec![9, 9, 0]));
    assert_eq!(sources.len(), 4);

    // MaxEnt project_log underflow (r = 1e-165 -> ~r^2 = 1e-330 < MIN_SUBNORMAL)
    // must not crash connected_information.
    let r = 1e-165_f64;
    let rare = DiscreteDist::from_pairs(vec![
        (vec![0, 0, 0, 0], 0.25),
        (vec![0, 0, 1, 1], 0.25),
        (vec![1, 1, 0, 0], 0.25),
        (vec![1, 1, 1, 1], 0.25 - r),
        (vec![0, 1, 0, 1], r),
    ]);
    let profile = d::connected_information(&rare, None).unwrap();
    assert_eq!(profile.len(), 3);
    assert!(profile.iter().all(|v| v.is_finite() && *v >= -1e-12));
    let tc = d::total_correlation(&rare).1;
    close(profile.iter().sum::<f64>(), tc);

    // Zero-variable description_complexity returns 0.0, not 0/0 = NaN.
    let zero_var = DiscreteDist::from_pairs(vec![(vec![], 1.0)]);
    let (_, dc) = d::description_complexity(&zero_var);
    assert_eq!(dc, 0.0);

    // 1-row Lempel-Ziv total correlation returns 0.0 (matching delta_k).
    let one_row = array![[0_i64, 1, 0, 1, 1, 0]];
    assert_eq!(d::lempel_ziv_total_correlation(&one_row.view()), 0.0);

    // alpha_subsets exact enumeration cap avoids O(num_samples) hang on small n.
    let tiny = DiscreteDist::from_pairs(vec![
        (vec![0, 0, 0, 0], 0.5),
        (vec![1, 1, 1, 1], 0.5),
    ]);
    let res = d::alpha_synergistic_entropy(&tiny, 2, Some(10_000_000), "min", 0).unwrap();
    assert_eq!(res.len(), 2);
}

#[test]
fn epid_subnormal_alpha_stays_finite_and_merges_cleanly() {
    use nthwise::epid;

    // Subnormal alpha = 5e-324 previously underflowed js_cell / divergence
    // denominators to 0.0, producing +inf and preventing a zero-loss merge.
    let source: Vec<i64> = vec![0, 1, 0, 1, 0, 1, 0, 1];
    let target: Vec<i64> = vec![0, 1, 0, 1, 1, 0, 1, 0];
    let rem = array![[0_i64, 0, 1, 1, 2, 2, 3, 3]];
    let alpha = f64::from_bits(1);
    let res = epid::acib_embedding(&source, &target, &rem.view(), 4, 2, alpha, 0.05, 20).unwrap();
    assert_eq!(res.k_realized, 2);
    assert!(res.cmi_full.is_finite() && res.cmi_embedded.is_finite());
    assert!(res.relative_cmi_loss.is_finite());
}

#[test]
fn neural_extreme_kl_shift_early_stopping_and_grad_clip() {
    use nthwise::neural::{self, FlowConfig, NormalizingFlow, TrainConfig};

    // Two flows whose mean difference overflows f64::MAX must still produce finite KL.
    let mut post_data = Array2::<f64>::zeros((64, 1));
    let mut prior_data = Array2::<f64>::zeros((64, 1));
    for i in 0..64 {
        let z = (i as f64 - 31.5) / 16.0;
        post_data[[i, 0]] = 1.0e308 + z * 1.0e307;
        prior_data[[i, 0]] = -1.0e308 + z * 1.0e307;
    }
    let fcfg = FlowConfig {
        num_layers: 1,
        hidden_features: 4,
        dropout_probability: 0.0,
        seed: 7,
    };
    let tcfg = TrainConfig {
        batch_size: 32,
        lr: 1e-3,
        num_epochs: 2,
        weight_decay: 0.0,
        convergence_threshold: 0.0,
        alpha: 0.1,
        verbose: false,
        seed: 7,
    };
    let mut f_post = NormalizingFlow::new(1, 0, &fcfg);
    let mut f_prior = NormalizingFlow::new(1, 0, &fcfg);
    f_post.train(&post_data.view(), None, &tcfg);
    f_prior.train(&prior_data.view(), None, &tcfg);
    let (ptw, kl) = neural::kullback_leibler_divergence(&f_post, &f_prior, 64, 11).unwrap();
    assert!(kl.is_finite(), "expected finite KL, got {kl}");
    assert!(ptw.iter().all(|v| v.is_finite()));

    // alpha in {0.0, 1.0} with positive convergence_threshold must not stop at epoch 0.
    let x = Array2::from_shape_fn((80, 2), |(i, j)| {
        let t = (i as f64) * 0.13 + (j as f64) * 0.7;
        t.sin() + 0.25 * (2.0 * t).cos()
    });
    for alpha in [0.0, 1.0] {
        let mut f_early = NormalizingFlow::new(2, 0, &fcfg);
        let mut f_full = NormalizingFlow::new(2, 0, &fcfg);
        let cfg_early = TrainConfig {
            num_epochs: 12,
            convergence_threshold: 10.0,
            alpha,
            ..tcfg.clone()
        };
        let cfg_full = TrainConfig {
            num_epochs: 12,
            convergence_threshold: 0.0,
            alpha,
            ..tcfg.clone()
        };
        f_early.train(&x.view(), None, &cfg_early);
        f_full.train(&x.view(), None, &cfg_full);
        assert_eq!(f_early.log_prob(&x.view(), None), f_full.log_prob(&x.view(), None));
    }
}

#[test]
fn gaussian_knn_mixed_and_impact_edge_invariants() {
    use ndarray::Array3;
    use nthwise::{gaussian as g, impact, knn as k, mixed};

    // Gaussian MMI propagates NaN (MI(0;2)=NaN, MI(1;2)=0.0) and rejects empty atom.
    let bad_cov = array![[1.0, 2.0, 2.0], [2.0, 1.0, 0.0], [2.0, 0.0, 1.0]];
    assert!(g::mmi_differential_redundancy_pid(&vec![vec![0], vec![1]], &[0, 1], &[2], &bad_cov.view()).is_nan());
    assert!(g::mmi_differential_redundancy_pid(&vec![], &[0, 1], &[2], &Array2::eye(3).view()).is_nan());
    assert!(g::mmi_differential_redundancy_phiid(
        &(vec![vec![0]], vec![vec![0]]),
        &[0],
        &[1],
        &bad_cov.view(),
    )
    .is_nan());

    // Welch rates must detect trailing NaN beyond the last segment (n=7, nperseg=4 -> 2 segs cover 0..6).
    let mut sig = Array2::from_shape_fn((2, 7), |(r, t)| ((t + r + 1) as f64).sin());
    sig[[0, 6]] = f64::NAN;
    let (_, rate) = g::differential_entropy_rate(&[0], &sig.view(), 1.0, 4);
    assert!(rate.is_nan());

    // TSE, co_information, description_complexity, maxent symmetry, and SA parameter validation.
    let neg_1x1 = array![[-1.0]];
    assert!(g::tse_complexity(10, &neg_1x1.view(), 0).is_nan());
    let rect = array![[1.0, 0.0]];
    assert!(g::tse_complexity(10, &rect.view(), 0).is_nan());
    assert!(g::co_information(&bad_cov.view(), Some(&[])).is_nan());
    assert_eq!(g::co_information(&Array2::eye(2).view(), Some(&[])), 0.0);
    assert_eq!(g::description_complexity(&Array2::eye(2).view(), Some(&[])), 0.0);
    let asym = array![[1.0, 0.3], [0.3 + 1e-13, 1.0]];
    let maxent = g::constrained_maximum_entropy_covariance(&asym.view(), None, Some(2), 50, 1e-10).unwrap();
    assert_eq!(maxent[[0, 1]], maxent[[1, 0]]);
    assert!(g::simulated_annealing_with_fn(
        &rect.view(),
        |_, _| Ok(0.0),
        1,
        1.0,
        0.5,
        0.1,
        5,
        3,
        1e-3,
        0,
    )
    .is_err());
    assert!(g::simulated_annealing_with_fn(
        &Array2::eye(3).view(),
        |_, _| Ok(0.0),
        1,
        1.0,
        0.5,
        0.1,
        0,
        3,
        1e-3,
        0,
    )
    .is_err());
    assert!(g::simulated_annealing_with_fn(
        &Array2::eye(3).view(),
        |_, _| Ok(0.0),
        1,
        1.0,
        0.5,
        0.1,
        5,
        0,
        1e-3,
        0,
    )
    .is_err());

    // KNN KL / GID / PKL reject non-finite prior/posterior; description_complexity([]) == 0.
    let ok_knn = array![[0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 2.0, 5.0]];
    let mut bad_knn = ok_knn.clone();
    bad_knn[[1, 3]] = f64::NAN;
    assert!(k::kullback_leibler_divergence(&ok_knn.view(), &bad_knn.view(), 1, f64::INFINITY).is_err());
    assert!(k::generalized_information_decomposition(&[0, 1], &ok_knn.view(), &bad_knn.view(), 1, f64::INFINITY).is_err());
    assert!(k::partial_kullback_leibler_spectra(&ok_knn.view(), &bad_knn.view(), 1, None, None, "min", f64::INFINITY, 0).is_err());
    assert_eq!(k::description_complexity(&ok_knn.view(), 1, Some(&[])).1, 0.0);

    // Mixed rejects non-finite continuous_vars across all estimators & shortcuts.
    let d_ok = array![[0_i64, 0, 1, 1]];
    assert!(mixed::shannon_entropy(&d_ok.view(), &bad_knn.view(), "knn", 1).is_err());
    assert!(mixed::subset_entropy(&[0], &d_ok.view(), &bad_knn.view(), "gaussian", 1).is_err());
    assert!(mixed::kullback_leibler_divergence(&d_ok.view(), &ok_knn.view(), &d_ok.view(), &bad_knn.view(), "knn", 1).is_err());

    // Impact: 0-row matrix validates model/horizon, 0-mass snapshot is validated, lag-0 checks continuous finiteness.
    let empty_curves = Array2::<f64>::zeros((0, 3));
    assert!(impact::fit_information_decay_matrix(&empty_curves.view(), &[0.0, 1.0, 2.0], "bogus", "infinite").is_err());
    assert!(impact::fit_information_decay_matrix(&empty_curves.view(), &[0.0, 1.0, 2.0], "single_exp", "bogus").is_err());
    let good_t = Array3::from_elem((1, 1, 2), 0.5);
    let bad_t = Array3::from_elem((1, 1, 2), f64::NAN);
    assert!(impact::mutual_information_decay_from_conditional(&[good_t.view(), bad_t.view()], &[1.0, 0.0]).is_err());
    assert!(impact::mixed_information_decay(
        &d_ok.view(),
        &bad_knn.view(),
        &[0],
        Some(&[0]),
        Some(&[0]),
        "node_to_system",
        "gaussian",
        1,
    )
    .is_err());
}

#[test]
fn round2_core_math_and_kdtree_invariants() {
    use nthwise::core_math as cm;
    use nthwise::kdtree::KdTree;
    use num_complex::Complex64;

    // A3: cov_matrix / row_center is exact and permutation-invariant under catastrophic cancellation.
    let v1 = array![[100.0, 1e19, -1e19]];
    let v2 = array![[1e19, -1e19, 100.0]];
    let v3 = array![[1e19, 100.0, -1e19]];
    let c1 = cm::cov_matrix(&v1.view(), 0.0)[[0, 0]];
    let c2 = cm::cov_matrix(&v2.view(), 0.0)[[0, 0]];
    let c3 = cm::cov_matrix(&v3.view(), 0.0)[[0, 0]];
    assert!((c1 - c2).abs() <= 1e-12 * c1.abs());
    assert!((c1 - c3).abs() <= 1e-12 * c1.abs());

    // A4: slogdet, complex_slogdet, and jacobi_symmetric_eigen propagate NaN/non-finite.
    let nan_real = array![[f64::NAN, 0.0], [0.0, 1.0]];
    let (s, ld) = cm::slogdet(&nan_real.view());
    assert!(s.is_nan() && ld.is_nan());
    let nan_cplx = array![
        [Complex64::new(f64::NAN, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)]
    ];
    let (cs, cld) = cm::complex_slogdet(&nan_cplx.view());
    assert!(cs.re.is_nan() && cld.is_nan());
    let (ev, evec) = cm::jacobi_symmetric_eigen(&nan_real.view());
    assert!(ev.iter().all(|v| v.is_nan()));
    assert!(evec.iter().all(|v| v.is_nan()));
    let inf_real = array![[f64::INFINITY, 0.0], [0.0, 1.0]];
    let (ev_inf, _) = cm::jacobi_symmetric_eigen(&inf_real.view());
    assert!(ev_inf.iter().all(|v| v.is_nan()));

    // A5: rankdata_average propagates NaN.
    let ranks = cm::rankdata_average(&[1.0, f64::NAN, 2.0]);
    assert!(ranks.iter().all(|v| v.is_nan()));

    // C12: Euclidean KD-tree distances have no subnormal-square jump at d=512 near 1e-155..1e-153.
    let d = 512;
    let mut pts1 = Array2::<f64>::zeros((d, 2));
    let mut pts2 = Array2::<f64>::zeros((d, 2));
    for i in 0..d {
        pts1[[i, 1]] = 1e-155;
        pts2[[i, 1]] = 1e-153;
    }
    let origin = vec![0.0; d];
    let d1 = KdTree::from_cols(&pts1.view()).query_one_knn(&origin, 2, 2.0).0[1];
    let d2 = KdTree::from_cols(&pts2.view()).query_one_knn(&origin, 2, 2.0).0[1];
    assert!((d1 / ((d as f64).sqrt() * 1e-155) - 1.0).abs() < 1e-12);
    assert!((d2 / ((d as f64).sqrt() * 1e-153) - 1.0).abs() < 1e-12);
    assert!(d1 < d2);
}

#[test]
fn round2_gaussian_knn_mixed_impact_discrete_neural_epid() {
    use nthwise::{impact, knn as k, mixed};

    // B6: Welch rates return NaN on invalid fs (0, negative, NaN, inf) instead of finite from refine.
    let ts = Array2::from_shape_fn((2, 64), |(r, t)| ((t as f64) * 0.2 + r as f64).sin());
    for bad_fs in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let (bins, avg) = g::differential_entropy_rate(&[0, 1], &ts.view(), bad_fs, 16);
        assert!(avg.is_nan() && bins.iter().all(|v| v.is_nan()));
        let (mbins, mavg) = g::mutual_information_rate(&[0], &[1], &ts.view(), bad_fs, 16);
        assert!(mavg.is_nan() && mbins.iter().all(|v| v.is_nan()));
    }

    // B8: Gaussian IPS handles small valid asymmetry and full-pair singular cliques.
    let mut asym = array![[1.0, 0.5, 0.2], [0.5 + 1e-11, 1.0, 0.3], [0.2, 0.3, 1.0]];
    let fit = g::constrained_maximum_entropy_covariance(
        &asym.view(),
        Some(&[vec![0, 1], vec![1, 2]]),
        None,
        500,
        1e-12,
    )
    .unwrap();
    assert_eq!(fit[[0, 1]], fit[[1, 0]]);
    asym = array![[1.0, 1.0], [1.0, 1.0]];
    let fit_sing = g::constrained_maximum_entropy_covariance(
        &asym.view(),
        Some(&[vec![0, 1]]),
        None,
        100,
        1e-8,
    )
    .unwrap();
    assert_eq!(fit_sing, asym);

    // B9: irreducible_synergy handles singular PSD covariances with finite negative O-information.
    // (X0, X1, X0+X1+0.1*Z) is strongly synergistic (O < 0); independent copy (X3, X4=X3) gives TC = +inf
    // while keeping O(0,1,2,3,4) = O(0,1,2) < 0.
    let b_syn = array![
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.1, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let cov_syn = b_syn.dot(&b_syn.t());
    let o_val = g::o_information(&cov_syn.view(), None);
    assert!(o_val.is_finite() && o_val < 0.0);
    assert_eq!(g::total_correlation(&cov_syn.view(), None), f64::INFINITY);
    assert!(g::irreducible_synergy(&cov_syn.view(), &[0, 1, 2, 3, 4]).is_ok());

    // B10: singular 4-variable co_information matches the universal SPD-perturbation limit.
    let b_copy = array![
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 0.8, 0.0],
        [0.2, 0.3, 0.9],
    ];
    let cov_copy = b_copy.dot(&b_copy.t());
    let coi_4 = g::co_information(&cov_copy.view(), None);
    let coi_3 = g::co_information(&cov_copy.view(), Some(&[0, 2, 3]));
    assert!((coi_4 - coi_3).abs() < 1e-12);

    let mut cov_zero_var = cov_copy.clone();
    for j in 0..4 {
        cov_zero_var[[3, j]] = 0.0;
        cov_zero_var[[j, 3]] = 0.0;
    }
    assert_eq!(g::co_information(&cov_zero_var.view(), None), 0.0);

    let b_4way = array![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    assert_eq!(
        g::co_information(&b_4way.dot(&b_4way.t()).view(), None),
        f64::INFINITY
    );

    let b_two_copies = array![[1.0, 0.0], [1.0, 0.0], [0.6, 0.8], [0.6, 0.8]];
    assert!(g::co_information(&b_two_copies.dot(&b_two_copies.t()).view(), None).is_nan());

    // C13 & C11: sample_entropy checks NaN before short-length return, handles r = +inf.
    let short_nan = array![[f64::NAN, 1.0], [1.0, 2.0]];
    assert!(k::sample_entropy(0, &short_nan.view(), 2, 0.2, true, f64::INFINITY).is_nan());
    assert!(k::cross_sample_entropy(0, 1, &short_nan.view(), 2, 0.2, f64::INFINITY).is_nan());
    let line5 = array![[0.0, 1.0, 2.0, 3.0, 4.0]];
    let se_inf = k::sample_entropy(0, &line5.view(), 2, f64::INFINITY, true, f64::INFINITY);
    assert!(se_inf.is_finite() && se_inf.abs() < 1e-12);

    // D14: cross-scale mixed Gaussian KL returns +inf, not NaN.
    let d_lbl = array![[0_i64, 0, 0, 0, 1, 1, 1, 1]];
    let c_post = array![[1e200, 1.01e200, 0.99e200, 1.02e200, -1e200, -1.01e200, -0.99e200, -1.02e200]];
    let c_prior = array![[1e-200, 1.01e-200, 0.99e-200, 1.02e-200, -1e-200, -1.01e-200, -0.99e-200, -1.02e-200]];
    let (ptw_kl, avg_kl) = mixed::kullback_leibler_divergence(
        &d_lbl.view(),
        &c_post.view(),
        &d_lbl.view(),
        &c_prior.view(),
        "gaussian",
        1,
    )
    .unwrap();
    assert_eq!(avg_kl, f64::INFINITY);
    assert!(ptw_kl.iter().all(|&v| v == f64::INFINITY));

    // E17: impact pt_bayescount at nt=1e9 avoids cancellation collapse.
    let uniform100 = vec![0.01; 100];
    let bc = impact::pt_bayescount(&uniform100, 1_000_000_000);
    assert!((bc - 100.0).abs() < 1e-6);

    // E18: discrete connected_information has exact 0.0 on independent binary variables.
    let indep = d::DiscreteDist::from_pairs(vec![
        (vec![0, 0, 0], 0.125),
        (vec![0, 0, 1], 0.125),
        (vec![0, 1, 0], 0.125),
        (vec![0, 1, 1], 0.125),
        (vec![1, 0, 0], 0.125),
        (vec![1, 0, 1], 0.125),
        (vec![1, 1, 0], 0.125),
        (vec![1, 1, 1], 0.125),
    ]);
    let ci = d::connected_information(&indep, Some(3)).unwrap();
    assert!(ci.iter().all(|&v| v == 0.0));

    // N2, N3, N5, W8: neural subnormal normalizer, cross-scale +inf surprisal, empty MI symmetry.
    let fc0 = nthwise::neural::FlowConfig {
        num_layers: 0,
        hidden_features: 4,
        dropout_probability: 0.0,
        seed: 0,
    };
    let tc0 = nthwise::neural::TrainConfig {
        num_epochs: 0,
        ..Default::default()
    };
    let tiny = array![[0.0], [f64::from_bits(1)]];
    let (h_tiny, avg_tiny, _) =
        nthwise::neural::differential_entropy(&[0], &tiny.view(), None, &fc0, &tc0);
    assert!(avg_tiny.is_finite() && h_tiny.iter().all(|v| v.is_finite()));

    let fc1 = nthwise::neural::FlowConfig {
        num_layers: 1,
        hidden_features: 4,
        dropout_probability: 0.0,
        seed: 0,
    };
    let tr = Array2::from_shape_fn((20, 2), |(i, j)| {
        let v = ((i as f64) * 0.37 + j as f64).sin();
        if j == 0 { v * 1e-200 } else { v }
    });
    let te = array![[1e200, 0.0]];
    let (h_cross, avg_cross, _) =
        nthwise::neural::differential_entropy(&[0, 1], &tr.view(), Some(&te.view()), &fc1, &tc0);
    assert_eq!(h_cross[0], f64::INFINITY);
    assert_eq!(avg_cross, f64::INFINITY);

    assert_eq!(
        nthwise::neural::description_complexity(&[], &tr.view(), None, &fc0, &tc0).1,
        0.0
    );
    assert_eq!(
        nthwise::neural::mutual_information(&[], &[0], &tr.view(), None, &fc1, &tc0).1,
        0.0
    );
    assert_eq!(
        nthwise::neural::mutual_information(&[0], &[], &tr.view(), None, &fc1, &tc0).1,
        0.0
    );

    // E1: ePID MMI non-negative synergy when I_S << I_E = I_{SE}.
    let mut s_row = Vec::with_capacity(4008);
    let mut y_row = Vec::with_capacity(4008);
    s_row.extend(std::iter::repeat_n(0_i64, 1003));
    y_row.extend(std::iter::repeat_n(0_i64, 1003));
    s_row.extend(std::iter::repeat_n(0_i64, 1001));
    y_row.extend(std::iter::repeat_n(1_i64, 1001));
    s_row.extend(std::iter::repeat_n(1_i64, 1001));
    y_row.extend(std::iter::repeat_n(0_i64, 1001));
    s_row.extend(std::iter::repeat_n(1_i64, 1003));
    y_row.extend(std::iter::repeat_n(1_i64, 1003));
    let mut data_epid = Array2::<i64>::zeros((3, 4008));
    for t in 0..4008 {
        data_epid[[0, t]] = s_row[t];
        data_epid[[1, t]] = y_row[t];
        data_epid[[2, t]] = y_row[t];
    }
    let res = nthwise::epid::epid_pair(
        &data_epid.view(),
        0,
        1,
        None,
        None,
        "mmi",
        12,
        2,
        0.5,
        0.05,
        40,
        None,
    )
    .unwrap();
    assert!(res.synergistic >= 0.0);
    assert!(res.synergistic < 1e-15);
}

#[test]
fn gaussian_borderline_spd_disconnected_and_weak_co_info() {
    let h = 2.0_f64.powi(-26);
    let h2 = h * h;
    let b = array![[1.0, 0.0, 0.0], [1.0, h, 0.0], [0.0, 1.0, 1.0]];
    let c3 = b.dot(&b.t());
    let mut signs = Array2::<f64>::zeros((3, 8));
    for t in 0..8 {
        signs[[0, t]] = if (t & 1) == 0 { -1.0 } else { 1.0 };
        signs[[1, t]] = if (t & 2) == 0 { -1.0 } else { 1.0 };
        signs[[2, t]] = if (t & 4) == 0 { -1.0 } else { 1.0 };
    }
    let x3 = b.dot(&signs);
    let o3_ref = 0.5 * ((1.0 + h2) / (2.0 + h2)).ln();
    let tc3_ref = 0.5 * ((1.0 + h2).ln() + 2.0_f64.ln() - h2.ln());
    assert!((g::o_information(&c3.view(), None) - o3_ref).abs() < 1e-11);
    assert!((g::co_information(&c3.view(), None) - o3_ref).abs() < 1e-11);
    assert!((g::total_correlation(&c3.view(), None) - tc3_ref).abs() < 1e-11);

    // 17-variable identity padding and 18-variable 6-block Kronecker sum.
    let mut c17 = Array2::<f64>::eye(17);
    let mut x17 = Array2::<f64>::zeros((17, 8));
    for i in 0..3 {
        for j in 0..3 {
            c17[[i, j]] = c3[[i, j]];
        }
        for t in 0..8 {
            x17[[i, t]] = x3[[i, t]];
        }
    }
    assert!((g::total_correlation(&c17.view(), None) - tc3_ref).abs() < 1e-11);
    assert!((g::o_information(&c17.view(), None) - o3_ref).abs() < 1e-11);
    let loc17 = g::local_o_information(&x17.view(), Some(&c17.view()), None).unwrap();
    assert!((loc17.mean().unwrap() - o3_ref).abs() < 1e-11);

    let blocks = 6usize;
    let mut c18 = Array2::<f64>::zeros((3 * blocks, 3 * blocks));
    let mut x18 = Array2::<f64>::zeros((3 * blocks, 8));
    for blk in 0..blocks {
        for i in 0..3 {
            for j in 0..3 {
                c18[[3 * blk + i, 3 * blk + j]] = c3[[i, j]];
            }
            for t in 0..8 {
                x18[[3 * blk + i, t]] = x3[[i, t]];
            }
        }
    }
    assert!((g::o_information(&c18.view(), None) - (blocks as f64) * o3_ref).abs() < 1e-10);
    let loc18 = g::local_o_information(&x18.view(), Some(&c18.view()), None).unwrap();
    assert!((loc18.mean().unwrap() - (blocks as f64) * o3_ref).abs() < 1e-10);

    // Weak 4-way equicorrelation (r=1e-8, 1e-16), m=4097 zeros, and mixed weak-bridge family.
    for r in [1e-8_f64, 1e-16_f64] {
        let mut cov = Array2::from_elem((4, 4), r);
        for i in 0..4 {
            cov[[i, i]] = 1.0;
        }
        let g_ref = 3.0 * r.powi(4) - 12.0 * r.powi(5) + 40.0 * r.powi(6);
        let g_val = g::co_information(&cov.view(), None);
        assert!((g_val - g_ref).abs() <= 1e-11 * g_ref.abs());
        let pts = array![
            [0.0, 1.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ];
        let loc = g::local_co_information(&pts.view(), Some(&cov.view()), None).unwrap();
        assert!((loc[[0, 0]] - g_ref).abs() <= 1e-11 * g_ref.abs());
        let axis_ref = 3.0 * r.powi(5);
        assert!((loc[[0, 1]] - axis_ref).abs() <= 1e-6 * axis_ref.abs());
    }
    let mut cov_e8 = Array2::from_elem((4, 4), 1e-8);
    for i in 0..4 {
        cov_e8[[i, i]] = 1.0;
    }
    let zeros_4097 = Array2::<f64>::zeros((4, 4097));
    let loc_4097 = g::local_co_information(&zeros_4097.view(), Some(&cov_e8.view()), None).unwrap();
    let ref_e8 = 3.0e-32 - 12.0e-40 + 40.0e-48;
    assert!(loc_4097.iter().all(|&v| (v - ref_e8).abs() <= 1e-11 * ref_e8));

    // Mixed strong-block + weak-bridge (rho_01=0.41, other edges ~1e-8) local agrees with global.
    let mut mixed = Array2::from_elem((4, 4), 1e-8);
    for i in 0..4 {
        mixed[[i, i]] = 1.0;
    }
    mixed[[0, 1]] = 0.41;
    mixed[[1, 0]] = 0.41;
    let g_mix = g::co_information(&mixed.view(), None);
    let x_mix = array![[0.0, 0.7, -0.7], [0.0, -0.4, 0.4], [0.0, 0.5, -0.5], [0.0, -0.9, 0.9]];
    let loc_mix = g::local_co_information(&x_mix.view(), Some(&mixed.view()), None).unwrap();
    assert!((loc_mix[[0, 0]] - g_mix).abs() <= 1e-10 * g_mix.abs());
    assert!((loc_mix[[0, 1]] - loc_mix[[0, 2]]).abs() <= 1e-10 * loc_mix[[0, 1]].abs());
}
