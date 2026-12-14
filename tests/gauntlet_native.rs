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
