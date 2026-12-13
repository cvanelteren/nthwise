//! Spectra from local (cross-)entropies. The estimator only fits the
//! complements drawn for this order, even when two laws are compared.
use crate::core_math::{CompensatedSum, alpha_subsets, check_subset_size, compensated_sum};
use ndarray::Array2;
use rustc_hash::FxHashMap;

pub(crate) type Scores = Vec<CompensatedSum>;

pub(crate) fn scores(row: Array2<f64>) -> Scores {
    row.into_iter().map(CompensatedSum::from).collect()
}

pub(crate) fn row(values: Scores) -> Array2<f64> {
    ndarray::Array1::from_iter(values.into_iter().map(CompensatedSum::total))
        .insert_axis(ndarray::Axis(0))
}
type Output = Result<(Array2<f64>, Vec<f64>), String>;

#[derive(PartialEq)]
enum Definition {
    Min,
    Max,
    Mean,
}

pub(crate) struct Spectrum<'a> {
    ids: &'a [usize],
    samples: usize,
    budget: Option<usize>,
    definition: Definition,
    seed: u64,
}

impl<'a> Spectrum<'a> {
    pub(crate) fn new(
        ids: &'a [usize],
        samples: usize,
        budget: Option<usize>,
        definition: &str,
        seed: u64,
    ) -> Result<Self, String> {
        if ids.is_empty() || samples == 0 {
            return Err("Entropy spectra require at least one variable and one observation".into());
        }
        if budget == Some(0) {
            return Err("num_samples must be positive".into());
        }
        let definition = match definition {
            "min" => Definition::Min,
            "max" => Definition::Max,
            "avg" => Definition::Mean,
            _ => return Err("The optional definitions are 'min', 'max', or 'avg'.".into()),
        };
        Ok(Self {
            ids,
            samples,
            budget,
            definition,
            seed,
        })
    }

    fn zero(&self) -> Scores {
        vec![CompensatedSum::default(); self.samples]
    }

    // min_S h(S|C) = h(full) - max_C h(C). The opposite extremum
    // applies for max. Compute the extrema separately for each law,
    // with an identical draw of complements, in the original row order.
    fn complements<const L: usize>(
        &self,
        order: usize,
        seed: u64,
        score: &mut impl FnMut(&[usize]) -> Result<[Scores; L], String>,
    ) -> Result<[Scores; L], String> {
        let n = self.ids.len();
        if order == n {
            return score(&[]);
        }
        let subsets = alpha_subsets(n, order, self.budget, seed);
        let mut agg = std::array::from_fn(|_| self.zero());
        let mut ids = Vec::with_capacity(n - order);
        for (i, selected) in subsets.iter().enumerate() {
            ids.clear();
            let mut selected = selected.iter().copied().peekable();
            for (p, &id) in self.ids.iter().enumerate() {
                if selected.next_if_eq(&p).is_none() {
                    ids.push(id);
                }
            }
            for (j, values) in score(&ids)?.into_iter().enumerate() {
                if i == 0 {
                    agg[j] = values;
                } else {
                    for (prev, v) in agg[j].iter_mut().zip(values) {
                        match self.definition {
                            Definition::Mean => *prev += v,
                            Definition::Min if v.difference(*prev) > 0.0 => *prev = v,
                            Definition::Max if v.difference(*prev) < 0.0 => *prev = v,
                            _ => {}
                        }
                    }
                }
            }
        }
        if self.definition == Definition::Mean {
            for v in agg.iter_mut().flatten() {
                *v = v.divided(subsets.len() as f64);
            }
        }
        Ok(agg)
    }

    pub(crate) fn alpha(
        &self,
        order: usize,
        mut entropy: impl FnMut(&[usize]) -> Result<Scores, String>,
    ) -> Result<(Array2<f64>, f64), String> {
        let n = self.ids.len();
        if order == 0 || order > n {
            return Err(format!("alpha must be in 1..={n}, got {order}"));
        }
        if self.budget.is_none() {
            check_subset_size(n, Some(order))?;
        }
        let mut values = entropy(self.ids)?;
        if order < n {
            let [rest] = self.complements(order, self.seed, &mut |s| Ok([entropy(s)?]))?;
            for (v, c) in values.iter_mut().zip(rest) {
                *v += -c;
            }
        }
        let values = row(values);
        let avg = compensated_sum(values.iter().copied()) / self.samples as f64;
        Ok((values, avg))
    }

    // A_k - A_(k-1) = reduced h(C_(k-1)) - reduced h(C_k).
    // C_0 is the full group. C_n is empty, with h(C_n,Y) = h(Y)
    // for the second score in an information spectrum.
    fn bins<const L: usize>(
        &self,
        mut score: impl FnMut(&[usize]) -> Result<[Scores; L], String>,
    ) -> Output {
        let n = self.ids.len();
        if self.budget.is_none() {
            check_subset_size(n, None)?;
        }
        let mut prev = score(self.ids)?;
        let mut rows = Array2::zeros((n, self.samples));
        let mut avg = Vec::with_capacity(n);
        for order in 1..=n {
            let next = self.complements(order, self.seed.wrapping_add(order as u64), &mut score)?;
            let mut row = rows.row_mut(order - 1);
            for (i, v) in row.iter_mut().enumerate() {
                let mut value = prev[0][i];
                value += -next[0][i];
                if L == 2 {
                    value += -prev[1][i];
                    value += next[1][i];
                }
                *v = value.total();
            }
            avg.push(compensated_sum(row.iter().copied()) / self.samples as f64);
            prev = next;
        }
        Ok((rows, avg))
    }

    pub(crate) fn entropy(&self, mut h: impl FnMut(&[usize]) -> Result<Scores, String>) -> Output {
        self.bins(|s| Ok([if s.is_empty() { self.zero() } else { h(s)? }]))
    }

    pub(crate) fn divergence(
        &self,
        mut pair: impl FnMut(&[usize]) -> Result<(Scores, Scores), String>,
    ) -> Output {
        self.bins(|s| {
            if s.is_empty() {
                return Ok([self.zero(), self.zero()]);
            }
            let (posterior, prior) = pair(s)?;
            Ok([prior, posterior])
        })
    }

    pub(crate) fn total_correlation(
        &self,
        mut h: impl FnMut(&[usize]) -> Result<Scores, String>,
    ) -> Output {
        let mut marginals = FxHashMap::default();
        for &id in self.ids {
            marginals.insert(id, h(&[id])?);
        }
        self.divergence(|s| {
            if let &[id] = s {
                let single = &marginals[&id];
                return Ok((single.clone(), single.clone()));
            }
            let mut product = self.zero();
            for id in s {
                for (sum, &v) in product.iter_mut().zip(&marginals[id]) {
                    *sum += v;
                }
            }
            Ok((h(s)?, product))
        })
    }

    pub(crate) fn information(
        &self,
        target: &[usize],
        mut h: impl FnMut(&[usize]) -> Result<Scores, String>,
    ) -> Output {
        if target.is_empty() {
            return Err("Information spectra require a nonempty target".into());
        }
        self.bins(|s| {
            let marginal = if s.is_empty() { self.zero() } else { h(s)? };
            Ok([marginal, h(&[s, target].concat())?])
        })
    }
}
