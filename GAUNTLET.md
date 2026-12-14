# Which nthwise results should I recompute?

A binary label carries at most one bit. In a test with two clearly separated
populations, [nthwise 0.3.1](https://github.com/cvanelteren/nthwise/tree/v0.3.1)
reported 3.904223 nats per sample for the information shared by the label
and a measurement. That's about 5.63 bits. The corrected estimate is
0.692948 nats, just under one bit. You can reproduce the answer from
the four transition counts between consecutive labels.

This report covers the fixes since 0.3.1, checked on 13 December 2026
with a [Gaussian follow-up](#gaussian-follow-up-on-14-december) the next day.
The [mathematical audit](MEASURE_AUDIT.md#coverage) gives the definitions,
assumptions and sources for each estimator. The examples below isolate
specific failures. They tell us how far a result could move on those
inputs. They don't tell us how often the problem occurs in real data.

## Results worth recomputing

Start with mixed rates if you used `gaussian_mixture` and with neural
`I_dep` if you evaluated on held-out data. Those problems affect which
model was fitted. For ePID, check whether you capped the number of labels
or had tied profiles. For continuous data, the biggest changes in these
tests came from repeated observations and nearly redundant channels.

### A binary label and a continuous measurement

In this example, the two populations are about 100 standard deviations
apart. The measurement identifies the current label to machine precision.
Once we know the previous label, the remaining uncertainty in the current
one gives a direct check on the lag-one rate.

```python
import numpy as np
from nthwise import mixed

rng = np.random.default_rng(814)
labels = rng.integers(0, 2, size=(1, 4000))
signal = 100 * labels + rng.normal(size=labels.shape)
local, rate = mixed.mutual_information_rate(
    (0,), (1,), labels, signal, lag=1, continuous_estimator="gaussian_mixture"
)

previous, current = labels[0, :-1], labels[0, 1:]
counts = np.bincount(2 * previous + current).reshape(2, 2)
probability = counts / counts.sum(axis=1, keepdims=True)
reference = -np.log(probability[previous, current])
np.testing.assert_allclose(local[0], reference, atol=1e-13, rtol=0)
print(round(rate, 6), round(reference.mean(), 6))  # 0.692948 0.692948
```

The previous calculation dropped the labels when it needed the density
of the measurement alone. That step replaced two narrow populations with
one broad Gaussian. The [rate calculation](tests/test_mixed_definitions.py)
now fits the joint history once and averages over omitted labels for
each marginal. The test checks all 3,999 local values, so errors of
opposite signs can't cancel in the mean.

The [default mixed model](MEASURE_AUDIT.md#mixed-discrete-and-continuous-laws)
still pools observations under `continuous_estimator="gaussian"`. Choose
`"gaussian_mixture"` when you want marginals of a common class-conditional
mixture. Information decay fits the two selected groups at each lag. It
keeps only the labels in that pair.

### When to refit a decomposition

For [neural `I_dep`](tests/test_flow_definitions.py), synthetic training
rows for the conditional product could come from the evaluation set.
Refit from the original split. Rescoring a saved model can't remove
information the model saw during training. The corrected fit draws
training rows from the training set and makes a separate draw for
evaluation. Exchanging the predictor groups exchanges their unique
contributions. Finite training still affects the estimates.

For [embedded PID](tests/test_epid_definitions.py), shuffling 16 observations
with string labels changed total mutual information (MI) from 0.082060
to 0.269338 bits. Four source labels occurred equally often and the
frequency cap kept only one separate. The choice depended on which
observation came first. Capping, screening and clustering now resolve
ties deterministically. Both orders give 0.082060 bits.

### What changes in numerical results

The numbers in each row compare the same input. MI and local scores are
in nats unless the row specifies another unit.

| Calculation | 0.3.1 | After the fix |
|---|---:|---:|
| [Sample entropy](tests/test_gpu.py) at the matching threshold | Infinity | $\log 2$ |
| [KSG-1 MI](tests/test_gauntlet_knn.py) with six coincident observations and $k=4$ | 0.657186 | `ValueError` |
| [Gaussian local conditional score](tests/test_gauntlet_gaussian.py) at $X=2$ with covariance $\operatorname{diag}(2,10^{-30})$ | 0 | 2.265512 |
| [Gaussian MI](tests/test_gauntlet_gaussian.py) between nearly identical channels | 1.072365 | 25.646446 |
| [Mixed MI](tests/test_gauntlet_mixed.py) for the same channels with a constant label | Error | 25.646446 |
| [Lag-zero MI](tests/test_gauntlet_impact.py) for two nearly parallel sources | 0.295682 | 0.346574 |
| [Nine-channel Gaussian MI](tests/test_gauntlet_gaussian.py) in opposite group orders | 11.299004 or 11.261408 | 11.303521 in both orders |
| [Mixed S-information](tests/test_gauntlet_mixed.py) on that chain | 95.554655 | 95.595312 |
| [Welch MI rate](tests/test_gauntlet_gaussian.py) in two source orders, nats per sample | 0.353595 or 0.353336 in one run | 0.353401 in both orders |
| [Transient impact](tests/test_gauntlet_impact.py) divided by the input scale | 2.605181 | 1.6 |
| [Stationary lag-zero MI](tests/test_gauntlet_impact.py) for a slow two-state chain, bits | Failed to converge | 0.918296 |
| [MI on an independent table](tests/test_gauntlet_discrete.py), bits | $1.50\times10^{-33}$ | 0 |

**Repeated observations.** On `[-1, -1, -7, 5, -6, 4, -5, 7]`, two
length-two template pairs match and one extends. Rounding each standardized
coordinate separately dropped a match on the boundary. The CPU and optional
GPU counter now include that boundary. In a continuous nearest-neighbor
density estimate, a zero distance to the k-th joint neighbor makes the
estimate undefined. Check for repeats or quantization before interpreting
a KSG result. Ties at a positive distance still follow the counting rule
of the selected estimator.

**Correlated channels.** Let $X$ and $Z$ be orthogonal, centered rows
with unit variance and set $Y=X+2^{-37}Z$. The observations retain their
differences even though rounding the variance of $Y$ gives one. The fitted
model now uses those observations directly. For the lag-zero example,
the sources are $(X,X+5\cdot 2^{-27}Z)$ and the target is $Z+U$, where
$X,Z,U$ are independent signs. Conditioning halves the target variance,
so the answer is $\tfrac12\log 2$. Longer chains can lose a direction
through successive projections. The [rank check](MEASURE_AUDIT.md#numerical-rank-of-a-gaussian-law)
accounts for this cumulative loss. The Welch estimator can change
coordinates before taking the Fourier transform, then restore the volume
of each block. It combines segments in a fixed order.

**Small totals.** Even a tiny false signal matters when it becomes the
denominator of a normalized score. Representational complexity is undefined
on the independent table. The calculation still retains small positive
contributions from distinct rare events. For the transient impact test,
the input is $10^{-8}(0.03+0.24\,e^{-0.15t})$ at unit intervals.
Integrating the decaying term and dividing by $10^{-8}$ gives $0.24/0.15$.
The fit now uses normalized units. For the slow chain, state elimination
retains transitions with probabilities $10^{-7}$ and $2\times10^{-7}$.

## Where the errors arose

Historical probes used isolated builds of the early Rust port
[`d34edbd`](https://github.com/cvanelteren/nthwise/commit/d34edbd),
the [pre-audit source](https://github.com/cvanelteren/nthwise/commit/862b00a),
[0.2.0](https://github.com/cvanelteren/nthwise/tree/v0.2.0), the later
optimization revisions and 0.3.1. The comparison packages were
[dit 2.4](https://github.com/dit/dit) and
[Syntropy at f6ca7508](https://github.com/thosvarley/syntropy/tree/f6ca7508ada126ead728f5be7a67ca20d6e96a7e).

- The first audit introduced the mixture-rate projection error with the
  new mixture option and regressed the sample-entropy boundary case.
  The original Rust implementation and Syntropy both gave log 2 for
  that series. These two regressions were already present in 0.2.0.
- The held-out neural fit and zero-radius KNN result were present in the
  early Rust code. The ePID tie and impact scale examples were present
  before the first audit. The old slow-chain result was about 0.999982
  bits. Version 0.2.0 detected nonconvergence but could not solve the
  example. The historical comparisons do not implicate the later speed
  changes in these cases.
- The early Rust port already gave 1.072365 nats on the near-copy
  Gaussian MI example. The two-source lagged example returned
  0.295682 nats before the first audit, in 0.2.0 and in 0.3.1.
  Those same three versions rejected a lagged KSG estimate with three
  aligned samples and $k=1$ and accepted a NaN norm on another input.
  The former now returns $1/3$ nat and the latter raises an error.
- The nine-channel order dependence and the Welch sensitivity to
  source mixing also reproduced in the early Rust port. The older
  frequency integration convention additionally changed the absolute
  rates. For this comparison each version used its own unmixed control.
- The same inputs do not always have direct counterparts in the
  comparison packages. Syntropy returned infinity on the zero-radius
  example. Neither comparison package provided the same mixed rate,
  held-out neural `I_dep` or ePID workflow.
- On a shared binary test with diagonal masses $(1+r)/4$ and off-diagonal
  masses $(1-r)/4$, all three packages agreed to ordinary precision at
  $r=1/2$. For $r=2^{-28}$ the 120-digit reference rounds to
  $1.0010707824421618\times10^{-17}$ bits. The corrected nthwise result
  agrees at binary64 precision, Syntropy gave $1.0010707690781089\times10^{-17}$
  and dit gave zero. This comparison concerns that specific input.

## What the tests check

- **[Discrete measures](tests/test_gauntlet_discrete.py).** The reference
  calculations include exact independent counts, sparse and nearly
  independent laws, rare events hidden by a projection, large unsigned
  labels, directional KL, bias corrections, prior weights and local
  information. [Maximum-entropy tests](tests/test_maxent_definitions.py)
  check constraints and convergence. For connected information the
  small gain from order $k-1$ to $k$ can be computed as
  $D(Q_k\Vert Q_{k-1})$. On 150 models with only pairwise interactions
  the largest spurious higher-order contribution in a development build
  fell from $6.10\times10^{-10}$ to $1.24\times10^{-14}$ bits.
- **[Lattices](tests/test_lattice_definitions.py) and [spectra](tests/test_spectrum_definitions.py).**
  Local and average atoms are checked against cumulative redundancy at
  individual nodes, including product lattices. A correct total alone
  could hide allocation to the wrong atom. Tests cover grouped sources,
  selection order, sampled subsets, complementary extrema and the
  distinction between pointwise and average definitions.
- **[Gaussian laws](tests/test_gauntlet_gaussian.py).** Checks use
  independent normal densities, innovations, affine supports and
  constrained covariance fits. [Spectral checks](tests/test_gaussian_definitions.py)
  include multichannel spectra, unit conversions, rank and channel order.
  A singular law has no full-dimensional density. The local support
  convention and tests distinguish observations on and off the support.
  For a target $(X,2X)$, conditioning on an independent channel must
  preserve the marginal local scores. The calculation retains the
  arc-length factor $\sqrt{5}$. Independent coordinate calculations
  checked 1,800 conditional densities with supplied and estimated
  covariances. The largest error divided by the greater of one and
  the absolute reference score was below $4.5\times10^{-15}$.
  Appending a copy of $W$ multiplied by three adds $\tfrac12\log 10$
  to the local entropy of $(X,W)$ when both directions are resolved.
  The tests also append sums, repeat coordinates and include independent
  channels. The [empirical fit](src/gaussian/empirical.rs) retains the
  small residuals through the covariance calculation and triangular
  solve. A further 2,850 comparisons on 150 nearly collinear samples
  checked 19 calculations, including PID, integrated information
  decomposition, spectra and local correlation measures. The largest
  absolute discrepancy was below $4.3\times10^{-14}$ nats.
  An additional 6,720 checks applied invertible transformations within
  source and target groups, including relative residuals down to
  $2^{-45}$. The largest absolute error was below $1.14\times10^{-13}$
  nats, including the expected change of units in conditional entropy.
  The [support tests](tests/test_gauntlet_gaussian.py) include nearly
  parallel measurements of two independent variables. The expected
  area is the square root of the sum of squared two-row determinants.
  An independent pair of nearly identical measurements must contribute
  its own volume without changing that area. Applying one rounding
  decision to all rows shifted the local entropy by 0.203 nats in a
  development build. Using the [cross moments](MEASURE_AUDIT.md#numerical-rank-of-a-gaussian-law)
  of the fitted rows fixed all 864 checks on this example and its
  variants. The largest absolute error was below $7.11\times10^{-15}$
  nats.
  When a rounded copy belonged to the plane itself, selecting the
  rounded row as a coordinate could also change the result. The tests
  now permute all four channels and compare each local score to the
  known area. Another 5,670 comparisons with one or two scaled copies
  gave a maximum absolute error below $2.14\times10^{-14}$ nats.
- **[Neighbors](tests/test_gauntlet_knn.py) and [templates](tests/test_knn_definitions.py).**
  Explicit pairwise distances check the search, ties, group metrics,
  both KSG estimators, duplicate observations and extreme scales.
  At lag $\Delta$, each point in the aligned block has $N-\Delta-1$
  possible neighbors. Earlier checks rejected the last two valid
  window sizes, and the lagged path could accept an invalid distance
  parameter. Static and lagged calculations now share the same bounds.
  All 2,880 comparisons with direct counts passed, including 576
  previously rejected lagged cases. With seeded jitter on a tied sample,
  rescaling the noise standard deviation by $s$ adds $d\log s$ to
  each local entropy in $d$ dimensions.
  [Template counter tests](tests/test_gpu.py) compare the optional GPU
  implementation with the CPU on the same input. [LZ78 tests](tests/test_lz_definitions.py)
  use separate parsers.
- **[Neural estimates](tests/test_flow_definitions.py).** Tests check
  zero-layer densities, change of units, held-out scores, the density
  Jacobian, resampling, information rates and source order. Independent
  numerical quadrature of 36 one-dimensional conditional and unconditional
  densities gave a maximum normalization error below $3\times10^{-14}$.
  Autoregressive fits can still depend on the ordering within a group.
- **[Mixed laws](tests/test_gauntlet_mixed.py).** Direct class densities
  check pooled and latent-class models, repeated labels and overlapping
  groups. The suite also checks the purely discrete and continuous
  limits, the posterior used for scoring, and latent states across
  [history windows](tests/test_mixed_definitions.py). A separate
  calculation for overlapping Gaussian components pairs observations
  before averaging so the leading terms cancel analytically.
  A constant discrete label must preserve the information between two
  continuous measurements. For the near-copy example above,
  $I(X;Y)=\tfrac12\log(1+2^{74})$. The residual variance disappears
  when added to one in binary64, even though the observations retain
  the differences. The [Gaussian regression tests](tests/test_gauntlet_gaussian.py)
  also include a repeated coordinate, changes in the units of
  measurements, and the same experiment with an independent channel
  appended to the PID target.
  Checks on 840 transformed datasets compared 33,600 local vectors and
  means across the two Gaussian modes. They include changes of units,
  label information, conditional densities and KL.
- **[Impact](tests/test_gauntlet_impact.py).** Checks include source and
  sink direction, repeated state observations, irreversible and reducible
  chains, extremely slow transitions, partition start times, uneven
  lags, fitted floors and scale invariance. A fitted floor on a finite
  observation window remains a model estimate. The Gaussian curve was
  checked against 216 known single-source and grouped-source results
  at lags 0, 1 and 3. The 432 corresponding mixed estimates use each
  continuous model with an empty discrete group. The largest absolute
  difference was below $5.56\times10^{-17}$ nats.
- **[ePID](tests/test_epid_definitions.py).** Tests check target and
  remainder counts, signed changes in conditional MI, embedding loss,
  equal-frequency labels, permutations, and dense versus sparse
  conditional profiles. The sparse implementation avoids allocating
  the full Cartesian product for high-cardinality inputs. An embedding
  remains a lossy operation even with an exact final decomposition.
- **[Domain checks](tests/test_gauntlet_domains.py) and [Rust entry points](tests/gauntlet_native.rs).**
  These cover indexing, integer controls, unavailable subset spaces,
  marginal and product laws, numerical helpers, the direct neighbor
  query, and methods bypassed by the Python wrappers.

## Numerical conventions

A normalized information share is undefined when its information total
is zero. Empirical probabilities such as $1/45$ already carry rounding
error. The discrete rank-one check compares each cross product with its
rounding bound, including the input error in projected cells. Signals
inside that uncertainty can be indistinguishable from rounding.
Explicit small positive cells are kept through summation. The tests
include a separate cell of probability $2^{-500}$ whose contribution to
joint MI is of order $2^{-1000}$.

The Rust implementation uses `num-bigint`, `num-rational` and `num-traits`
on paths where ordinary floating-point subtraction loses information.
These are Rust dependencies. The Python runtime dependencies are unchanged.
The optional validation script uses `mpmath`. Numerical rank, finite
precision, available memory and solver tolerances still limit the range
of recoverable results. The [Gaussian helpers](python/nthwise/gaussian/decompositions.py)
can keep extra score precision with their original precomputed source
mapping. Converting that mapping to plain rounded arrays loses the extra
digits. Use the high-level decomposition when possible.

Passing a Gaussian covariance explicitly makes the supplied entries
part of the model. Fitting on observations can preserve an exact copy
that was lost in an externally rounded covariance. For example, a small
positive residual variance can give a full-dimensional density even
when every observed pair lies on a line. To use the fitted relations,
leave the covariance argument unset. The [rank criterion](MEASURE_AUDIT.md#numerical-rank-of-a-gaussian-law)
for supplied matrices depends on the rounding uncertainty in each
direction. For fitted laws, the code can measure how far a row lies
from the span of other rows before squaring the distance. Very small
residuals are still ambiguous at the precision of the measurements.

For example, one recorded row of 37 measurements could be obtained by
multiplying either of two nearby channels by a different constant. Both
sets of rounded products agree exactly. The generating descriptions
give entropies 0.00066745 nats apart. The [regression test](tests/test_gauntlet_gaussian.py)
checks that the fitted reconstruction uses the smaller centered residual.
The [calibration check](tests/audit_support.py) applies different
angles and offsets to 2,592 datasets. In 16 of those datasets, two
channels could have produced the measurements. Of the 112 comparisons
on these datasets, 20 entropy or conditional entropy results differed
from the value for the original source by more than the test tolerance.
All 18,032 checks with a unique source passed. All 18,144 results agreed
with the documented fit to within $1.43\times10^{-14}$ nats. The fit
cannot identify which channel an instrument used in the ambiguous cases.

If even the exact residuals tie, the fit averages the distinct projections.
In a six-observation example from the review, choosing the first candidate
changed entropy by 0.01159 nats when the inputs were exchanged. All 72
checks of row, index and observation order now pass with differences below
$3.56\times10^{-15}$ nats. The regression test also checks the entropy
against the area of the fitted plane with and without a repeated channel.

Two unresolved channels can also both be candidates for a basis.
With independent signs $X,Y,Z,U$, consider the three measurements
$X\pm2^{-50}Z$ and $X+2^{-47}Y$, and the target $Y+Z+U$.
Retaining either sign gave 0.145 or 0.268 nats in a development build.
The [fit](src/gaussian/measurements.rs) uses the common direction when
the difference lies below the resolution threshold. The two retained
directions span $X$ and $Y$, giving $\tfrac12\log(3/2)=0.202733$ nats.
This example concerns a choice of numerical rank. If all three source
directions were treated as resolved, the answer would be $\tfrac12\log 3$.

In the [replicate checks](tests/audit_support.py), 8,640 comparisons with
an independent rational calculation gave a maximum absolute error below
$7.11\times10^{-15}$ nats. In 60 of 540 datasets, storing the shifted
measurements had already changed the fitted information relative to the
unrounded model. At the rank threshold, a further 7,020 comparisons
checked row and observation order, MI symmetry and the difference between
marginal and conditional entropy. The largest discrepancy was below
$1.18\times10^{-14}$ nats.

Sample entropy uses a population SD rounded before multiplication by
the relative tolerance. Cross-sample entropy instead compares distances
in standardized coordinates. The [two definitions](MEASURE_AUDIT.md#rates-compression-and-template-counts)
both include exact boundary matches. A single rounding step can matter
for repeated values. For example, two series with SDs $\sqrt{2/3}$ and
one have their first matching distance at $\sqrt{3/2}-1$ in the
[66-sample test](tests/test_gpu.py). One representable step below that
distance, 0.3.1 still counted 220 extensions from 441 matches. The
corrected computation finds no matches. At the first matching distance
it gives $-\log(220/441)$ nats.

## Verification

### Discrete PID and the v0.4.0 release

A four-source PID has 166 atoms but only 15 different nonempty groups of
sources. The new implementation evaluates each group once per distribution.
MMI takes the minimum after averaging over the target. Williams–Beer takes
the minimum for each target outcome before averaging. Only the lattice
structure is shared between calls.

The [regression tests](tests/test_pid_sources.py) reconstruct the cumulative
redundancies from empirical counts, including for reordered inputs and
multiple target variables. We also compared 526 examples with v0.3.2,
including sparse laws, weak dependence and local scores. All 363,312
floating-point values matched bit for bit. On 5,850 binary distributions,
the largest absolute difference from a separate NumPy calculation was
less than 1.4 × 10⁻¹⁵ bits across the four MMI atoms.

The final CPython 3.12 build passed 1,277 tests with GPU support. The
CPU build passed 1,276 and skipped the hardware test. All 265 public
Python functions returned a result. Rust 1.96.1 passed 61 tests with the
default features and 64 with GPU support. The high-precision and Gaussian
support checks passed again. The [release benchmarks](benchmarks/revisions/README.md)
report the timings and CPU load separately from these correctness checks.

### Gaussian follow-up on 14 December

Recheck Gaussian results if several channels were nearly identical,
if one channel was a sum of others, or if you saw a change of sign
after reordering channels. The following cases exposed distinct errors.

- **A weak third direction could reverse the sign of O-information.**
  For independent standard Gaussians $Z,W,U$ and $h=2^{-26}$, the
  channels $(Z,W,Z+W,Z+hU,W+hU)$ have rank three. So does every
  four-channel subset. The coefficient of $\log \epsilon$ in
  O-information under a small positive definite covariance perturbation
  is $1/2$, giving $-\infty$. The [rank tests](tests/test_gaussian_exact_rank.py)
  check all 120 orders, including fits from observations.
- **Fitted total correlation could become infinite for a finite law.**
  In six independent blocks of $(X,X+2^{-47}Y,4Y+Z)$, with independent
  standard Gaussian inputs, the correct value is 203.967145 nats.
  The [sample tests](tests/test_gaussian_sample_rank.py) also check the
  opposite error. Dense matrix multiplication can make an exact sum
  look like a noisy one, so the implementation recomputes sensitive
  covariances with compensated sums.
- **Large observations could create a spurious local interaction.**
  A correlated pair plus independent channels has zero O-information
  at every observation. The [interaction tests](tests/test_gaussian_delta.py)
  check this identity and a weak three-way interaction. The calculation
  now combines the quadratic coefficients before evaluating the scores.
- **Changing a measurement's units could add an apparent dimension.**
  During the review, an intermediate build fitted a third dimension
  when we added a rounded copy of the first channel multiplied by 1.1
  to a two-dimensional plane. It gave a mean entropy of −43.899674 nats.
  The correct answer, including the change in area, is −8.669511.
  The fit now checks whether a multiplier reproduces the copy at every
  observation and whether an exact relation identifies its source.
  The [rank tests](tests/test_gaussian_sample_rank.py) also cover a small
  genuine third direction that a stricter cutoff would remove. The
  published 0.3.2 wheel already gave the correct answer for this plane.
- **A nearly symmetric covariance could give different local scores
  after transposition in the new implementation.** The factorization
  and local quadratic form now use the same midpoint of the two entries.
  Covariances outside the symmetry tolerance still fail validation.

Constant channels stay fixed when taking singular limits. The result
can be infinite if the divergence has a definite sign. It is undefined
(`NaN`) when the limit depends on the perturbation or the available
precision cannot establish the rank.

The CPython 3.12 GPU build passed 1,267 tests with both dit and
Syntropy installed. A separate sweep checked 11,016 scaled copies
against the area of their two-dimensional support. All 265 public
Python functions returned a result. Rust 1.85.1 and 1.96.1 passed 60 tests each with
default features, and Rust 1.96.1 passed 63 with GPU support.
The [Lean audit](formal/README.md) now checks 143
named results. Its four additional proofs cover the Gaussian deletion
formula, cancellation of weak terms, the local quadratic diagonal and
the singular rank coefficient. Floating-point behavior is checked
separately by the numerical tests.

### Initial checks on 13 December

The initial local checks used optimized builds on Linux. Both Python
wheels included the last changes to Gaussian rank, KL and Welch rates.
The GPU build enables the optional sample entropy counter. It was built
for local testing on Linux.

| Check | Result |
|---|---|
| CPython 3.12 CPU wheel | 1,185 passed, optional GPU test skipped |
| CPython 3.12 GPU wheel | 1,186 passed, no skips |
| Rust 1.96.1, default features | 45 library and 13 integration tests passed |
| Rust 1.96.1 with the GPU feature | 48 library and 13 integration tests passed |
| Rust 1.85.1, default features | 45 library and 13 integration tests passed |
| Lean 4.36.0 | 139 named results checked, including the axiom audit |
| Source archives | All 35 Rust and shader files matched the workspace in both archives. The Python source archive also matched all 52 Python files. |
| Documentation | Rustdoc passed with warnings treated as errors. All 11 site pages built. Both benchmark views passed at 390 and 1280 pixels with both motion preferences. |

On each wheel, all 265 public Python functions returned a result during
the suite. This tells us which entry points ran. The assertions and
independent reference calculations below check their answers. The
local checks do not cover every operating system or device.

The final CPU wheel also passed the high-precision, support and PID
checks below. Replaying the reviewer's examples on that wheel gave
300 passing spectral comparisons, 261 with supplied covariance
matrices and 375 for derived measures on chains of correlated channels.
All 720 KL comparisons on resolved covariance matrices passed.

### Reference calculations

The [independent numerical checks](tests/audit_high_precision.py) use
a binary parity root for the maximum-entropy model, a linear solve for
stationary probabilities, direct normal densities and direct inverses for
Gaussian KL. Bivariate normal calculations also use the observed
cross products and the explicit inverse to check fitted Gaussian
and mixed scores. Each of 1,000 trials per family with seed `9812` checks
individual scores or vectors, for 19,000 checks overall. The script divides
the largest absolute error by the largest reference magnitude unless the
test specifies a common scale. For example, the scale for the four
dependency atoms is the joint information, with a small floor proportional
to the squared rare mass for a vanishing signal. The independent-count
test requires exactly zero. The same binary marginals can be recovered
from a law with an unselected fourth variable.

| Calculation | Checks | Largest scaled error |
|---|---:|---:|
| Independent counts | 1,000 | 0 |
| Discrete joint information and dependency atoms with hidden states | 3,000 | $3.79\times10^{-75}$ |
| Stationary Markov information, both directions | 2,000 | $4.66\times10^{-16}$ |
| Gaussian KL and local log ratios under changes of units | 2,000 | $1.38\times10^{-13}$ |
| Fitted Gaussian scores on nearly collinear observations | 3,000 | $4.29\times10^{-15}$ |
| Fitted joint scores and label information under both mixed models | 6,000 | $2.38\times10^{-13}$ |
| Information after marginalizing an unobserved class | 2,000 | $2.68\times10^{-9}$ |

These are the rounded maxima for the stated seed. The last row contains
near-zero averages. Its largest scaled error was an absolute difference
of $1.06\times10^{-16}$ nats on a mean of $3.95\times10^{-8}$ nats.
The [script](tests/audit_high_precision.py) sets tolerances separately
for each quantity and exits on a failed comparison.
Another 95,000 comparisons with seed `20261213` passed on the build
preceding the change for exactly tied projections. The largest scaled
error was $3.05\times10^{-9}$ for the mixture mean.

The [PID checker](tests/audit_pid.py) includes the independent checks used
for 0.3.1. It builds the incidence matrix from the
ordering of antichains, verifies its integer inverse and computes local
scores directly from the probabilities of events. For two inputs it
solves a scalar equation by bisection. The table gives absolute errors
in bits over the tested laws, rounded up.

| Reference and input | Number checked | Largest observed discrepancy |
|---|---:|---:|
| Binary `I_dep` with two sources, 60-digit reference | 255 nonempty uniform supports and 512 weighted laws, 3,068 atoms | $3.41\times10^{-16}$ |
| Nonbinary `I_dep`, including 128 laws with structural zeros | 256 laws, 1,024 atoms | $3.44\times10^{-13}$ |
| Three binary sources and one binary target, `ipm` and `isx` | 65,535 nonempty uniform supports and 512 weighted laws, 1,188,846 mean and 9,547,938 local atoms **per rule** | $7.50\times10^{-16}$ mean and $3.56\times10^{-15}$ local |
| Nonbinary `ipm` and `isx` | 256 laws, 4,608 mean and 302,724 local atoms per rule | $1.12\times10^{-15}$ mean and $3.56\times10^{-15}$ local |
| Full support `I_dep`, tested separately against dit and the high-precision reference | 100 laws | $1.18\times10^{-16}$ against the reference and $1.01\times10^{-10}$ against dit |

The binary enumeration covers a uniform distribution on every nonempty
support. Weights on a fixed support vary continuously. The weighted
samples explore part of that space.

### Independent review

An adversarial reviewer ran separate reference implementations against
successive CPU wheels, supplied failing inputs and repeated the checks
after fixes. A review pass covered 335,650 checks. The 304 targeted
regressions, 16,573 nuisance-label and weak-signal checks, and 858
Gaussian density comparisons passed. Of 317,915 other comparisons, 60
flagged the rank-one convention described above. All 60 involved 14
exact product tables made from integer counts. Computing with the rounded
cells treated as exact gave at most $9.44\times10^{-34}$ bits. No other
discrepancies exceeded the review thresholds in that pass. The reviewer
did not test the GPU.

On the updated CPU build the reviewer independently intersected
rounding intervals to find possible multipliers and compared the
centered residuals as rational numbers. The 27,216 comparisons covered
3,863 datasets with a single possible source and 25 with two or more,
including negative scale factors. In 11 ambiguous datasets the minimum
residual selected a different source from the original generator. Every
result followed the stated convention. The largest error in local
entropy was below $2.85\times10^{-14}$ nats, and reversing the inputs
did not change the result.

An independent review of higher-order spectra covered 1,680,432 individual
values on mixed and sparse discrete laws. It included overlapping targets,
parity, unobserved classes and small neighbor pools. All 4,440 checks passed,
as did 476 checks of TSE complexity and KSG. For random subsets, the
reviewer reconstructed which subsets were used and checked their scores.
That exercise does not assess the distribution of the random draws.

The reviewer also checked Gaussian models with up to 90 channels.
For spectral rates, an invertible change of source coordinates left the
reference MI unchanged. Using SciPy on the original channels and applying
the known change in volume exposed 180 discrepancies in 300 comparisons.
The 120 better-conditioned comparisons passed before the fix. On the
updated development build, **all 300 passed** and the largest discrepancy
was $1.93\times10^{-11}$ nats per sample. The reviewer obtained identical
bins and means on 56 consecutive calls to the same input.

A separate Gaussian KL check used $Q=BB^\top$ and $P=BDB^\top$, with
$B$ triangular and $D$ diagonal. In the latent coordinates the answer is
$\tfrac12\sum_i(D_{ii}-1-\log D_{ii})$. Before the final change, 96 of
720 comparisons on accepted covariances exceeded a scaled error of
$10^{-8}$. All 720 passed after preserving the low parts in both triangular
solves. Another 900 calls involved five chains below the covariance
resolution threshold. Those calls consistently rejected the inputs. The
accuracy count excludes them. The [regression cases](tests/test_gauntlet_gaussian.py)
include both individual log ratios and the analytic KL.

Running the upstream Syntropy tests against the nthwise extension gave
196 passes, five differences and one deselection, with the PyTorch-only
files excluded. Four tests expect `AssertionError` on invalid input.
nthwise raises `ValueError` for nonmatrix Grassberger data, floating
category arrays, invalid annealing temperatures and a redundancy-dominated
irreducible synergy query. One test expects Chao-Shen entropy to reduce
to empirical entropy when every species appears twice. In the two-pair
example the inclusion probability is $15/16$, so the corrected estimate
is $(16/15)\log 2$. See the [original formula and published tables](MEASURE_AUDIT.md#bias-and-prior-conventions)
and the [formal calculation](formal/Information.lean).

### Formal checks and limits

The initial [Lean 4.36.0 and mathlib 4.36.0](formal/README.md) run checked
**139 named results** with warnings treated as errors. The [axiom audit](formal/AxiomAudit.lean)
allowed only `propext`, `Classical.choice` and `Quot.sound`. The proofs
include constrained fits with matched moments, inversion on finite
lattices, the conditional product, Gaussian innovations, mixture
projection, neighbor comparisons, template counts and lagged information.
For example, `squared_radius_filter` shows why a squared-distance comparison
is sufficient away from the boundary **given** relative error bounds.
The Rust tests check distances and counts in floating-point arithmetic.

These results apply under the hypotheses of each statement. They do
not establish end-to-end equivalence of the Rust or Python programs
to the mathematics. Sample bias, finite training, density assumptions,
binning, approximate search over models and lack of identifiability of
a fitted decay remain sources of uncertainty. A passing test on one
set of inputs does not guarantee every possible input.

## Reproduction

For quick local checks, use the incremental Rust profile and the Python
test extra. The extra includes `psutil` so pytest can choose a worker
per physical core when the system reports that count. Each worker uses
one numerical thread. Run the coverage check separately in a single
process so it can observe calls to the public API.

```sh
cargo test --locked --profile dev-opt --lib
python -m pip install '.[test]'
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m pytest tests/ -n auto -q
```

The full run used Linux, CPython 3.12.16, NumPy 2.5.5, SciPy 1.18.1,
NetworkX 3.7, pytest 9.2.0, mpmath 1.4.1, dit 2.4, rustc 1.96.1 and
maturin 1.15.0. The Python examples below use a fresh environment and
the project at the current working tree. Set `SYNTROPY_UPSTREAM_DIR`
to the absolute path of a checkout of [Syntropy at f6ca7508](https://github.com/thosvarley/syntropy/tree/f6ca7508ada126ead728f5be7a67ca20d6e96a7e)
including its examples. Without that checkout the optional Syntropy
comparisons can be skipped.

```sh
work=$(mktemp -d)
python3.12 -m venv "$work/venv"
. "$work/venv/bin/activate"
python -m pip install . pytest mpmath pandas 'dit==2.4' 'maturin==1.15.0'
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export RAYON_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo test --release --locked
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
python tests/check_measure_coverage.py -q --tb=short -rs
python tests/audit_high_precision.py --trials 1000 --seed 9812
python tests/audit_support.py
python tests/audit_pid.py --dit
(cd formal && lake exe cache get && lake build &&
    lake env lean -DwarningAsError=true AxiomAudit.lean)
```

The [coverage script](tests/check_measure_coverage.py) runs pytest and
records successful returns from public functions. A call returning an
array establishes reachability. Correctness still depends on the
reference calculations and assertions. The [formal instructions](formal/README.md)
list the proof dependencies. The [earlier audit](MEASURE_AUDIT.md#reproduction)
gives the commands for the separate upstream suite.

For a local GPU check in the same activated environment, run

```sh
cargo test --release --locked --features gpu
maturin develop --release --locked --features python,gpu
python tests/check_measure_coverage.py -q --tb=short -rs
```

The optional feature accelerates sample entropy template counts. Inspect
the device list and test skips when reproducing this check on another
machine. The numerical references and PID enumeration are separate from
the normal pytest run. The reviewer's exploratory counts describe local
runs. The regression tests retain the inputs that exposed the errors.
