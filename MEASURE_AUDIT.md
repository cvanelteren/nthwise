# Mathematical audit of nthwise

The [13 December follow-up audit](GAUNTLET.md) covers the changes since
`v0.3.1`, the results to revisit and the latest verification runs.

The original review began on 12 December 2026 at `862b00a`. The measure
definitions below include follow-up clarifications. A passing comparison
with another package can leave a shared error undetected. The tests
therefore start with sums over states,
density evaluations, distance matrices or spectral matrices.

The main discrepancies affected Chao–Shen entropy, finite-support MI bias,
sparse maximum entropy, Gaussian local and spectral measures, finite-norm
nearest neighbors, conditional flows and the interpretation of discrete
impact. Several other differences come from modeling choices. For example,
the default mixed Gaussian approximation can give more information about a
discrete variable than the variable contains. Use `gaussian_mixture` when
the class-conditional Gaussian model is appropriate and marginalization
over classes matters.

Two cases illustrate why the audit uses both equations and published
results. The previous Chao–Shen formula missed all six published
estimates. The corrected formula [matches all six](#bias-and-prior-conventions).
In [Kay and Ince's Gaussian example](#published-decomposition-examples)
the implementation was right and the printed table appears to contain
transposed digits. Lean verifies the numerical interval independently.

### Which results to revisit

| If a previous analysis used | What to check |
|---|---|
| Chao–Shen, PT or sparse connected information | Recompute estimates, particularly for rare events, structural zeros and deterministic gates. Check the marginal residuals of any constrained fit. |
| Very weak discrete dependence or long decay tails | Recompute KL, MI and the quantities derived from them. Near independence, even the sign of a direct entropy difference can be unreliable. |
| Gaussian local scores with supplied covariance, weak MI or spectral rates | Recompute local TC and derived scores. Spectral rates use every Fourier bin. Entropy rates include the sampling-frequency conversion. |
| Finite-norm KNN estimates | Recompute entropy, conditional entropy, grouped MI, CMI and density-based spectra. The default maximum-norm ball already had the right volume. |
| Conditional neural densities | Refit conditional models. The first coordinate can now use conditioning variables. |
| Mixed Gaussian MI | Compare the existing pooled model with `continuous_estimator="gaussian_mixture"` when discrete labels describe different continuous populations. |
| Seeded cross LZ78 | Recompute under the corrected default or set `method="syntropy"` to reproduce the earlier parsing rule. |
| Information impact or causal impact | Choose the time convention before comparing estimates to a paper. Use `horizon="discrete_finite"` for the observed unit-step window or `"discrete_infinite"` for the fitted series. |
| ePID with tied profiles or weak conditioning | Inspect realized clusters, the actual CMI change and whether frequency capping changes target entropy. |

## Coverage

The scope is the measure matrix in [README](README.md), the related public
estimators and helpers, the [project manuscript](paper/paper.md), every
reference listed in the manuscript and README, and the methodological
sources cited below. I checked the relevant definitions and algorithms in
the publications, including the two published van Elteren papers and the
Varley review in the local Zotero library. The Hourican source is the
[version 1 preprint](https://arxiv.org/html/2609.13203v1). The
[dit software paper](https://www.theoj.org/joss-papers/joss.00738/10.21105.joss.00738.pdf)
describes the package. Its numerical outputs and those of
[syntropy](https://github.com/thosvarley/syntropy) are comparison data.
This is a code and equation audit. It reproduces selected examples and
does not claim a full replication of the studies or an exhaustive
search of all information theory.

| Measure | Discrete | Gaussian | KNN | Neural | Mixed |
|---|---|---|---|---|---|
| Entropy | PMF | log determinant | ball volume | log score | hybrid log score |
| Conditional entropy | PMF | entropy difference | shared radius | conditional log score | entropy difference |
| Mutual information | PMF | log determinants | KSG 1 or 2 | log score difference | entropy difference |
| Conditional MI | PMF | log determinants | conditional counts | conditional scores | entropy difference |
| KL divergence | PMF | trace and log determinant | WKV | Monte Carlo | conditional densities |
| Total correlation | PMF | log determinants | KSG | log scores | hybrid scores |
| Dual total correlation | PMF | log determinants | joint radius | log scores | hybrid scores |
| O-information | TC − DTC | TC − DTC | joint radius | TC − DTC | TC − DTC |
| S-information | TC + DTC | TC + DTC | joint radius | TC + DTC | TC + DTC |
| Co-information | alternating sum | alternating sum | joint radius | alternating sum | alternating sum |
| TSE complexity | subset TC | subset TC | subset TC | subset TC | subset TC |
| PID | MI or event redundancy | Gaussian model | neighbor estimates | fitted densities | hybrid scores |
| PED | event redundancy | density redundancy | neighbor densities | fitted densities | hybrid scores |
| GID | common support | shared mean | WKV scores | posterior evaluation | posterior evaluation |
| ΦID | product lattice | product lattice | product lattice | product lattice | product lattice |
| Connected information | constrained entropy | pairwise | binned profile | simulated profile | binned profile |
| Alpha synergy | conditional events | conditional densities | density estimates | fitted densities | hybrid scores |
| `I_dep` | constrained entropy | covariance constraints | resampling and bins | conditional flows and bins | resampling and bins |
| Temporal rates | LZ78 | two-sided spectra | finite past | finite past | finite past |
| Impact $\mu_i$ | lagged MI | lagged MI | lagged MI | lagged MI | lagged MI |
| Asymptotic information $\omega_i$ | fitted floor | fitted floor | fitted floor | fitted floor | fitted floor |

**How to read the table.** PMFs and nonsingular Gaussian laws give direct
mathematical values up to floating-point error. Constrained fits are
numerical solutions. KNN, neural and mixed scores depend on samples and
estimator settings. The decomposition algebra applies to the inputs it
receives. A correct reconstruction cannot establish that the estimated
inputs equal their population values. Temporal rows describe different
statistics and assumptions. See [time and interventions](#time-and-interventions).

Discrete PMF methods, discrete impact, Markov propagation and ePID use
bits. LZ scores use bits per symbol. `discrete.estimators` uses natural
logs for its information estimates, as do the Gaussian, KNN, neural and
mixed methods. A probability returned by a probability estimator has no
logarithmic units. Most data arrays have shape `(variables, samples)`.
The neural API has shape `(samples, variables)`. Mixed indices put
the discrete block first.

## Shannon measures and finite samples

For a projection $A$ write $h_A(w)=-\log p_A(w_A)$ and
$H_A=\sum_w p(w)h_A(w)$. For densities use the corresponding negative
log density. The tests use these relations pointwise and in expectation.

$$
\begin{aligned}
H(X\mid Y)&=H_{XY}-H_Y,\\
I(X;Y)&=H_X+H_Y-H_{XY},\\
I(X;Y\mid Z)&=H_{XZ}+H_{YZ}-H_Z-H_{XYZ},\\
D(P\|Q)&=E_P[\log p-\log q].
\end{aligned}
$$

The first law passed to KL is the posterior $P$. The second is the prior
$Q$. For finite laws, $p=0$ contributes zero and $p>0=q$ implies infinite
KL. The finite-output API raises `ValueError` in the latter case, also in
GID and the KL spectrum. Zero-only keys do not determine support. Local
scores are meaningful only on positive-mass outcomes. The discrete
pointwise PID helpers return zero by convention for explicit zero-mass
states, including for `ipm` and `isx`. The library uses `log1p` for nearby
probabilities, the log of a ratio for well-separated probabilities and
differences of logs when the ratio would overflow or underflow. The
Python codec rejects negative, nonfinite or unnormalized tables and
renormalizes rounding within relative tolerance $10^{-7}$.

See [Shannon, 1948](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf)
and [Cover and Thomas, chapter 2](https://sites.stat.columbia.edu/liam/teaching/neurostat-fall17/papers/EM/Cover%26Thomas-Ch2.pdf).
[Finite-law tests](tests/test_measure_definitions.py) enumerate all 255
nonempty supports on three binary variables with nonuniform weights,
as well as symbolic alphabets and extremely small positive masses.

### Weak signals and missing states

The pointwise log ratio can have either sign. Averaging the positive and
negative terms can lose a weak signal. For normalized laws use

$$
g(p,q)=p\log(p/q)-p+q,\qquad
D(P\|Q)=\sum_w g(p_w,q_w).
$$

Each term is nonnegative, with $g(0,q)=q$. The linear correction sums
to zero. This applies to MI with $Q=P_X P_Y$ and to TC with the product
of all univariate marginals. Conditional MI averages MI within the
positive-mass conditioning groups. The [Lean proofs](formal/Information.lean)
`klCell_nonneg`, `shifted_kl` and `sparse_kl` cover these calculations.

For $q>0$ and $x=(p-q)/q$ with $|x|<10^{-3}$, the implementation uses

$$
g(p,q)\simeq q x^2\left(\frac12-\frac{x}{6}
    +\frac{x^2}{12}-\frac{x^3}{20}+\frac{x^4}{30}\right).
$$

The theorem `kl_series_bound` bounds the absolute truncation error by
$q|x|^7/40$ nats per cell. This bound concerns the polynomial in real
arithmetic. Evaluation in finite precision adds rounding error.

For sparse tables let $S$ contain every positive-mass state of $P$.
The missing contribution is $Q(S^c)=\sum_{w\in S}(p_w-q_w)$.
Near independence, even that residual can lose precision. The code
then sums the probability of first leaving the table as each coordinate
or group is added. This partitions the missing states without creating
the Cartesian product. Theorems `first_absent` and `missing_split` justify
the partition and the calculation of the missing probability at each step.

For two fair bits with $P(00)=P(11)=(1+\epsilon)/4$ and
$P(01)=P(10)=(1-\epsilon)/4$, the reference is

$$
I=\frac{(1+\epsilon)\log(1+\epsilon)
  +(1-\epsilon)\log(1-\epsilon)}{2\log 2}.
$$

At $\epsilon=2^{-42}$ the exact Markov and snapshot calculations
previously returned zero. Both now recover $3.72928\times10^{-26}$ bits.
The [binary channel tests](tests/test_measure_definitions.py) use
70-digit arithmetic at four strengths and compare ratios, averages,
conditional information, decomposition totals and intervention KL.
A sparse example with $P(10)=P(01)=2^{-40}$ and $P(11)=0$ yields
$1.19337\times10^{-24}$ bits whether the zero cell is omitted or supplied.
These cases test numerical accuracy on known laws. They give no evidence
that a finite dataset could resolve a signal of that size.

### Bias and prior conventions

For counts $n_i$, $N=\sum n_i$, $\hat p_i=n_i/N$, $K$ observed states
and $f_1$ singletons, the following formulas are in nats.

| Function | Definition and decision |
|---|---|
| `plugin_probabilities` | Counts divided by $N$. |
| `dirichlet_probabilities` | $(n_i+a_i)/(N+\sum_j a_j)$. MLE, Laplace, Jeffreys and Perks have $a_i=0,1,1/2,1/K$ respectively, with $K$ the alphabet size when supplied. A custom vector follows the encoded state order or the supplied alphabet. |
| `dirichlet_entropy` | With $b_i=n_i+a$, $B=\sum b_i$, posterior mean entropy is $\psi(B+1)-\sum_i(b_i/B)\psi(b_i+1)$. Default $a=1/K$. This generally differs from the entropy of the posterior mean. [Archer, Park and Pillow, Appendix A](https://jmlr.csail.mit.edu/papers/volume15/archer14a/archer14a.pdf). |
| `miller_madow_entropy` | $H(\hat p)+(K-1)/(2N)$. [Paninski, 2003](https://www.cco.caltech.edu/~theory/paninski.pdf). |
| `grassberger_entropy` | $\psi(N)-\sum_i\hat p_i\psi(n_i)$. **Retained the fixed-sample formula.** [Grassberger, note 14](https://arxiv.org/pdf/physics/0307138#page=5) explicitly replaces the leading $\log N$ in the Poisson approximation of Eq. 23. A single observed category gives zero. |
| `chao_shen_entropy` | $q_i=(1-f_1/N)\hat p_i$. Sum $-q_i\log q_i/[1-(1-q_i)^N]$ over observations with positive counts, once per category. Restored the inclusion denominator. All singletons use coverage $1/N$ following the [R implementation](https://github.com/cran/entropy/blob/master/R/entropy.ChaoShen.R). |
| `panzeri_treves_mutual_information` | Subtract $(R_{XY}-R_X-R_Y+1)/(2N)$ from plug-in MI using observed supports. Full Cartesian support reduces this numerator to $(R_X-1)(R_Y-1)$. [Panzeri and Treves, Eqs. 6–7](https://people.sissa.it/~ale/Pan%2B96a.pdf). |

For Chao–Shen the [original article](https://link.springer.com/article/10.1023/A%3A1026096204727)
gives the inclusion correction in Eq. 5, the coverage estimator in Eq. 7
and their combination in Eq. 8. The formula was
cross-checked against [Vu, Yu and Kass, §3.2](https://www.stat.berkeley.edu/users/binyu/ps/entropy.sub.pdf#page=10)
and the R code. With counts $(2,2)$ coverage is one, while each inclusion
probability is $15/16$. The previous value $\log 2=0.69314718$ becomes
$(16/15)\log 2=0.73935699$. The Rust code uses `ln_1p` and `exp_m1`
to avoid cancellation. The Lean theorem `chao_two_pairs` confirms the
exact corrected value and its strict inequality with $\log 2$.
For two perfectly copied binary variables the MI
bias numerator is $2-2-2+1=-1$. Subtracting that bias adds $1/(2N)$.
Corrections are finite-sample approximations and can put a corrected
estimate outside the bounds for an exact law.

The [published examples](https://www.academia.edu/124196438/Nonparametric_estimation_of_Shannon_s_index_of_diversity_when_there_are_unseen_species_in_sample)
provide checks independent of another implementation. Reconstructing the
counts in Tables 5, 7 and 9 reproduces all six estimates in Tables 6, 8
and 10 at the reported precision. The regression uses those tables
directly. Values below are in nats.

| Sample | Observations | Before | Corrected | Published |
|---|---:|---:|---:|---:|
| Beetles, day | 127 | 2.51746 | 4.69929 | 4.70 |
| Beetles, night | 170 | 2.83775 | 4.29744 | 4.30 |
| Birds, woodland | 170 | 2.37457 | 2.49124 | 2.49 |
| Birds, conifers | 198 | 2.04527 | 2.09252 | 2.09 |
| Coins, obverse | 204 | 2.74603 | 5.55840 | 5.56 |
| Coins, reverse | 204 | 1.54740 | 6.62909 | 6.63 |

## Higher-order measures

Write $V$ for $n$ variables and $-i=V\setminus\{i\}$. The reusable
identities also hold for local scores and for a consistent set of rates.

$$
\begin{aligned}
TC(V)&=\sum_i H_i-H_V,\\
DTC(V)&=H_V-\sum_i H(i\mid -i)=\sum_i H_{-i}-(n-1)H_V,\\
O&=TC-DTC,\qquad S=TC+DTC,\\
\Delta_k&=(n-k)TC(V)-\sum_i TC(-i)=DTC+(1-k)TC,\\
\operatorname{coI}(V)&=\sum_{\emptyset\ne A\subseteq V}(-1)^{|A|+1}H_A.
\end{aligned}
$$

This co-information sign gives MI in dimension two and O-information
in dimension three. The alternative interaction-information sign in some
papers reverses the three-way result. Description complexity is $DTC/n$.
See [Rosas et al., 2019](https://arxiv.org/abs/1902.11239) and
[Varley, 2025, Eqs. 97–98](https://doi.org/10.1016/j.physrep.2025.09.007).

For $n\ge 2$ each singleton entropy cancels in the alternating sum.
Consequently $\operatorname{coI}(V)=\sum_{A\subseteq V}(-1)^{|A|}TC(A)$.
The [Lean proof](formal/Information.lean) of `co_information_tc` pairs
subsets differing in one variable. The Gaussian implementation uses
this form to retain weak dependence.

For [TSE complexity](https://shinyverse.org/al4ai/extras/TononiEtAl.Complexity.PNAS1994.pdf),
average uniformly within each subset size. With $A^c=V\setminus A$,

$$
\sum_{k=1}^{n-1}\left[\frac{k}{n}TC(V)-E_{|A|=k}TC(A)\right]
=\frac12\sum_{k=1}^{n-1} E_{|A|=k} I(A;A^c).
$$

The two deficits for complementary sets add to their mutual information.
The [Lean proof](formal/Information.lean) makes the symmetry of the
weights explicit. When a sampling budget replaces enumeration the estimate
depends on the subsets drawn. The Gaussian `irreducible_synergy` predicate
checks whether any single deletion makes an already negative O-information
more negative. Simulated annealing searches for high scores under the
chosen objective. Neither operation guarantees a global optimum.

### Maximum entropy and connected information

Let $Q_k$ maximize entropy subject to the observed $k$-way marginals.
The order-$k$ contribution is $H(Q_{k-1})-H(Q_k)$ for $k\ge2$.
The full profile sums to TC because $Q_1$ is the product and $Q_n=P$.
A profile stopped at a lower order need not sum to TC.
Since all fits share the univariate marginals, each gap also equals
$TC(Q_k)-TC(Q_{k-1})$. The high-precision path uses this form for
near-product tables. In the general solver the same gap equals
$D(P\|Q_{k-1})-D(P\|Q_k)$. The code evaluates the residual directly
to retain small high-order contributions. When the difference is small
relative to the residual, it uses $D(Q_k\|Q_{k-1})$, bounded by the
remaining dependence. The Lean results `connected_tc` and
`connected_divergences` give the identities for exact projections.
[Schneidman et al.](https://arxiv.org/abs/physics/0307072) give the
construction. Under a Gaussian model the covariance determines the law,
so all dependence is present by order two.

- **Discrete.** The solver checks the requested marginal residuals.
  A fit that exhausts its iteration limit raises an error. For general
  tables, a damped Newton step with conjugate gradients in log probability
  coordinates accelerates IPF near the boundary. The step must decrease
  $D(P\|Q)$ and keep the observed support. Saturated constraints fix the
  joint directly.
- **Binary leave-one-out constraints.** The only possible change is
  $q_s=p_s+(-1)^{|s|}t$. Each edge of the binary cube forces opposite
  changes at its endpoints. Feasibility bounds $t$. A zero of each parity
  forces $t=0$. Otherwise the interior solution satisfies
  $\sum_s(-1)^{|s|}\log q_s=0$, solved by bisection. The AND gate
  previously returned about $0.0019953$ bits of third-order connected
  information. Its pair constraints actually force the original joint,
  giving exactly zero. Near a nondegenerate endpoint the solver works
  with distance to the closer endpoint. This retains small positive
  cells that would vanish in the subtraction $p_s-|t|$. A test with
  five cells of mass $10^{-8}$ and three equal remaining cells fits a
  minimum probability of approximately $4.32\times10^{-30}$.
- **Gaussian.** Constrained covariance fits use the
  [Speed–Kiiveri procedure](https://www2.stat.duke.edu/~mukee002/gmdfg.pdf).
  An unconstrained edge of the precision matrix vanishes at an interior
  solution. Tests check the prescribed covariance blocks and this inverse
  constraint.
- **KNN, neural and mixed.** For two variables the profile is native TC.
  A single Gaussian assigns all TC to order two. Purely discrete
  selections use the empirical distribution. Otherwise for three or
  more variables, estimate the order shares by quantile binning and
  scale them to native TC. Neural profiles bin samples from the joint
  flow. If binned TC is at most $10^{-9}$ nats, automatic binning retries
  with twice as many bins up to eight. No decomposition is returned
  when a positive TC cannot be allocated across orders or the native
  estimate is negative. A zero estimate gives a zero profile. Order
  shares can change with the bin count or fitted flow.

[Maximum-entropy tests](tests/test_maxent_definitions.py) check all
constrained margins and $H(Q)-H(P)=D(P\|Q)$ on 840 reproducible tables.
The latter equality follows when $\log Q$ is a linear combination of
features with matched expectations. The tests allow $10^{-10}$ in
marginal $L^1$ distance, plus rounding, and $2\times10^{-8}$ absolute
error in the projection identity. The real-arithmetic results
`log_linear_moments`, `maxent_gap` and `binary_optimum` state the proof
obligations explicitly.

### Redundancy lattices and spectra

For antichains $\alpha,\beta$, write $\alpha\preceq\beta$ if each
member of $\beta$ contains a member of $\alpha$. The partial value at
each node is the cumulative value minus the sum of all strict lower
atoms. ΦID uses this order on both sides. Reconstruction is unique on
any finite ranked order. [Lattice tests](tests/test_lattice_definitions.py)
enumerate the 1, 4, 18 and 166 single-lattice atoms for one to four inputs.
They check independent cumulative values at every node for three sources
and for a three-by-two product with 72 atoms, including grouped numeric
indices and symbolic observations. Two identical sources carrying
about $10^{-17}$ bits about the same target give all their information
to the redundant atom under all four discrete PID rules. For this
test the expected KL scores use relative tolerance $10^{-12}$, and
the signed local scores use $10^{-7}$ for their small mean.

| Method | Cumulative quantity and interpretation |
|---|---|
| PED | `hmin` takes the minimum local surprisal among allowed groups. Discrete `hsx` uses the surprisal of the union of matching events. |
| PID, `imin` | Average over targets of the minimum specific information, $E_y\min_A D(P(A\mid y)\|P(A))$. [Williams and Beer](https://arxiv.org/abs/1004.2515). |
| PID, `mmi` | Minimum of the expected MIs, with one MI per candidate group. [Barrett](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.91.052802) establishes the Gaussian univariate-target setting. Using the same rule with other targets is a redundancy choice. |
| PID, `ipm` | Minimum specificity minus minimum ambiguity. For one target this equals $\min_A h_A+h_Y-\min_A h_{AY}$ pointwise. [Finn and Lizier](https://www.mdpi.com/1099-4300/20/4/297). |
| PID, `isx` | Log likelihood ratio of the union of source events with the target. [Makkeh et al.](https://arxiv.org/abs/2002.03356). |
| ΦID | MMI takes the minimum over source–target pairs. Pointwise versions combine the two group surprisals and subtract the joint-group surprisal, using minima or unions. See [integrated decomposition](https://pmc.ncbi.nlm.nih.gov/articles/PMC12501198/) and [shared exclusions](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0282950). The minimum-surprisal extension is a library convention. |
| GID | Prior PED minus posterior PED on the **same posterior observations**, averaged under the posterior. Linearity gives the KL sum. [Varley, 2024](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0297128). |
| Representational complexity | $\sum_\alpha \pi_\alpha\min_{A\in\alpha}\lvert A\rvert/\sum_\alpha\pi_\alpha$. [Ehrlich et al.](https://arxiv.org/abs/2209.10438). `max` is an alternative statistic. A zero denominator is undefined and raises an error. Signed atoms can take the ratio outside the range of source sizes. |

The choice of redundancy is part of the mathematical definition. Expected
MMI and $I_{\min}$ do not supply a unique pointwise decomposition.
Individual signed or differential atoms need not be nonnegative. Differential
surprisals change with measurement units, and a minimum taken before
subtraction need not cancel a change of scale.

**Two-predictor dependency decomposition.** For predictor groups $A,B$
and target $T$, let $a=I(A;T)$, $b=I(B;T)$ and $j=I(A,B;T)$.
The candidate increments for $U_A$ are $a$, $I_{Q_i}(A,B;T)-b$ and
$I_{Q_k}(A,B;T)-b$. Here $Q_i=P(A,T)P(B,T)/P(T)$ on positive
target states and $Q_k$ keeps all three pairwise marginals at maximum
entropy. Take their minimum. Then $R=a-U_A$, $U_B=b-R$ and
$\mathrm{Syn}=j-a-b+R$. This is the edge-minimum construction of
[James et al.](https://arxiv.org/pdf/1709.06653) and
[Kay and Ince](https://arxiv.org/pdf/1803.02030).
Discrete and Gaussian implementations solve these constraints. For a
Gaussian law, the pairwise constraints specify the full covariance.
For the conditional product, the missing cross covariance is
$\Sigma_{AT}\Sigma_{TT}^{-1}\Sigma_{TB}$. Equivalently, the increments
for $A$ are $a$, $a-I_{Q_i}(A;B)$ and $I_{Q_k}(A;T\mid B)$. Using the
lower-MI predictor to compute this minimum protects a small contribution
from cancellation against the other predictor's information.

The KNN and mixed estimators approximate the conditional product by
permuting the lower-MI predictor three times. Each permutation keeps
the other predictor paired with the observed target. Discrete target
states define separate donor pools, and continuous targets use nearby
observations without replacement. The autoregressive flow instead
orders the groups by their column indices, draws the first conditional
on the target and fits the completed model on a training draw. Held-out
rows get an independent draw for evaluation. This fixed ordering makes
swapping groups interchange their unique contributions. Reordering
the coordinates within a group can still change a fitted flow.
For these estimators the predicted loss on the pairwise edge is the
fraction of binned joint MI lost in the pairwise fit, clipped to
$[0,1]$ and multiplied by native joint MI. The implementation uses
zero loss if binned joint MI is at most $10^{-9}$ bits or the native
estimate is nonpositive. These approximations can have sampling error
and negative contributions.

### Published decomposition examples

The [published-example tests](tests/test_published_definitions.py)
use the source distributions as well as the reported answers.

* [James et al., Figure 3 and Table I](https://arxiv.org/pdf/1709.06653#page=6)
  give the Sum, Pointwise Unique and Boom distributions. All four
  `I_dep` and `I_min` components agree within one unit of the last
  printed decimal place. For example, the `I_dep` estimate on Pointwise
  Unique assigns a quarter bit to each atom.
* [Varley, Table 1](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0297128)
  compares the uniform product on three bits with an XOR distribution.
  Using `hmin`, the one bit of total correlation is entirely in the
  top atom. The test checks all 18 atoms of the prior, posterior and
  difference.
* [Kay and Ince, Example 4](https://www.mdpi.com/1099-4300/20/4/240)
  use correlations $p=-0.2$, $q=0.7$ and $r=-0.7$. The population
  `I_dep` atoms and both decompositions of their sample correlations
  agree to four decimals after converting nats to bits. The population
  MMI row prints redundancy **0.4587** bits with zero unique information
  for both sources. The redundancy must equal the common individual MI

  $$
  R=-\frac{\log(1-0.7^2)}{2\log 2}
   =0.4857154239\ldots\,\text{bits}.
  $$

  The Lean theorem `kay_ince_mmi` bounds this expression strictly
  between 0.4857154 and 0.4857155. Thus the four-place value is
  **0.4857**. Adding the 0.7380 bits of synergy then gives 1.2237 bits,
  consistent with the joint MI. The printed value gives 1.1967 bits.
  The formula and the library result agree, so the regression preserves
  the mathematical value.

### Alpha synergy

Put $A_0=0$ and
$A_k(w)=\min_{|S|=k}[h_V(w)-h_{V\setminus S}(w)]$.
The order spectrum is $A_k-A_{k-1}$. The `max` and `avg` alternatives
replace the minimum. The KL spectrum takes the prior-minus-posterior
difference, TC uses the product prior, and the MI spectrum subtracts
conditional orders from marginal orders. The full sequence telescopes.
See [Varley on alpha synergy](https://arxiv.org/pdf/2402.08135).
Subsampling estimates an extremum over the sampled subsets. Differential
scores lack the monotonicity guarantee available for full enumeration
of discrete surprisals. The [order checks](tests/test_spectrum_definitions.py)
and [Gaussian tests](tests/test_gaussian_definitions.py) compare the
cumulative scores and each difference against the subset formulas for
all five estimators and all three aggregation rules.

Under the product prior the conditional score of a subset is the
sum of its univariate surprisals. The discrete TC spectrum uses this
identity on the observed support, with the same subsets in both laws.
The [Lean proof](formal/Information.lean) is `product_conditional`.
This avoids a false missing-support error when the product probability
is smaller than the floating-point range. A sampled test uses a law on
70 identical fair bits. Only two states are observed, even though
the product law has $2^{70}$ states. Enumerating all **subsets** can
still be expensive, independently of the size of the support.

## Continuous and mixed estimators

### Gaussian laws

For a nonsingular $d$-variate Gaussian with mean $m$ and covariance $C$,

$$
h(x)=\tfrac12\left[d\log(2\pi)+\log\det C+(x-m)^\top C^{-1}(x-m)\right],
\qquad H=\tfrac12\log\left[(2\pi e)^d\det C\right].
$$

For two Gaussian laws the reference value is

$$
2D(P\|Q)=\operatorname{tr}(C_Q^{-1}C_P)-d
+\log\det C_Q-\log\det C_P
+(m_Q-m_P)^\top C_Q^{-1}(m_Q-m_P).
$$

For scalars, $I=-\tfrac12\log(1-\rho^2)$. The code uses `log1p` to
retain small correlations. Marginals take principal submatrices of the
**same** covariance. Local TC previously recomputed marginal variances
even with a supplied covariance. With the diagonal covariance
$\operatorname{diag}(2,0.5)$ the maximum absolute local TC on 256 standard
normal pairs from NumPy seed 42 fell from 3.19 to under $2\times10^{-15}$.
Independence requires zero on every point in this example.

The global MI and CMI routines evaluate the Gaussian KL against the
conditional-independence model. For Cholesky factors $L_P,L_Q$ write
$B=L_Q^{-1}L_P$ and $u=L_Q^{-1}(m_Q-m_P)$. Then

$$
2D(P\|Q)=\|u\|^2+\sum_{i>j} B_{ij}^2
 +\sum_i (B_{ii}^2-1-2\log B_{ii}).
$$

Evaluating each diagonal term about one avoids cancellation. With
$\rho=10^{-10}$ the direct entropy difference rounded to zero. For
this pair, MI, TC, co-information, second-order connected information
and KL against the independent model now all give $5\times10^{-21}$
nats. The unit-change tests cover 700 covariance pairs with separate
coordinate scales ranging from $10^{-20}$ to $10^{20}$. The copula
helper maps average ranks $r$ through $\Phi^{-1}((r-1/2)/N)$ and
computes Pearson correlations of those scores. The covariance and
correlation conversion helpers reject nonsquare input. The tests include
reordered variables and covariance blocks.

Local scores center on the sample mean. With a fitted population covariance
the mean Mahalanobis term is $d$. With an external covariance there is no
such sample identity. Gaussian GID uses the same center for both laws.
Use the explicit mean arguments of Gaussian KL for shifted laws. Singular
laws lack a full-dimensional density. Invalid covariance inputs can give
an error or a nonfinite result, depending on the operation. The
[Gaussian checks](tests/test_gaussian_definitions.py) compare log densities
with SciPy and verify covariance constraints and spectral integrals.

The global differential entropy uses volume in the full coordinate
space, so a singular Gaussian has value $-\infty$. For an observation on
a positive-rank linear support the local score uses volume on that
support. Let $B$ be linearly independent coordinates of the marginal
$X$ and write $X=AB$ after centering. As long as conditioning preserves
the marginal rank, the volume correction is independent of the
conditional covariance,

$$
h(x\mid y)=h(b\mid y)+\tfrac12\log\det(A^\top A)
=h(b\mid y)+\tfrac12\log\frac{\operatorname{pdet} C_X}{\det C_B}.
$$

Here $\operatorname{pdet}$ multiplies the positive eigenvalues.
For $C_B=LL^\top$, the squared support volume of $AL$ equals
$\det((AL)^\top AL)$. Lean proves the [volume ratio](formal/Information.lean)
for any nonsingular $L$. A point mass or a loss of marginal rank under
conditioning gives a local score of $-\infty$ on the joint support.
The [regression cases](tests/test_gauntlet_gaussian.py) include an
empty conditioning group, independent noise, repeated channels and
a known direction within a higher-dimensional target.

A small angle between rows can contribute appreciable area when the
two rows have large physical units. For a sensitive fit the [sample
calculation](src/gaussian/empirical.rs) computes that area from exact
cross moments of the binary observations. Let $B$ contain the retained
centered rows divided by $\sqrt{N}$ and let $E=RB$ be their successive
orthogonal residuals, ordered by largest remaining physical variance.
The map $R$ is a permutation followed by a unit triangular matrix,
so $\det(R)^2=1$. If $AB$ gives the fitted rows in physical units and
$Q=(AB)E^\top$, then

$$
\det(A^\top A)=\frac{\det(Q^\top Q)}{\det(BB^\top)^2}.
$$

[Lean](formal/Information.lean) checks this identity for any such $R$ and
nonsingular $BB^\top$. Each row that lies exactly in the span retains
all its coefficients, even when some angles are very small. For a row
that only agrees to measurement precision, the calculation first looks
for a single direction that explains the row to that precision. Among
nearly parallel candidates it prefers a multiple that reproduces every
stored measurement. Otherwise it uses the first projection that meets
the residual tolerance below. This keeps rounding noise in a scaled
copy from acquiring a large coefficient on a channel with tiny physical
units. The decision applies to each row independently.

The centered slope itself can be a poor way to identify a stored
multiple if the observations have a large offset. The fit checks
whether any binary64 multiplier could reproduce the entire input row.
For a fixed $x$, the rounded value of $s|x|$ is nondecreasing for
$s\ge0$. Every mismatched observation therefore excludes one side of
the current multiplier. If several directions fit all stored values,
the smallest centered residual determines the choice. For a centered
channel $p$ and its best slope $b$, the excess squared error of a
different slope $c$ is $(c-b)^2\sum_i p_i^2$.
[Lean](formal/Information.lean) proves this equality and strict
optimality when $p$ has positive variance. This convention
cannot identify a unique source in every dataset. The [ambiguity
test](tests/test_gauntlet_gaussian.py) constructs 37 observations for
which both $1.8A$ and $1.799999986588955B$ give identical stored values.

On an exact tie in the centered residual, the fitted row is the mean
of the distinct projections. Repeated copies of an axis receive no
extra weight in this decision. For $r$ equally good fits $f_j$ with
$\lVert x-f_j\rVert^2=L$, the mean $\bar f$ satisfies

$$
\lVert x-\bar f\rVert^2
=L-\frac{1}{r}\sum_j\lVert f_j-\bar f\rVert^2\le L.
$$

[Lean](formal/Information.lean) checks the inequality for any nonempty
finite collection of fits. The average removes the dependence on input
order. It represents a choice among indistinguishable measurements.

The choice of measured coordinates can also matter in a fit with both
exact and approximate dependencies. For sensitive volumes with at
least two redundant coordinates, the [exact moments](src/core_math/moments.rs)
distinguish directions participating in exact linear relations after
centering. Proportional rows count as a single direction. For candidates
whose unexplained standard deviations, relative to their original
values, differ by less than the measurement tolerance, the fit gives
priority to such a relation. The [examples](tests/test_gauntlet_gaussian.py)
include both a rounded copy and a further exact copy of the rounded one.

#### Numerical rank of a Gaussian law

If observations determine the covariance, close linear relations can
be lost by rounding each entry independently. The [empirical Gaussian
calculation](src/gaussian/empirical.rs) uses two-part centered values
and products to recover small innovations on affected paths. With a
supplied covariance the entries define the model. A covariance computed
elsewhere may already contain rounding or regularization errors.

For example, consider centered sample rows $X$ and $Z$ of unit variance
with zero cross moment and let $Y=X+rZ$. At $r=2^{-34}$, the variance
$1+r^2$ rounds to one in binary64. The individual measurements can still
resolve $Y-X$. When the Gram matrix loses precision, the fitted model
projects the centered rows directly in binary units and repeats the
projection to remove any remaining component along an earlier row.
The [calculation](src/core_math/support.rs) treats a residual standard
deviation up to $16$ times machine epsilon times the original standard
deviation as numerical noise. This tolerance concerns the angle between
measured rows. It is not a statistical test. The regression slope
$b=\sum_i p_i x_i/\sum_i p_i^2$ gives $\sum_i p_i(x_i-bp_i)=0$
and $\sum_i x_i^2=b^2\sum_i p_i^2+\sum_i(x_i-bp_i)^2$.

When a fitted marginal contains several measurements of the same axis,
choosing a representative by position can introduce a signed error in a
different, small direction. The [measurement comparison](src/gaussian/measurements.rs)
aligns signs and binary units and compares the RMS of the centered
difference against $16\epsilon$ times the smaller standard deviation.
For uncentered differences $d_i$ and any offset $c$,
$(d_i-d_j)^2\le 2\sum_t(d_t-c)^2$. This gives a quick rejection
test. The final comparison uses exact moments.

The fit averages distinct measurements only within one marginal and
only when they have the same set of neighbors under this comparison.
This keeps the endpoints of a chain of close measurements separate.
An exact relation that connects a measurement to a distinct direction
outside the group takes precedence over pooling. A repeated observation
axis retains its physical contribution to the volume. The reference
calculation in the [support checks](tests/audit_support.py) uses rational
values to recover the common direction before rounding about its midrange.

For conditional densities and information, each marginal first resolves
its own coordinates. Expressing the marginal in successive innovations
allows a small direction to retain its own scale when conditioning.
Given marginal and conditional covariances $C$ and $K$ on the retained
coordinates and an invertible change of basis $A$,

$$
\frac{\det(ACA^\top)}{\det(AKA^\top)}
=\frac{\det C}{\det K}.
$$

[Lean](formal/Information.lean) checks this identity and the screening
inequality above. The density retains the factor for the change of
units. Resolving very small angles in a fitted law still depends on
the measurement precision and the rank convention.

The same calculation gives the fitted Gaussian conditional product for
multivariate targets. Let $P$ denote the orthogonal projection onto the
span of the centered target rows, and let $A,B$ be the two blocks of
centered source observations. Use the augmented rows

$$
U=[AP,\ A-AP,\ 0],\qquad V=[BP,\ 0,\ B-BP].
$$

Then $UU^\top=AA^\top$, $VV^\top=BB^\top$ and $UV^\top=APB^\top$.
Dividing all three Gram matrices by the same sample count preserves the
information ratio. This constructs the conditional product even when a
small residual variance would disappear in the completed covariance.
[Lean](formal/Information.lean) checks the residual identity and these
three matrix equalities under $P=P^\top=P^2$.

For a positive definite covariance $C$, let $P=C^{-1}$ and $b=P_{:,i}$.
Then $b^\top Cb=P_{ii}$. Write $s_j=\sqrt{C_{jj}}$ and assume that
$|E_{jk}|\le u s_js_k$ for the entrywise error $E$. The triangle
inequality gives

$$
\left|b^\top E b\right|\le u\left(\sum_j |b_j|s_j\right)^2.
$$

Several successive regressions can hide a direction even when no
individual residual is small. For the correlation matrix $R$, put
coordinate $i$ last. Each normalized pivot is at most one and the final
one is $1/(R^{-1})_{ii}$. Their product $\det R$ therefore bounds the
final pivot from below for every ordering. A small product triggers
a check of the inverse factor or a direct projection of the observations.
The [chain tests](tests/test_gauntlet_gaussian.py) compare both orders
of the sources and check the contribution of every observation.

For borderline pivots the [factorization](src/core_math.rs) compares
$P_{ii}$ with this bound for each column. It uses $u=2^{-53}$ as
the rounding scale for normal binary64 entries. An independent channel
has zero coefficient in the old columns and adds no uncertainty there.
[Lean](formal/Information.lean) checks the identity, the bound and the
positive variance conclusion when $P_{ii}$ strictly exceeds that bound.
The proof assumes the bound on $E$. It does not bound errors from
earlier computations or determine the rank of the population law.

For a singular model the [support calculation](src/core_math/support.rs)
selects an independent set in scaled coordinates. It checks small
candidate directions against principal submatrices before computing
volumes in the original units. The [tests](tests/test_gauntlet_gaussian.py)
include a full-dimensional model for collinear observations and a
rank-deficient fit to those same observations. The spectral estimator
uses a separate criterion for the rank of each frequency bin.

### Nearest neighbors

Use the distance $r$ to the $k$th other point. For an $L_p$ unit ball,

$$
V_{d,p}=\frac{(2\Gamma(1+1/p))^d}{\Gamma(1+d/p)},\qquad
V_{d,\infty}=2^d,\qquad
\hat h_i=\psi(N)-\psi(k)+\log V_{d,p}+d\log r_i .
$$

This is the radius convention for the
[Kozachenko–Leonenko estimator](https://dmitripavlov.org/scans/kozachenko-leonenko.pdf).
Previously the code used the cube volume for every norm. In two Euclidean
dimensions that added $\log(4/\pi)=0.241564\ldots$ nats. The correction
also applies to shared-radius conditional entropy, where $\psi(N)$ is
replaced by $\psi(n_Y+1)$, $d$ counts the coordinates in $X$, and $n_Y$
counts other points strictly inside the joint radius projected onto $Y$.

[KSG, Eqs. 8–9 and 23](https://arxiv.org/pdf/cond-mat/0305641) uses the
maximum **between** groups. Each group can use its own vector norm. The
implementation now takes the maximum of the requested within-group
$L_p$ distances for the joint search and uses matching projections.
Algorithm 1 uses strict counts and
$\psi(k)+\psi(N)-\psi(n_X+1)-\psi(n_Y+1)$.
Algorithm 2 counts inclusively at each projected radius of the selected
neighbors and uses $\psi(k)-1/k+\psi(N)-\psi(n_X)-\psi(n_Y)$.
The conditional estimator uses
$\psi(k)+\psi(n_Z+1)-\psi(n_{XZ}+1)-\psi(n_{YZ}+1)$
with strict counts, following
[Frenzel and Pompe](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.99.204101).
For scalar variables the joint maximum is Chebyshev for every $p$.

For [Wang, Kulkarni and Verdú](https://www.princeton.edu/~kulkarni/Papers/Journals/j068_2009_WangKulVer_TransIT.pdf)
the local KL score is $d(\log\nu_i-\log\rho_i)+\log[M/(N-1)]$.
Here $\rho_i$ excludes the query in the $N$ posterior observations and
$\nu_i$ searches all $M$ prior observations. Zero radii invalidate this
continuous-density ratio. Duplicate observations, exact ties and the
choice of optional jitter matter for neighbor estimators. The SciPy
tree helper now reserves the first column for the query even when
several points coincide. A strict ball of radius zero has zero neighbors.
For finite norms the helpers return a SciPy tree but use the native
distance calculation for the neighbor lists and radius counts. This
builds an additional index. An external tree with periodic boundaries
keeps SciPy's distance and rounding conventions.
There is no general finite-sample nonnegativity guarantee.

[Direct distance tests](tests/test_knn_definitions.py) use full SciPy
distance matrices with $p=1,1.5,2,\infty$. The previous power sum
could overflow or underflow even for a representable distance. For a
nonzero difference vector $x$ and $s=\max_i |x_i|$, the scaled norm is
$s(\sum_i (|x_i|/s)^p)^{1/p}$. The tree uses the same norm in the
search and the boundary counts. The tests independently calculate
distances in log space at $p=2,6,2000$ with scales $10^{-180},1,10^{180}$.
Changing the length unit by a positive factor $c$ adds $d\log c$ to
each entropy score and preserves both KSG counts. The Lean results
`lp_rescale`, `knn_entropy_scale` and `radius_events` prove these identities.

A spectrum or PID made from separately estimated marginal entropies
need not sum to a direct KSG
estimate on the same sample. Tests use the corresponding marginal scores
to check every order in the [spectra](tests/test_spectrum_definitions.py).

### Neural density estimates

The change of variables gives
$-\log p_X(x)=-\log p_Z(f(x))-\log|\det J_f(x)|$,
including the training standardization. The masks
implement autoregressive dependencies as in
[MADE](https://proceedings.mlr.press/v37/germain15.html) and
[masked autoregressive flows](https://arxiv.org/abs/1705.07057).
The particular transforms, optimizer and training settings are package
choices. A held-out mean negative log likelihood estimates cross entropy
against the fitted density. An entropy or information interpretation
depends on how well the fitted densities describe the data.

A mask omitted the context for the first coordinate in a multivariate
conditional layer. It now reaches all coordinates. For
$X_1=2Y+0.3Z$, with $Y,Z,X_2$ independent standard normals, the reference
$I(X_1,X_2;Y)=\tfrac12\log(1+4/0.09)$ is about 1.91 nats. A single
layer changed from about zero to 2.02 nats for this order, close to the
2.01 obtained after swapping coordinates. This is a statistical test.
A separate Rust test differentiates the transform numerically to check
the log Jacobian. Inversion uses a bound on the actual residual, and
missing context and unsupported dropout settings raise errors.

Flow KL draws from the posterior and averages the log ratio. GID evaluates
both densities on the same posterior observations. These averages agree
when the evaluation samples agree. The [flow tests](tests/test_flow_definitions.py)
also exercise change of units, held-out conditional scores and temporal
conditioning.

### Mixed discrete and continuous laws

The reference measure is counting measure times Lebesgue measure. Local
surprisal is $-\log p(d)-\log f(c\mid d)$. Consequently
$H(D,C)=H(D)+\sum_d p(d)h(C\mid d)$. For KL, use the posterior class
weights on $D(P_{C\mid d}\|Q_{C\mid d})$ and add $D(P_D\|Q_D)$.

* `gaussian` fits a Gaussian in each **retained** discrete group. Dropping
  a group pools its samples. For $I(D;C)$ this replaces the marginal
  mixture by a moment-matched Gaussian. Its entropy is an upper bound
  for a law with those moments, so the resulting approximation may
  exceed $H(D)$. This remains the default for compatibility.
* `gaussian_mixture` fits Gaussians for the full discrete labels. For a
  projected label $d_A$, the density is the sum of
  $p(d)\,\phi(c_B;m_{d,B},C_{d,BB})$ over all matching $d$. The new
  option computes that sum in log space and scores the observed samples.
  This preserves marginalization within one fitted model. The average
  is still a sample estimate. For a discrete label and continuous
  observations, `mixture_mi_le` proves the upper bound by label entropy
  for shared component densities and empirical class weights.
  Static measures and finite-history rates retain unselected labels
  when fitting components. Decay and impact fit the aligned system and
  target pair at each lag. A continuous-only pair has one component,
  even when other discrete rows distinguish subpopulations. In this case
  the lag-zero result can differ from the static mixture estimate.
  See the discussion of mixture entropy in
  [Kolchinsky and Tracey](https://artemyk.github.io/assets/pdf/papers/Kolchinsky_Tracey_2017_Estimating%20Mixture%20Entropy%20with%20Pairwise%20Distances.pdf).
* `knn` and `neural` estimate conditional densities within groups. Small
  classes and model error can dominate the estimate. A missing prior
  class with positive posterior mass implies infinite KL.

For a balanced binary $D$ and $C=10D+Z$ with 64 observations and standard
normal noise from NumPy seed 42, pooled MI is 1.85636 nats. The mixture
gives 0.693147 nats, close to $H(D)=\log 2$. The
[mixed tests](tests/test_mixed_definitions.py) reconstruct the densities
with SciPy and check class weights, KL direction, missing support,
purely discrete limits and time ordering.

## Time and interventions

### Rates, compression and template counts

* For a finite history of length $L$, KNN, neural and mixed rates use
  $H(X_t\mid X_{t-1},\ldots,X_{t-L})$. The corresponding MI, TC, DTC, O
  and S rates combine these values on the same aligned time range.
  Identifying a finite-history estimate with the limiting entropy rate
  requires assumptions about memory and stationarity.
* The discrete parser builds the [LZ78 dictionary](https://cs.nyu.edu/home/people/in_memoriam/roweis/csc310-2006/extras/ziv_lempel_1978_variable-rate.pdf).
  Its score is $c\log_2(c)/N$ for $c$ newly completed phrases, with
  zero for no phrases. It discards a final incomplete phrase. Joint
  symbols align columns in time. Conditioning by entropy difference
  uses the joint score minus the conditioning score. Finite strings
  need not obey Shannon inequalities. The cross parser now seeds the
  dictionary with the reference phrases and consumes whole phrases
  without overlap. This package convention differs from the
  [Ziv–Merhav cross parse](https://webee.technion.ac.il/people/merhav/papers/zmm.pdf).
  On `"abc"` with an empty reference, the score is $\log_2 3$. The
  old overlapping parser gives $2/3$ and is accessible with
  `method="syntropy"`. [Enumeration](tests/test_lz_definitions.py)
  covers all 3,969 pairs of binary words through length five.
* Sample entropy is $-\log(A/B)$ with $N-m$ extendible templates,
  $B$ matches at length $m$ and $A$ matches at $m+1$. The same-series
  statistic excludes self matches and by default scales the radius by
  the population standard deviation, rounded before multiplying by $r$.
  Cross-sample entropy standardizes each series by its own population
  standard deviation and retains cross pairs at equal times. A constant
  series maps to zero. The default uses
  maximum distance. Matches include the boundary at the computed
  distance. For the series $(0,1,2,3)$, $m=2$, Euclidean distance and
  raw $r=\sqrt{3}$, both templates still match at length three. Squaring
  the rounded radius had excluded the pair and given infinity in place
  of zero. The package returns infinity when no extension
  matches, including the undefined case $A=B=0$.
  See [Richman and colleagues](https://www.wavemetrics.com/sites/default/files/2018-10/04RichmanMoorman_SampleEntropyChapter.pdf)
  and the [template count tests](tests/test_knn_definitions.py).

  At zero cross-sample tolerance, let $u_i=Nx_i-\sum_j x_j$ and
  $V_X=N\sum_j x_j^2-(\sum_j x_j)^2$. Expressing a row in integer
  multiples of a binary unit leaves $z_i=u_i/\sqrt{V_X}$ unchanged.
  Equality of standardized values from two nonconstant rows is
  equivalent to equality of the signed squares $u_i|u_i|/V_X$ and
  $v_j|v_j|/V_Y$. The [implementation](src/knn/templates.rs) compares
  integer cross products. The [Lean results](formal/TemplateCounts.lean)
  cover the equality test and a sufficient separation bound for small
  positive radii. The [boundary tests](tests/test_gauntlet_knn.py)
  compare direct enumeration at a rounded distance and its neighbors.

### Gaussian spectral rates

For a two-sided spectral density matrix $S_f$ per hertz, let
$F= f_s S_f$, in units per cycle per sample. On $m$ equally spaced
DFT bins the Gaussian entropy rate in nats per sample is approximated by

$$
\bar H=\frac1{2m}\sum_{\ell=0}^{m-1}
  \left[d\log(2\pi e)+\log\det F_\ell\right].
$$

For MI each bin gives
$\tfrac12(\log\det F_X+\log\det F_Y-\log\det F_{XY})$.
TC uses the sum over univariate blocks in place of the two groups.
The other rates use the corresponding leave-one-out combinations. See
[Gaussian entropy rates](https://digicoll.lib.berkeley.edu/record/136876/files/CSD-02-1209.pdf)
and [Faes et al.](https://air.unimi.it/retrieve/55900bff-61ec-4de4-be20-c3284430e881/Faes_TSP_2022.pdf).

The frequency grid is periodic. Closing the final interval gives the
arithmetic mean of the bins. A trapezoid on the open grid missed the wrap
interval. The conversion adds $d\log f_s$ inside the brackets and cancels
in MI and TC. For 256 standard normal pairs from NumPy seed 42, window
length 16, changing $f_s$ from 1 to 17 previously changed the entropy
rate from 2.51868 to −0.13746. Both now give 2.66162. The
[spectral tests](tests/test_gaussian_definitions.py) check every bin and
average on odd and even grids with independent
[SciPy CSD](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.csd.html)
calls. For a [coupled VAR(1) process](tests/test_exhaustive_correctness.py)
the integral of the theoretical spectrum agrees with the entropy of
the innovation within $10^{-12}$ nats per sample. A log determinant
for a finite rate requires full spectral rank. Too few Welch
segments or singular matrices cannot justify a finite Gaussian rate.

For a fixed invertible map $X=LZ$, detrending, windowing and Fourier
transformation all commute with $L$. Consequently $F_X=LF_ZL^\top$
for real $L$, and the entropy per bin increases by $\log|\det L|$.
When the normalized spectral volume is small, the [Welch calculation](src/gaussian.rs)
uses orthogonalized time series and restores the log volume separately
for each required block. This protects nearly collinear sources before
forming cross products. An empty bin or unresolved rank still prevents
a finite rate. The [source transformation tests](tests/test_gauntlet_gaussian.py)
compare against the unmixed SciPy spectra with odd and even window lengths.

### Integrated mutual information, node roles and causal impact

The relevant sources are van Elteren, Quax and Sloot
[2022, Eqs. 7 and 11 and §3.2.4](https://doi.org/10.1016/j.physa.2022.126889)
and [2024, Eqs. 2–4 and Appendix A](https://doi.org/10.3390/e26121050).
The first paper uses discrete-time sums and fits exponential decay.
The second distinguishes the transient and persistent parts.

**Direction and conditioning.** The node-to-system curve is
$I(s_i(t);S(t+\Delta))$. The reverse curve is
$I(S(t);s_i(t+\Delta))$. Conditional snapshot tensors give the latter
through $H(\sum_s p_s q_s)-\sum_s p_s H(q_s)$, where $q_s$ is the
future-node distribution starting in state $s$. The Lean theorem
`snapshot_mi` proves this identity including zero weights. For numerical
stability both Markov and snapshot calculations evaluate
$\sum_s p_s D(q_s\|\sum_r p_r q_r)$, proved equivalent in
`snapshot_kl`. At zero lag
both directions give $H(s_i)$ because the node is part of the system.
Detailed balance $\pi_x P_{xy}=\pi_y P_{yx}$ implies stationarity
and $\pi_x(P^\Delta)_{xy}=\pi_y(P^\Delta)_{yx}$ for every integer
lag. Swapping the two states therefore preserves the joint law when
the initial law is $\pi$. The theorem `reversible_information` proves
equality of the two curves for any node observable under that hypothesis.
In general they differ. The [nonreversible example](tests/test_measure_definitions.py)
checks which curve agrees with the conditional tensors. The same file
checks the two directions for a noisy delayed copy at lags 0, 1 and 3
in all five sample estimators. The reference calculations align the
observations explicitly before forming the empirical table, correlation,
neighbor counts, conditional flow or Gaussian mixture.

At lag $\Delta$, a KSG estimate has $M=N-\Delta$ aligned observations.
Each observation has $M-1$ potential neighbors, so the static and
lagged estimators both require $1\le k<M$. The [short-window tests](tests/test_gauntlet_knn.py)
count distances directly for $M=k+1$ and $M=k+2$. Having enough points
to define the statistic does not imply a small estimation error.

The Gaussian curve fits the aligned observations at every lag with the
same [innovation calculation](#numerical-rank-of-a-gaussian-law) used
for local scores. For independent unit-variance $X,Z,U$, the two sources
$(X,X+rZ)$ recover $Z$ whenever $r\ne0$. Given the sources, the variance
of $Z+U$ falls from two to one. The information is therefore $\tfrac12\log 2$
nats for every resolved nonzero $r$. The [lag tests](tests/test_gauntlet_impact.py)
include changes of units and both time directions. A genuinely singular
joint fit still raises an error for the decay curve.

For a row-stochastic transition matrix $P$ the exact joint law at lag
$\Delta$ is $\operatorname{diag}(\pi_0)P^\Delta$. Each transition index
is a distinct full state even when the observation table maps several
indices to the same vector of node values. An initial partition
restricts and renormalizes $\pi_0$ and propagation uses the full $P$.
An empirical partition selects starting times in $0\le t<N-\max\Delta$
so the same starting times contribute at every lag. The unpartitioned
sample estimator uses all $N-\Delta$ pairs at each lag. Neither operation
conditions on remaining in that partition throughout the trajectory.
The default stationary law uses [Grassmann–Taksar–Heyman state
reduction](https://arxiv.org/html/2604.14347v1). Summing the outgoing
off-diagonal probabilities keeps very slow transitions visible. For
reducible chains, each closed class has its absorption probability from
a uniform start. Pass the intended initial law when the choice matters.

**Time convention.** The fit uses nonnegative amplitudes and a floor
$\omega$ with one or two exponential terms. Let $u=\Delta-\Delta_0$,
$T=\Delta_{\rm last}-\Delta_0$, and $b$ be the amplitude at the first
lag. For each transient $b e^{-cu}$, $c>0$, the alternatives are

| `horizon` | Contribution to $\mu$ |
|---|---|
| `"infinite"`, default | $b/c$ |
| `"finite"` | $b(1-e^{-cT})/c$ |
| `"discrete_infinite"` | $b/(1-e^{-c})$ |
| `"discrete_finite"` | $b(1-e^{-c(T+1)})/(1-e^{-c})$ |

Choose the discrete horizons to sum over unit steps, including the
first lag. The last observed lag is included in the finite sum. For
$b=1$ and $c=\log 2$ starting at zero the infinite sum gives 2 and
the default integral gives $1/\log 2$. The numerical model estimates
the floor from the last $\max(1,\lfloor n/5\rfloor)$ points. Its
continuous convention integrates positive excess by trapezoids over
the observed window. `discrete_finite` uses consecutive integer lags
and sums the signed excess over the floor. Negative MI estimates are
clipped to zero for the decay fit.

Exact Markov propagation supplies the curve. The fitted floor is an
extrapolation over the supplied time range. For a finite irreducible
aperiodic chain $P^\Delta$ converges to identical rows and the true MI
limit is zero. A slow mode can yield a positive fitted floor on a
shorter window. The fitter requires $cT\geq 1.5$ for each transient.
It rescales both axes during optimization and restores the original
units of the parameters and impact. For Eq. 4 the code min–max scales each of the two
node-by-partition tables globally, then subtracts the maximum scaled
$\omega$ from the maximum scaled $\mu$ per node. A constant table
contributes zero. The two maxima may occur in different partitions.

**Corrections and interventions.** Time-series PT uses the observed
joint and marginal support sizes per lag and per partition. The
conditional-tensor PT routine estimates occupied support with
`pt_bayescount`. With $r$ repeats for each of $s$ equally sampled
snapshots, the denominator in bits is $2rs\log 2$. Zero-weight
snapshots are omitted. For external, unequal snapshot weights the
balanced correction is only a heuristic. Omit `repeats` to evaluate
the weighted law directly.

Causal impact compares intervened node laws to controls in the direction
$D(P_{\mathrm{intervention}}\|P_{\mathrm{control}})$, summed over nodes.
This is a sum of marginal KL divergences. A positive mass outside
control support raises an error. For $\Gamma$ the discrete horizons
retain the full divergence, so an infinite sum with a positive fitted
floor diverges. The continuous options retain the historical transient
integral. The Hellinger helper uses
$\|\sqrt p-\sqrt q\|_2/\sqrt{2}$. These results require supplied
intervention distributions. An observational MI curve alone does
not identify an intervention effect. See the
[impact tests](tests/test_information_impact.py) and
[finite-law counterexamples](tests/test_measure_definitions.py).

## Embedded partial information decomposition

[Hourican et al., Appendix B and Fig. 1](https://arxiv.org/html/2609.13203v1)
is the specification for ePID. The underlying bottleneck ideas are
described by [Gondek and Hofmann](https://citeseerx.ist.psu.edu/document?doi=897c7ed1b2518dd5c6fcaa86305e80cb20764c68&repid=rep1&type=pdf)
and [Slonim and Tishby](https://proceedings.neurips.cc/paper/1999/file/be3e9d3f7d70537357c67bb3f4086846-Paper.pdf).
For focal source $S$, target $Y$, remainder $Z$ and embedding $E=f(Z)$,
the relevant quantities are

$$
\mathrm{nCMI}=\frac{I(S;Y\mid Z)}{H(Y)},\qquad
I(S;Y\mid E)=U_S+\mathrm{Syn}
$$

where the second identity uses a **single common** distribution for the
CMI and both atoms. The API reports full and embedded CMI before the
frequency cap. The default cap keeps the four most frequent levels and
pools the rest for each of $S,E,Y$ separately when necessary. Atoms and
their shares use the capped law and its target entropy. Consequently,
the reported unique and synergistic shares need not sum to the original
nCMI. A constant target gives zero normalized values by convention.

The clustering uses Jensen–Shannon costs with conditional counts,
smoothing $\alpha=0.5$, up to 40 refinement iterations and 2 through
12 clusters by default. Equal prototypes could collapse below the
minimum. A test with nine identical conditional profiles now preserves
the requested minimum of three distinct labels. When fewer remainder
states exist the embedding returns the available states. Setting
$\alpha=0$ now leaves observed conditional counts unsmoothed. An empty
conditional cell uses a uniform fallback. Limiting the number of
remainder variables by their MI with the target is optional screening.

The relative loss follows Appendix B.1, which uses the **absolute**
relative change. The signed difference in §2.5.2 would let arbitrarily
large increases pass. Coarsening can either create or remove conditional
dependence. The 5% default applies to proposed merges after initial
compression. The initial cluster limit can already exceed that loss.
For full CMI at most $10^{-12}$ bits the implementation uses remainder
MI as a merge safeguard when available. This is a package choice
motivated by Appendix C. The reported relative CMI change is infinite
if the embedded CMI then exceeds the threshold, zero if both vanish.

The rescaled redundancy option `irr` interpolates between
$\max(0,I(S;Y)+I(E;Y)-I(S,E;Y))$ and $\min(I(S;Y),I(E;Y))$ with
weight $I(S;E)/\min(H(S),H(E))$, using zero for a zero denominator.
See [Goodwell and Kumar](https://agupubs.onlinelibrary.wiley.com/doi/10.1002/2016WR020216).
For conservative amalgamation an atom is accessible to a group if an
element of its antichain is contained in the group. Access by both
groups means redundancy, access by one means unique information and
access by neither means synergy. [Independent tests](tests/test_epid_definitions.py)
check all 166 four-source antichains for each focal choice as well as
raw counts, smoothing, merging and normalization. The
[example tests](tests/test_epid.py) include the paper's synthetic cases.

## Verification

These are the results of the **12 December review**. For the later
builds, adversarial checks and expanded proofs, see the
[follow-up verification](GAUNTLET.md#verification).

### Evidence and limits

| Check | Result |
|---|---|
| Rust release tests | 24 passed on both Rust 1.85.1 and 1.96.1 |
| Python tests against the CPython 3.14 release wheel | 242 passed, including 11 `dit` and 13 `syntropy` comparisons |
| Core Python tests | 218 passed on each CPython minor from 3.9 through 3.14 |
| [Public Python function coverage](tests/check_measure_coverage.py) | 263 of 263 functions and helpers returned a result in the core suite |
| Independent upstream compatibility run | 200 passed, one Chao–Shen disagreement, PyTorch-specific tests excluded |
| Lean 4.36.0 and mathlib 4.36.0 | 69 named theorems built with warnings treated as errors |
| [Axiom check](formal/AxiomAudit.lean) | Only `propext`, `Classical.choice` and `Quot.sound` |
| Documentation | All 16 examples reproduced their displayed output, 35 displayed signatures matched the package, and all 10 pages built |

The primary checks are equation-level regressions. For example, the
[profile tests](tests/test_profile_definitions.py) independently fit
the binary pairwise model to the binned samples, reconstruct the
connected-information orders and check their calibration. They also
enumerate all subset sizes for TSE. The [lattice checks](tests/test_lattice_definitions.py)
compare cumulative values throughout the order, since reconstructing
the total alone can hide a misallocation between atoms.

The coverage check counts module-level Python functions defined with
public names in public modules, once per definition. It excludes
re-exports, private helpers, class methods and native entry points.
The totals were 67 discrete, 62 Gaussian, 42 KNN, 37 neural, 33 mixed,
12 impact, 5 ePID, 3 lattice and 2 general utility functions. A return
after an exception alone does not count. This check detects unexercised
functions. Only the test assertions check the numerical answers, and
coverage of every branch or parameter combination remains unverified.

The [Lean statements and proofs](formal/Information.lean) include
finite laws with zero cells, support-aware KL nonnegativity, the MI
chain rule, the bounds on normalized information, data processing,
the loss under deterministic compression, mixture scoring, ranked
inversion, binary maximum entropy, estimator identities, spectral
normalization, time reversal and the time sums. The [theorem guide](formal/README.md)
maps the results to names. The proof of `embedding_gap` writes the
change in CMI as the difference of two nonnegative losses. Neither
loss has to dominate. The theorem `chao_coverage_one` proves the strict
inequality for every term with $0<p_i<1$ and finite $N>0$ at unit
coverage.

These are real-arithmetic results under the hypotheses in the statements.
They do not certify the Rust or Python executable, floating-point error
bounds, finite-sample unbiasedness, training convergence or the
population accuracy of a particular dataset. The experiments cover
specified inputs, tolerances and seeds. A fitted decay, the number
of bins, smoothing, a sampling budget or a redundancy rule can change
an empirical conclusion.

### Comparison runs

The comparison versions were [dit 2.4](https://github.com/dit/dit)
and [syntropy at f6ca7508](https://github.com/thosvarley/syntropy/tree/f6ca7508ada126ead728f5be7a67ca20d6e96a7e).
The latter declares `syntropyx` 0.0.2. The repository tests explicitly
check the Chao–Shen difference against its inclusion term. For spectral
rates they compare all bins to upstream and use a periodic mean.
The separate compatibility run used unchanged upstream test files and
loaded this implementation under their expected import name. Its
`test_chao_shen_entropy` expects $\log 2$ for counts $(2,2)$, explaining
the single failure. The [finite-sample reference](#bias-and-prior-conventions)
gives the calculation. The external test was left intact.

The numerical comparisons in the benchmark scripts used the same
inputs as the published tables. Results here are absolute differences
in the task's own units. They describe the corrected implementation.
The [historical timings](https://github.com/cvanelteren/nthwise/tree/v0.2.0/benchmarks)
are preserved at v0.2.0. The [current benchmarks](benchmarks/README.md)
use the optimized implementation.

| Script | Tasks | Maximum absolute differences |
|---|---:|---|
| [dit](benchmarks/compare_dit.py) | 9 | $6.66\times10^{-16}$ for closed forms, $1.29\times10^{-10}$ for connected information, $2.93\times10^{-12}$ for `I_dep` |
| [syntropy](benchmarks/compare_bench.py) | 13 | $8.97\times10^{-8}$ for connected information, at most $2.58\times10^{-14}$ elsewhere, including $5.55\times10^{-17}$ for the periodic O-information rate |

The [project paper](paper/paper.md) now distinguishes the original
benchmark from the audit. The verification claim changed from all 201
upstream checks to 200 of 201 because of the inclusion term. Exact
agreement claims for iterative fits were qualified by numerical
tolerance. The methods now distinguish unit-step sums, integrals and
approximations in continuous decompositions.

### Reproduction

The audit used Linux, maturin 1.15.0 and rustc 1.96.1. The Rust suite
and a compilation check with Python bindings also ran with rustc 1.85.1.
Direct strict comparisons removed the dependency on a newer
`f64::next_down` for KSG-1. The core suite
used a release extension built for each interpreter with the audited
Python sources. NetworkX 3.2 emitted one deprecation warning about an
escape sequence on CPython 3.9.

| CPython | NumPy | SciPy | NetworkX | pytest |
|---|---|---|---|---|
| 3.9.4 | 1.26.4 | 1.13.1 | 3.2 | 8.3.2 |
| 3.10.20 | 2.2.6 | 1.15.2 | 3.4.2 | 9.1.1 |
| 3.11.13 | 2.3.3 | 1.16.2 | 3.5 | 8.3.5 |
| 3.12.9 | 2.2.0 | 1.15.2 | 3.5 | 8.3.2 |
| 3.13.0 | 2.3.4 | 1.16.3 | 3.5 | 8.3.5 |
| 3.14.10 | 2.5.5 | 1.18.1 | 3.7 | 9.2.0 |

Use an activated Python environment with the project dependencies,
pytest, maturin, `dit==2.4` and an absolute path to the specified
Syntropy checkout in `SYNTROPY_UPSTREAM_DIR`. Optional comparisons
are skipped if the corresponding package cannot be imported. Check
the skip summary before interpreting a local run.

```sh
export RAYON_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
cargo test --locked --release
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
maturin develop --locked --release
python tests/check_measure_coverage.py -q -rs
(cd formal && lake exe cache get && lake build &&
    lake env lean -DwarningAsError=true AxiomAudit.lean)
```

The coverage command runs pytest. Use `python -m pytest -q -rs tests`
to omit profiling. To run just the core suite, append
`--ignore=tests/test_comparison.py --ignore=tests/test_dit_comparison.py`
to either command from the repository root.

The release wheel was also built with `maturin build --locked --release`
and tested from an unpacked wheel directory. The offline build used
cached Cargo and Lake dependencies. The lock files specify the source
revisions. To repeat the benchmark comparisons without changing the
stored results and then run the upstream compatibility check on Linux
with the local extension built in place, use

```sh
work=$(mktemp -d)
cp benchmarks/_measure.py benchmarks/compare_bench.py benchmarks/compare_dit.py "$work/"
python "$work/compare_dit.py"
python "$work/compare_bench.py"
cp -R "$SYNTROPY_UPSTREAM_DIR/tests" "$work/"
ln -s "$SYNTROPY_UPSTREAM_DIR/examples" "$work/examples"
ln -s "$PWD/python/nthwise" "$work/syntropy"
(cd "$work" && python -m pytest -q -rs --runslow tests \
    --ignore=tests/test_neural.py --ignore=tests/test_neural_utils.py \
    -k 'not test_neural_imports')
```

**Source record.** This AI-assisted audit combined manual equation
comparison, primary articles, preprints, the local Zotero copies,
software sources and executable tests. The linked publications give
the specific definitions used. Evidence for the Chao–Shen equation
includes the text of the original paper available via Academia.edu,
the independent mathematical treatment by Vu, Yu and Kass and the R
implementation. The preprint version
and the library conventions for ePID are identified above. Differences
of definition and statistical approximation remain separate from
implementation errors.
