test_that("version and lattice operations work", {
  expect_true(nchar(nthwise_version()) >= 5)
  l2 <- lattice_single(2L)
  expect_equal(l2$length, 4L)
  totals <- rep(2.0, 4)
  totals[l2$top_idx] <- 3.0
  totals[l2$bottom_idx] <- 1.0
  pi <- lattice_mobius_inversion(l2, totals)
  expect_equal(pi[l2$bottom_idx], 1.0, tolerance = 1e-12)
  expect_equal(pi[l2$top_idx], 0.0, tolerance = 1e-12)

  prod <- lattice_product(2L, 2L)
  expect_equal(prod$length, 16L)
})

test_that("discrete measures and PID match analytical XOR values", {
  states <- matrix(
    c(0L, 0L, 0L,
      0L, 1L, 1L,
      1L, 0L, 1L,
      1L, 1L, 0L),
    nrow = 4L, byrow = TRUE
  )
  xor_dist <- discrete_dist(states, rep(0.25, 4L))
  expect_equal(discrete_shannon_entropy(xor_dist)$avg, 2.0, tolerance = 1e-12)
  expect_equal(discrete_mutual_information(1L, 3L, xor_dist), 0.0, tolerance = 1e-12)
  expect_equal(discrete_mutual_information(c(1L, 2L), 3L, xor_dist), 1.0, tolerance = 1e-12)
  expect_equal(discrete_conditional_mutual_information(1L, 3L, 2L, xor_dist), 1.0, tolerance = 1e-12)
  expect_equal(discrete_total_correlation(xor_dist)$avg, 1.0, tolerance = 1e-12)
  expect_equal(discrete_dual_total_correlation(xor_dist)$avg, 2.0, tolerance = 1e-12)
  expect_equal(discrete_o_information(xor_dist)$avg, -1.0, tolerance = 1e-12)
  expect_equal(discrete_co_information(xor_dist)$avg, -1.0, tolerance = 1e-12)

  idep <- discrete_idep_pid(1L, 2L, 3L, xor_dist)
  expect_equal(idep$syn, 1.0, tolerance = 1e-9)
  expect_equal(idep$red, 0.0, tolerance = 1e-9)

  pid <- discrete_pid(c(1L, 2L), 3L, xor_dist, redundancy_function = "imin")
  expect_equal(length(pid), 4L)
  expect_equal(unname(pid[["((0, 1),)"]] ), 1.0, tolerance = 1e-12)

  ci <- discrete_connected_information(xor_dist)
  expect_equal(length(ci), 2L)
  expect_equal(ci[2], 1.0, tolerance = 1e-6)
})

test_that("gaussian measures, PID, and simulated annealing work", {
  rho <- 0.6
  cov2 <- matrix(c(1.0, rho, rho, 1.0), nrow = 2L)
  mi <- gaussian_mutual_information(1L, 2L, cov2)
  expect_equal(mi, -0.5 * log(1.0 - rho^2), tolerance = 1e-12)
  expect_equal(gaussian_total_correlation(cov2), mi, tolerance = 1e-12)

  cov4 <- matrix(0.5, nrow = 4L, ncol = 4L)
  diag(cov4) <- 1.0
  expect_gt(gaussian_o_information(cov4), 0.0)

  gpid <- gaussian_pid(c(1L, 2L), 3L, cov = cov4, redundancy_function = "mmi")
  expect_equal(sum(gpid), gaussian_mutual_information(c(1L, 2L), 3L, cov4), tolerance = 1e-10)

  sa <- gaussian_simulated_annealing(cov4, 3L, objective = "o_information", iters_per_temperature = 10L, seed = 42L)
  expect_equal(length(sa$best_set), 3L)
  expect_true(all(sa$best_set >= 1L & sa$best_set <= 4L))
})

test_that("KNN, mixed, and neural estimators run cleanly", {
  set.seed(123)
  n <- 250L
  x <- rnorm(n)
  y <- 0.8 * x + 0.6 * rnorm(n)
  data_vs <- rbind(x, y)
  data_sv <- cbind(x, y)

  kmi <- knn_mutual_information(1L, 2L, data_vs, k = 5L)
  expect_gt(kmi$avg, 0.2)
  expect_lt(kmi$avg, 0.9)

  b <- rep(c(0L, 1L), length.out = n)
  cont <- matrix(ifelse(b == 1L, 2.5, -2.5) + 0.5 * rnorm(n), nrow = 1L)
  disc <- matrix(b, nrow = 1L)
  mmi <- mixed_mutual_information(disc, cont, continuous_estimator = "gaussian_mixture", k = 5L)
  expect_gt(mmi$avg, 0.60)
  expect_lt(mmi$avg, 0.72)

  flow <- neural_flow_new(2L, 0L, num_layers = 2L, hidden_features = 16L, seed = 7L)
  neural_flow_fit(flow, data_sv, batch_size = 64L, num_epochs = 10L, seed = 7L)
  ev <- neural_flow_evaluate(flow, data_sv)
  expect_true(is.finite(ev$avg))
  expect_equal(length(ev$local), n)
})

test_that("impact decay fitting and ePID match analytical expectations", {
  lags <- as.numeric(0:5)
  vals <- 0.2 + 0.8 * exp(-0.5 * lags)
  fit <- impact_fit_decay_curve(lags, vals, model = "single_exp", horizon = "infinite")
  expect_equal(fit$asymptotic, 0.2, tolerance = 1e-3)
  expect_equal(fit$impact, 1.6, tolerance = 1e-2)

  n <- 400L
  a <- as.integer((seq_len(n) - 1L) %% 2L)
  b <- as.integer(((seq_len(n) - 1L) %/% 2L) %% 2L)
  c_xor <- bitwXor(a, b)
  data <- rbind(a, b, c_xor)

  pair <- epid_pair(data, 1L, 3L, redundancy = "mmi", max_cardinality = NULL)
  expect_equal(pair$synergistic, 1.0, tolerance = 1e-6)

  net <- epid_network(data, redundancy = "mmi", max_cardinality = NULL)
  expect_equal(dim(net$synergistic), c(3L, 3L))
  expect_equal(net$synergistic[1L, 3L], 1.0, tolerance = 1e-6)

  states <- matrix(
    c(0L, 0L, 0L, 0L, 1L, 1L, 1L, 0L, 1L, 1L, 1L, 0L),
    nrow = 4L, byrow = TRUE
  )
  xor_dist <- discrete_dist(states, rep(0.25, 4L))
  pid <- discrete_pid(c(1L, 2L), 3L, xor_dist, redundancy_function = "imin")
  expect_equal(discrete_representational_complexity(pid), 2.0, tolerance = 1e-12)
  amalg <- epid_amalgamate_multivariate_pid(pid, 1L)
  expect_equal(amalg$synergistic, 1.0, tolerance = 1e-12)
  expect_equal(amalg$redundant, 0.0, tolerance = 1e-12)
})

test_that("newly added parity measures work across all domains", {
  set.seed(42)
  n <- 120L
  a <- as.integer((seq_len(n) - 1L) %% 2L)
  b <- as.integer(((seq_len(n) - 1L) %/% 2L) %% 2L)
  dmat <- rbind(a, b, bitwXor(a, b))

  expect_true(is.finite(discrete_lz_dual_total_correlation(dmat)))
  expect_true(is.finite(discrete_lz_s_information(dmat)))
  expect_true(is.finite(discrete_lz_o_information(dmat)))
  expect_equal(dim(discrete_information_decay(dmat, lags = 0:3)), c(3L, 4L))
  expect_equal(length(discrete_asymptotic_information(dmat, lags = 0:3, model = "single_exp")), 3L)

  cov4 <- matrix(0.5, nrow = 4L, ncol = 4L)
  diag(cov4) <- 1.0
  expect_equal(gaussian_neg_o_information(cov4), -gaussian_o_information(cov4), tolerance = 1e-12)
  expect_equal(length(gaussian_fftfreqs_hz(16L, 1.0)), 16L)

  gdata <- rbind(rnorm(n), rnorm(n))
  gdata[2L, ] <- 0.7 * gdata[1L, ] + 0.5 * gdata[2L, ]
  expect_equal(length(gaussian_local_mutual_information(1L, 2L, gdata)), n)
  expect_equal(length(gaussian_partial_entropy_spectra(gdata)$avg), 2L)
  expect_equal(dim(gaussian_information_decay(gdata, lags = 1:3)), c(2L, 3L))

  expect_equal(knn_mutual_information_1(1L, 2L, gdata, k = 5L)$avg, knn_mutual_information(1L, 2L, gdata, k = 5L, algorithm = 1L)$avg, tolerance = 1e-12)
  expect_equal(knn_mutual_information_2(1L, 2L, gdata, k = 5L)$avg, knn_mutual_information(1L, 2L, gdata, k = 5L, algorithm = 2L)$avg, tolerance = 1e-12)
  expect_equal(length(knn_local_precompute_sources(gdata, k = 5L)), 3L)
  expect_equal(dim(knn_information_decay(gdata, lags = 1:3, k = 5L)), c(2L, 3L))

  disc_m <- matrix(a, nrow = 1L)
  cont_m <- gdata
  expect_equal(length(mixed_partial_entropy_spectra(disc_m, cont_m)$avg), 3L)
  expect_true(is.finite(mixed_mutual_information_rate(1L, 2L, disc_m, cont_m, lag = 1L)$avg))
  expect_equal(dim(mixed_information_decay(disc_m, cont_m, lags = 1:3)), c(3L, 3L))

  c1 <- array(0.5, dim = c(4L, 2L, 2L))
  c2 <- array(0.5, dim = c(4L, 2L, 2L))
  for (l in 1:4) {
    p0 <- 0.9 - 0.1 * (l - 1)
    c1[l, , 1L] <- p0; c1[l, , 2L] <- 1.0 - p0
    c2[l, , 1L] <- 1.0 - p0; c2[l, , 2L] <- p0
  }
  md <- impact_mutual_information_decay(list(c1, c2), c(0.5, 0.5))
  expect_equal(dim(md$mi), c(4L, 2L))
  expect_true(is.finite(impact_pt_bayescount(c(0.5, 0.5), 20L)))
  expect_equal(dim(impact_hellinger_distance(c1, c2)), c(4L, 2L))
  ifc <- impact_from_conditional(list(c1, c2), c(0.5, 0.5), repeats = 20L, model = "single_exp")
  expect_equal(length(ifc$impact), 2L)
})
