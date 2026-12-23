using Test
using Nthwise
using Nthwise.Lattices
using Nthwise.Discrete
using Nthwise.Gaussian
using Nthwise.KNN
using Nthwise.Neural
using Nthwise.Mixed
using Nthwise.Impact
using Nthwise.EPID

@testset "Nthwise.jl" begin
    @testset "Version & Error handling" begin
        @test !isempty(Nthwise.version())
        @test isfile(Nthwise.library_path())
        @test_throws Nthwise.NthwiseError Lattices.build_single_lattice(99)
    end

    @testset "Library resolution & JLL integration" begin
        orig = Nthwise.library_path()
        @test isfile(orig)

        # ENV["NTHWISE_LIB"] override takes highest priority in candidate list
        withenv("NTHWISE_LIB" => orig) do
            cands = Nthwise._default_lib_candidates()
            @test first(cands) == orig
        end

        # JLL integration hook respects is_available() and get_libnthwise_c_path()
        mock_avail = (is_available = () -> true, get_libnthwise_c_path = () -> orig)
        mock_unavail = (is_available = () -> false, get_libnthwise_c_path = () -> orig)
        mock_missing = (is_available = () -> true, get_libnthwise_c_path = () -> joinpath(tempdir(), "nonexistent_libnthwise_c.so"))
        @test Nthwise._jll_lib_path(mock_avail) == orig
        @test Nthwise._jll_lib_path(mock_unavail) === nothing
        @test Nthwise._jll_lib_path(mock_missing) === nothing

        # set_library! re-binds cleanly without breaking subsequent FFI calls
        @test Nthwise.set_library!(orig) == orig
        @test Nthwise.library_path() == orig
        @test !isempty(Nthwise.version())
    end

    @testset "Lattices" begin
        l2 = Lattices.build_single_lattice(2)
        @test length(l2) == 4
        @test !Lattices.is_product(l2)
        top = Lattices.top_idx(l2)
        bot = Lattices.bottom_idx(l2)
        totals = fill(2.0, 4)
        totals[top] = 3.0
        totals[bot] = 1.0
        pi = Lattices.mobius_inversion(l2, totals)
        @test isapprox(pi[bot], 1.0; atol = 1e-12)
        @test isapprox(pi[top], 0.0; atol = 1e-12)

        prod = Lattices.build_product_lattice(2, 2)
        @test length(prod) == 16
        @test Lattices.is_product(prod)
    end

    @testset "Discrete" begin
        xor_dict = Dict(
            (0, 0, 0) => 0.25,
            (0, 1, 1) => 0.25,
            (1, 0, 1) => 0.25,
            (1, 1, 0) => 0.25,
        )
        @test isapprox(Discrete.shannon_entropy(xor_dict).avg, 2.0; atol = 1e-12)
        @test isapprox(Discrete.mutual_information([1], [3], xor_dict), 0.0; atol = 1e-12)
        @test isapprox(Discrete.mutual_information([1, 2], [3], xor_dict), 1.0; atol = 1e-12)
        @test isapprox(Discrete.conditional_mutual_information([1], [3], [2], xor_dict), 1.0; atol = 1e-12)
        @test isapprox(Discrete.total_correlation(xor_dict).avg, 1.0; atol = 1e-12)
        @test isapprox(Discrete.dual_total_correlation(xor_dict).avg, 2.0; atol = 1e-12)
        @test isapprox(Discrete.o_information(xor_dict).avg, -1.0; atol = 1e-12)
        @test isapprox(Discrete.co_information(xor_dict).avg, -1.0; atol = 1e-12)

        idep = Discrete.idep_partial_information_decomposition([1], [2], [3], xor_dict)
        @test isapprox(idep.syn, 1.0; atol = 1e-9)
        @test isapprox(idep.red, 0.0; atol = 1e-9)

        pid = Discrete.partial_information_decomposition([1, 2], [3], xor_dict; redundancy_function = "imin")
        @test length(pid.avg) == 4
        @test isapprox(pid.avg[((1, 2),)], 1.0; atol = 1e-12)

        ci = Discrete.connected_information(xor_dict)
        @test length(ci) == 2
        @test isapprox(ci[1], 0.0; atol = 1e-6)
        @test isapprox(ci[2], 1.0; atol = 1e-6)

        lz = Discrete.lempel_ziv_complexity([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        @test isfinite(lz) && lz > 0.0
    end

    @testset "Gaussian" begin
        rho = 0.6
        cov2 = [1.0 rho; rho 1.0]
        mi = Gaussian.mutual_information([1], [2], cov2)
        @test isapprox(mi, -0.5 * log(1.0 - rho^2); atol = 1e-12)
        @test isapprox(Gaussian.total_correlation(cov2), mi; atol = 1e-12)

        cov4 = [i == j ? 1.0 : 0.5 for i in 1:4, j in 1:4]
        @test Gaussian.o_information(cov4) > 0.0

        pid = Gaussian.partial_information_decomposition([1, 2], [3]; cov = cov4, redundancy_function = "mmi")
        @test length(pid.avg) == 4
        @test isapprox(sum(values(pid.avg)), Gaussian.mutual_information([1, 2], [3], cov4); atol = 1e-10)

        sa = Gaussian.simulated_annealing(cov4, 3; objective = "o_information", iters_per_temperature = 10, seed = 42)
        @test length(sa.best_set) == 3
        @test all(1 .<= sa.best_set .<= 4)
    end

    @testset "KNN, Neural, Mixed" begin
        # Deterministic LCG normal generator so tests need no external RNG package
        state = Ref(UInt64(987654321))
        function next_u()
            state[] = state[] * UInt64(6364136223846793005) + UInt64(1442695040888963407)
            return Float64((state[] >> 11) & ((UInt64(1) << 53) - 1)) / Float64(UInt64(1) << 53)
        end
        function next_n()
            u1 = max(next_u(), 1e-12)
            u2 = next_u()
            return sqrt(-2.0 * log(u1)) * cos(2pi * u2)
        end

        n = 250
        data_vs = Matrix{Float64}(undef, 2, n)
        data_sv = Matrix{Float64}(undef, n, 2)
        disc = Matrix{Int64}(undef, 1, n)
        cont = Matrix{Float64}(undef, 1, n)
        for t in 1:n
            x = next_n()
            y = 0.8 * x + 0.6 * next_n()
            data_vs[1, t] = x
            data_vs[2, t] = y
            data_sv[t, 1] = x
            data_sv[t, 2] = y
            b = Int64(t % 2)
            disc[1, t] = b
            cont[1, t] = (b == 1 ? 2.5 : -2.5) + 0.5 * next_n()
        end

        kmi = KNN.mutual_information([1], [2], data_vs; k = 5)
        @test 0.2 < kmi.avg < 0.9

        mmi = Mixed.mutual_information(disc, cont; continuous_estimator = "gaussian_mixture", k = 5)
        @test 0.60 < mmi.avg < 0.72

        f = Neural.NormalizingFlow(2; config = Neural.FlowConfig(num_layers = 2, hidden_features = 16, seed = 7))
        @test Neural.flow_dim(f) == 2
        Neural.fit!(f, data_sv; config = Neural.TrainConfig(num_epochs = 10, batch_size = 64, seed = 7))
        ev = Neural.evaluate(f, data_sv)
        @test isfinite(ev.avg)
        @test length(ev.local_values) == n
    end

    @testset "Impact & ePID" begin
        lags = Float64.(0:5)
        vals = 0.2 .+ 0.8 .* exp.(-0.5 .* lags)
        fit = Impact.fit_decay_curve(lags, vals; model = "single_exp", horizon = "infinite")
        @test isapprox(fit.asymptotic, 0.2; atol = 1e-3)
        @test isapprox(fit.impact, 1.6; atol = 1e-2)

        n = 400
        data = Matrix{Int64}(undef, 3, n)
        for t in 1:n
            a = Int64((t - 1) % 2)
            b = Int64(((t - 1) ÷ 2) % 2)
            data[1, t] = a
            data[2, t] = b
            data[3, t] = xor(a, b)
        end
        pair = EPID.epid_pair(data, 1, 3; redundancy = "mmi", max_cardinality = nothing)
        @test pair.source_idx == 1
        @test pair.target_idx == 3
        @test isapprox(pair.synergistic, 1.0; atol = 1e-6)

        net = EPID.epid_network(data; redundancy = "mmi", max_cardinality = nothing)
        @test size(net.synergistic) == (3, 3)
        @test isapprox(net.synergistic[1, 3], 1.0; atol = 1e-6)

        xor_dict = Dict(
            (0, 0, 0) => 0.25,
            (0, 1, 1) => 0.25,
            (1, 0, 1) => 0.25,
            (1, 1, 0) => 0.25,
        )
        pid = Discrete.partial_information_decomposition([1, 2], [3], xor_dict; redundancy_function = "imin")
        @test isapprox(Discrete.representational_complexity(pid.avg), 2.0; atol = 1e-12)
        amalg = EPID.amalgamate_multivariate_pid(pid.avg, 1)
        @test isapprox(amalg.synergistic, 1.0; atol = 1e-12)
        @test isapprox(amalg.redundant, 0.0; atol = 1e-12)

        # Lattices Python-parity aliases
        @test length(Lattices.load_lattice(2)) == 4
        @test length(Lattices.construct_product_lattice(2, 2)) == 16

        # Discrete temporal impact + asymptotic
        d_dec = Discrete.information_decay(data; lags = 0:3)
        @test size(d_dec) == (3, 4)
        d_imp = Discrete.information_impact(data; lags = 0:3, model = "single_exp")
        @test length(d_imp.asymptotic) == 3
        d_asym = Discrete.asymptotic_information(data; lags = 0:3, model = "single_exp")
        @test isapprox(d_asym, d_imp.asymptotic; atol = 1e-12)

        # Gaussian neg_o_information & temporal impact
        cov4 = [i == j ? 1.0 : 0.5 for i in 1:4, j in 1:4]
        @test isapprox(Gaussian.neg_o_information(cov4), -Gaussian.o_information(cov4); atol = 1e-12)
        g_ts = [sin(0.2 * t + i) + 0.1 * cos(0.7 * t * i) for i in 1:2, t in 1:80]
        g_dec = Gaussian.information_decay(g_ts; lags = 1:4)
        @test size(g_dec) == (2, 4)
        g_asym = Gaussian.asymptotic_information(g_ts; lags = 1:4, model = "single_exp")
        @test length(g_asym) == 2

        # KNN aliases, local_precompute_sources, and temporal impact
        @test isapprox(KNN.mutual_information_1([1], [2], g_ts; k = 5).avg, KNN.mutual_information([1], [2], g_ts; k = 5, algorithm = 1).avg; atol = 1e-12)
        @test isapprox(KNN.mutual_information_2([1], [2], g_ts; k = 5).avg, KNN.mutual_information([1], [2], g_ts; k = 5, algorithm = 2).avg; atol = 1e-12)
        @test isapprox(KNN.total_correlation_1(g_ts; k = 5).avg, KNN.total_correlation(g_ts; k = 5, algorithm = 1).avg; atol = 1e-12)
        @test isapprox(KNN.total_correlation_2(g_ts; k = 5).avg, KNN.total_correlation(g_ts; k = 5, algorithm = 2).avg; atol = 1e-12)
        pre = KNN.local_precompute_sources(g_ts; k = 5)
        @test length(pre) == 3 && haskey(pre, (1, 2))
        k_dec = KNN.information_decay(g_ts; lags = 1:3, k = 5)
        @test size(k_dec) == (2, 3)

        # Mixed newly added measures (spectra, mi_rate, tse, information_decay)
        disc_m = Matrix{Int64}(undef, 1, 80)
        cont_m = Matrix{Float64}(undef, 2, 80)
        for t in 1:80
            disc_m[1, t] = Int64(t % 2)
            cont_m[1, t] = (t % 2 == 1 ? 1.5 : -1.5) + 0.3 * sin(0.31 * t)
            cont_m[2, t] = 0.5 * cont_m[1, t] + 0.4 * cos(0.53 * t)
        end
        @test isfinite(Mixed.tse_complexity(disc_m, cont_m))
        @test length(Mixed.partial_entropy_spectra(disc_m, cont_m).avg) == 3
        @test isfinite(Mixed.mutual_information_rate([1], [2], disc_m, cont_m; lag = 1).avg)
        @test size(Mixed.information_decay(disc_m, cont_m; lags = 1:3)) == (3, 3)

        # Neural lifecycle aliases & newly added measures
        nf = Neural.initialize_flow(2; num_layers = 2, hidden_features = 8, seed = 3)
        data_sv = permutedims(g_ts)
        Neural.train_flow(nf, data_sv; batch_size = 32, num_epochs = 4, seed = 3)
        @test isfinite(Neural.evaluate_flow(nf, data_sv).avg)
        fc = Neural.FlowConfig(num_layers = 1, hidden_features = 8, seed = 3)
        tc = Neural.TrainConfig(batch_size = 32, num_epochs = 4, seed = 3)
        @test length(Neural.partial_entropy_spectra([1, 2], data_sv; flow_config = fc, train_config = tc).avg) == 2
        @test isfinite(Neural.differential_entropy_rate([1], data_sv; lag = 1, flow_config = fc, train_config = tc).avg)

        # Impact conditional, pt_bayescount, panzeri_treves_decay_bias, hellinger_distance, partitioned
        c1 = Array{Float64}(undef, 4, 2, 2)
        c2 = Array{Float64}(undef, 4, 2, 2)
        for l in 1:4, nd in 1:2
            p0 = 0.9 - 0.1 * (l - 1)
            c1[l, nd, 1] = p0; c1[l, nd, 2] = 1.0 - p0
            c2[l, nd, 1] = 1.0 - p0; c2[l, nd, 2] = p0
        end
        cond_map = Dict(:a => c1, :b => c2)
        snaps = Dict(:a => 0.5, :b => 0.5)
        md = Impact.mutual_information_decay(cond_map, snaps)
        @test size(md.px) == (4, 2, 2) && size(md.mi) == (4, 2)
        @test isfinite(Impact.pt_bayescount([0.5, 0.5], 20))
        bias = Impact.panzeri_treves_decay_bias(md.px, cond_map, 20)
        @test size(bias) == (4, 2)
        @test size(Impact.hellinger_distance(c1, c2)) == (4, 2)
        ifc = Impact.information_impact_from_conditional(cond_map, snaps; repeats = 20, model = "single_exp")
        @test length(ifc.impact) == 2 && size(ifc.px) == (4, 2, 2)
        part = [Int64(t <= 200 ? 0 : 1) for t in 1:n]
        pimp = Impact.partitioned_information_impact(data, part; lags = 0:3, model = "single_exp", min_samples = 20)
        @test size(pimp.impact) == (2, 3)
    end
end
