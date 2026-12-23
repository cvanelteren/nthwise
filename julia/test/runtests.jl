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
        @test_throws Nthwise.NthwiseError Lattices.build_single_lattice(99)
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
    end
end
