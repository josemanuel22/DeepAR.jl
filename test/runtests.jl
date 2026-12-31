using Test, DeepAR, Flux, Random

@testset "Gaussian DeepAR" begin
    @testset "Analytic likelihood" begin
        raw = Float32(log(expm1(1 - 1e-6)))
        output = Float32[0 2; raw raw]
        @test DeepAR._nll(output, Float32[2, 2]) ≈ log(2π)/2 + 1
        @test isfinite(DeepAR._nll(reshape(Float32[0, -1000], 2, 1), [1f0]))
        @test_throws DimensionMismatch DeepAR._nll(zeros(1, 2), [1, 2])
    end

    @testset "Optimizer direction and sequence alignment" begin
        model = Dense(zeros(Float32, 2, 1), zeros(Float32, 2))
        losses = train_DeepAR(model, ones(Float32, 8), DeepARParams(epochs=5))
        @test length(losses) == 5
        @test losses[end] < losses[1]
        @test model.weight[1] > 0
        @test_throws ArgumentError train_DeepAR(model, [1])
        @test_throws ArgumentError train_DeepAR(model, [1, Inf])
        @test_throws ArgumentError train_DeepAR(model, [1, 2], DeepARParams(η=0))
        @test_throws ArgumentError train_DeepAR(model, (), (), DeepARParams())
        @test_throws DimensionMismatch train_DeepAR(model, ([1],), (), DeepARParams())
        @test_throws DimensionMismatch train_DeepAR(model, ([1],), ([1, 2],), DeepARParams())
        @test_throws DimensionMismatch train_DeepAR(model, ones(2, 3))
    end

    @testset "Recurrent example and loaders" begin
        include(joinpath(@__DIR__, "..", "src", "example.jl"))
        @test isfinite(mae)
        @test length(losses) == 200
        @test all(isfinite, losses)
        @test size(prediction) == (8,)
        x = Flux.DataLoader(history[1:9]; batchsize=4, shuffle=false)
        y = Flux.DataLoader(reshape(history[2:10], 1, :); batchsize=4, shuffle=false)
        values = train_DeepAR(model, x, y, DeepARParams(epochs=2))
        @test length(values) == 6
        @test all(isfinite, values)
    end

    @testset "Forecasting without leakage" begin
        # A Gaussian random walk with known conditional mean and variance.
        walk = Dense(reshape(Float32[1, 0], 2, 1), zeros(Float32, 2))
        draw(ts) = forecast_paths(walk, ts, 2, 3; n_samples=16, rng=MersenneTwister(8))
        paths = draw([0, 3])
        @test paths == draw([0, 3, NaN, Inf])
        @test paths == draw([0 3])
        @test size(paths) == (3, 16)
        @test forescasting_DeepAR === forecasting_DeepAR
        @test forecasting_DeepAR(walk, [0, 3], 2, 3; n_samples=16, rng=MersenneTwister(8)) ≈ vec(sum(paths; dims=2)) / 16
        rng = MersenneTwister(8)
        previous = fill(3f0, 16)
        for h in 1:3
            previous .+= (log(2f0) + 1f-6) .* [randn(rng, Float32) for _ in 1:16]
            @test paths[h, :] ≈ previous
        end
        @test isempty(forecasting_DeepAR(walk, [0], 1, 0))
        @test_throws ArgumentError forecast_paths(walk, [0], 2, 1)
        @test_throws ArgumentError forecast_paths(walk, [0], 1, -1)
        @test_throws ArgumentError forecast_paths(walk, [0], 1, 1; n_samples=0)
    end
end
