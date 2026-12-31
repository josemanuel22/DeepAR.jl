using DeepAR, Flux, Random

Random.seed!(42)
series = Float32[sin(t / 8) + 0.05 * randn() for t in 1:108]
history = series[1:100]
model = Chain(RNN(1 => 8), Dense(8 => 2))
losses = train_DeepAR(model, history, DeepARParams(epochs=200))
prediction = forecasting_DeepAR(model, history, length(history), 8;
                               n_samples=64, rng=MersenneTwister(7))
mae = sum(abs.(prediction .- series[101:108])) / 8
@show losses[1] losses[end] mae
