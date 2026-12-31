# DeepAR.jl

[![CI](https://github.com/josemanuel22/DeepAR.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/josemanuel22/DeepAR.jl/actions/workflows/CI.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Train a recurrent network to predict a **distribution for the next observation**
and simulate paths beyond the last timestamp. This is a univariate Gaussian
implementation inspired by [Salinas et al., DeepAR](https://arxiv.org/abs/1704.04110).
It covers regularly spaced scalar series on CPU. It does not implement the
paper's full multi-series pipeline, covariates or count likelihoods.

## Install

Use Julia 1.10 or later. In a Julia REPL, press `]` and run

```text
activate --temp
add https://github.com/josemanuel22/DeepAR.jl Flux@0.16
```

For an unmerged branch, append `#branch-name` to the URL. From a checkout,
run `julia --project -e 'using Pkg; Pkg.instantiate()'` instead.

## Train and forecast

The [executable example](src/example.jl) holds out eight observations.
The model sees only the training prefix. The reported error illustrates
evaluation on one short series and is not a performance benchmark.

```julia
using DeepAR, Flux, Random

Random.seed!(42)
series = Float32[sin(t / 8) + 0.05 * randn() for t in 1:108]
history = series[1:100]
model = Chain(RNN(1 => 8), Dense(8 => 2))
losses = train_DeepAR(model, history, DeepARParams(epochs=12))
prediction = forecasting_DeepAR(model, history, length(history), 8;
                               n_samples=64, rng=MersenneTwister(7))
mae = sum(abs.(prediction .- series[101:108])) / 8
@show losses[1] losses[end] mae
```

## Estimate uncertainty

Continue with the trained model. Each column contains one possible future.
Compute quantiles **across paths** for each forecast time.

```julia
using Statistics

paths = forecast_paths(model, history, length(history), 8;
                       n_samples=1000, rng=MersenneTwister(12))
intervals = [quantile(row, [0.05, 0.5, 0.95]) for row in eachrow(paths)]
@assert size(paths) == (8, 1000)
```

These are pointwise model-based predictive intervals conditional on fitted
weights. Evaluate empirical coverage on held-out data before relying on them.

## Model and training objective

Supply a stateless Flux chain that maps `1 × time` to `2 × time` and also
accepts a trailing batch dimension at prediction time. Use causal layers
such as `RNN`, `GRU` or `LSTM` followed by a two-output linear layer.
The first output is the conditional mean. The second determines the scale
through `σ = softplus(raw) + 1e-6`.

For each observed transition the optimizer minimizes

```math
\ell_t = \tfrac12\log(2\pi) + \log\sigma_t +
         \frac{(y_{t+1}-\mu_t)^2}{2\sigma_t^2}.
```

Training uses the observed previous value and the exact Gaussian loss.
Forecasting draws a new value at every step and feeds it back into that path.
The general implementation recomputes each prefix. For long histories or
horizons, limit the context or simulate smaller groups of paths.

## API

| Function | Result |
| --- | --- |
| `train_DeepAR(model, series, params)` | Updates the model in place. Returns one mean negative log likelihood per epoch. |
| `train_DeepAR(model, inputs, targets, params)` | One update per aligned pair of batches per epoch. Each batch starts a fresh sequence. |
| `forecast_paths(model, ts, t₀, τ; n_samples=100, rng=...)` | A Float32 matrix of shape `τ × n_samples`, conditional on `ts[1:t₀]`. |
| `forecasting_DeepAR(model, ts, t₀, τ; kwargs...)` | A vector of Monte Carlo means for times `t₀+1` through `t₀+τ`. |

`DeepARParams(η=0.01, epochs=10)` configures Adam. Pass finite real vectors
or one-row matrices. Values are converted to Float32. Fit preprocessing
on the training set only. For loaders, pair `series[1:end-1]` with
`series[2:end]` using identical batch sizes and `shuffle=false`.
Use `Flux.DataLoader` with Flux 0.16.

## Migration and testing

- The older spelling `forescasting_DeepAR` remains an alias.
- The legacy `n_mean` keyword is accepted but ignored. Sampling now occurs
  only at prediction time. Use `n_samples` to control it.
- Losses are now negative log likelihoods. Lower is better, and either sign
  is possible for continuous densities.
- Run `julia --project -e 'using Pkg; Pkg.test()'` to test training,
  sampling, shape validation and the example.

## License and data attribution

The code is available under the [MIT license](LICENSE).

The original, unmodified `src/household_data_60min_singleindex.csv` is
distributed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Source: Open Power System Data (2020), [Data Package Household Data,
version 2020-04-15](https://data.open-power-system-data.org/household_data/2020-04-15/).
Primary data from CoSSMic. The example and tests use synthetic observations.
