module DeepAR

import Flux
using Random

export DeepARParams, train_DeepAR, forecasting_DeepAR, forescasting_DeepAR, forecast_paths

"""
    DeepARParams(; η=0.01, epochs=10, n_mean=100)

Adam learning rate and number of passes. The legacy n_mean field is
accepted for compatibility and ignored by the exact Gaussian likelihood.
"""
Base.@kwdef mutable struct DeepARParams
    η::Float64 = 1e-2
    epochs::Int = 10
    n_mean::Int = 100
end

function _series(x::AbstractArray{<:Real})
    (ndims(x) == 1 || (ndims(x) == 2 && size(x, 1) == 1)) ||
        throw(DimensionMismatch("expected a vector or 1 × time matrix"))
    isempty(x) && throw(ArgumentError("empty series"))
    y = Float32.(vec(x))
    all(isfinite, y) || throw(ArgumentError("expected finite Float32 observations"))
    return y
end

_scale(raw) = Flux.softplus(raw) + 1f-6

function _nll(output, target)
    size(output) == (2, length(target)) ||
        throw(DimensionMismatch("model must return a 2 × time matrix"))
    μ = output[1, :]
    σ = _scale.(output[2, :])
    terms = @. log(σ) + 0.5f0 * ((target - μ) / σ)^2
    return sum(terms) / length(target) + Float32(log(2π) / 2)
end

"""
    train_DeepAR(model, series, params=DeepARParams())
    train_DeepAR(model, inputs, targets, params)

Fit a univariate Gaussian model in place using teacher forcing. Return one
mean negative log likelihood per update. Each pair of loader batches is an
independent sequence, aligned by time. Use equal lengths and disable shuffling.
"""
function train_DeepAR(model, series::AbstractArray{<:Real}, params::DeepARParams=DeepARParams())
    x = _series(series)
    length(x) >= 2 || throw(ArgumentError("need at least two observations"))
    return train_DeepAR(model, (x[1:end-1],), (x[2:end],), params)
end

function train_DeepAR(model, inputs, targets, params::DeepARParams)
    params.epochs > 0 || throw(ArgumentError("epochs must be positive"))
    isfinite(params.η) && params.η > 0 || throw(ArgumentError("invalid learning rate"))
    length(inputs) == length(targets) || throw(DimensionMismatch("different batch counts"))
    length(inputs) > 0 || throw(ArgumentError("empty loaders"))
    state = Flux.setup(Flux.Adam(params.η), model)
    losses = Float64[]
    for _ in 1:params.epochs
        for (a, b) in zip(inputs, targets)
            x, y = _series(a), _series(b)
            length(x) == length(y) || throw(DimensionMismatch("unaligned batch lengths"))
            loss, grad = Flux.withgradient(model) do m
                _nll(m(reshape(x, 1, :)), y)
            end
            isfinite(loss) || throw(DomainError(loss, "nonfinite Gaussian loss"))
            Flux.update!(state, model, grad[1])
            push!(losses, loss)
        end
    end
    return losses
end

"""
    forecast_paths(model, ts, t₀, τ; n_samples=100, rng=Random.default_rng())

Condition on observations 1:t₀ and draw an independent trajectory per column.
Row h predicts time t₀+h. Uses a batched stateless Flux sequence model.
"""
function forecast_paths(model, ts::Union{AbstractVector,AbstractMatrix}, t₀::Integer,
                        τ::Integer; n_samples::Integer=100, rng::AbstractRNG=Random.default_rng())
    1 <= t₀ <= length(ts) || throw(ArgumentError("t₀ outside observed history"))
    τ >= 0 || throw(ArgumentError("negative horizon"))
    n_samples > 0 || throw(ArgumentError("n_samples must be positive"))
    ndims(ts) == 1 || size(ts, 1) == 1 || throw(DimensionMismatch("expected one series"))
    history = _series(view(ts, 1:t₀))
    paths = Matrix{Float32}(undef, t₀ + τ, n_samples)
    paths[1:t₀, :] .= history
    for t in t₀:(t₀ + τ - 1)
        # Re-evaluate the prefix so arbitrary stateless Flux chains can be used.
        output = model(reshape(paths[1:t, :], 1, t, n_samples))
        size(output) == (2, t, n_samples) ||
            throw(DimensionMismatch("model must return 2 × time × samples"))
        for j in 1:n_samples
            μ, raw = output[1, t, j], output[2, t, j]
            paths[t+1, j] = μ + _scale(raw) * randn(rng, Float32)
            isfinite(paths[t+1, j]) || throw(DomainError(t, "nonfinite forecast"))
        end
    end
    return paths[t₀+1:end, :]
end

"""Return the Monte Carlo mean at each horizon. See forecast_paths for keywords."""
function forecasting_DeepAR(model, ts, t₀, τ; kwargs...)
    paths = forecast_paths(model, ts, t₀, τ; kwargs...)
    return vec(sum(paths; dims=2)) ./ size(paths, 2)
end

"""Legacy spelling of forecasting_DeepAR."""
const forescasting_DeepAR = forecasting_DeepAR

end
