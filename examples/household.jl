using DeepAR, Flux, Random, Statistics, Dates

# Read the fixed OPSD single-index export, including the preceding meter reading.
function hourly_usage()
    name = "DE_KN_residential3_circulation_pump"
    file = joinpath(@__DIR__, "..", "src", "household_data_60min_singleindex.csv")
    first = DateTime(2017, 1, 1) - Hour(1)
    meter = Float64[]
    open(file) do io
        header = split(readline(io), ',')
        col = only(findall(==(name), header))
        flag = only(findall(==("interpolated"), header))
        for line in eachline(io)
            startswith(line, "2016-12-31T23:") || !isempty(meter) || continue
            fields = split(line, ',')
            @assert DateTime(chop(fields[1])) == first + Hour(length(meter))
            @assert !occursin(name, fields[flag])
            push!(meter, parse(Float64, fields[col]))
            length(meter) == 42 * 24 + 1 && break
        end
    end
    @assert length(meter) == 42 * 24 + 1
    @assert all(isfinite, meter) && issorted(meter)
    return 1000 .* diff(meter) # cumulative kWh to hourly Wh
end

function backtest(y)
    Random.seed!(42)
    n = 28 * 24
    μ, σ = mean(y[1:n]), std(y[1:n])
    z = Float32.((y .- μ) ./ σ)
    model = Chain(RNN(1 => 8), Dense(8 => 2))
    train_DeepAR(model, z[1:n], DeepARParams(epochs=200))
    rows = NamedTuple[]
    for t in n:8:(length(y)-8)
        context = z[t-47:t]
        paths = μ .+ σ .* forecast_paths(model, context, 48, 8;
                                         n_samples=512, rng=MersenneTwister(t))
        for h in 1:8
            draws = view(paths, h, :)
            lo, hi = quantile(draws, [0.05, 0.95])
            push!(rows, (; h, actual=y[t+h], prediction=mean(draws), lo, hi,
                          persistence=y[t], seasonal=y[t+h-24]))
        end
    end
    return rows
end

function report(rows)
    mae(key) = mean(abs(r.actual - getproperty(r, key)) for r in rows)
    hits = count(r -> r.lo <= r.actual <= r.hi, rows)
    width = mean(r.hi - r.lo for r in rows)
    println((; n=length(rows), model=mae(:prediction), last=mae(:persistence),
             daily=mae(:seasonal), hits, coverage=hits/length(rows), width))
end

results = backtest(hourly_usage())
@assert length(results) == 336
report(results)
for h in 1:8
    print("h = $h  ")
    report(filter(r -> r.h == h, results))
end
