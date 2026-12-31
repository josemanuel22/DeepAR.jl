"""Regenerate the README figure with Julia on PATH and Python with matplotlib."""
from pathlib import Path
import subprocess
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

root = Path(__file__).resolve().parents[1]
script = """
using Statistics
include("src/example.jl")
paths = forecast_paths(model, history, 100, 8; n_samples=64, rng=MersenneTwister(7))
@assert prediction ≈ vec(mean(paths; dims=2))
println(join(series[85:108], ","))
println(join(prediction, ","))
for p in (0.05, 0.95)
    println(join([quantile(row, p) for row in eachrow(paths)], ","))
end
"""
out = subprocess.check_output(["julia", "--project=.", "-e", script], cwd=root, text=True)
actual, pred, low, high = [list(map(float, s.split(","))) for s in out.splitlines()[-4:]]

plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "DeepAR", "font.size": 11})
fig, ax = plt.subplots(figsize=(10, 4.7))
fig.subplots_adjust(left=.085, right=.965, top=.74, bottom=.16)
ink, teal = "#182f46", "#007969"
fig.text(.085, .91, "Eight steps beyond the observed series", color=ink,
         fontsize=18, weight="bold")
fig.text(.085, .846, "Synthetic series   /   100 training points   /   200 epochs   /   64 simulated paths",
         color="#475d70")
ax.axvline(100.5, color="#8c9cab", ls=":", lw=1.5)
ax.fill_between(range(101,109), low, high, color="#b4e8dd", label="90% predictive interval")
ax.plot(range(85,109), actual, "o-", color=ink, markersize=4, lw=2, label="Observed")
ax.plot(range(101,109), pred, "s--", color=teal, markersize=5, lw=2, label="Forecast mean")
ax.set(xlim=(84.6,108.5), ylim=(-1.2,1.15), xlabel="Time step", ylabel="Value")
ax.set_xticks([85,90,95,100,102,104,106,108])
ax.yaxis.set_major_locator(MultipleLocator(.5))
ax.tick_params(length=0, colors=ink, pad=6)
ax.spines[:].set_visible(False)
ax.grid(axis="y", color="#e1e8ec")
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", labelcolor=ink)
fig.savefig(root / "docs" / "forecast.svg", metadata={"Date": None})
