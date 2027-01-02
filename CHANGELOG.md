# Changelog

## v2.0.0 (unreleased)

This version supersedes the historical GitHub release v1.0.0 (2024). The
modernized development branch previously declared 0.1.0; the package version
now advances to 2.0.0 to reflect incompatible behavioral and dependency changes.
The historical tag is unchanged.

### Changed

- Requires Julia 1.10 or later and Flux 0.16.
- Training minimizes the exact Gaussian negative log likelihood over aligned
  transitions. Loss values have different semantics from v1.0.0.
- Autoregressive forecasting simulates independent paths, supporting forecasts
  beyond the observed series. The legacy misspelled forecast function remains
  an alias; the legacy `n_mean` keyword is accepted but ignored.
- Includes reproducible synthetic and household electricity examples, uncertainty
  intervals, tests, and documentation.

### Limitations

This remains a univariate Gaussian CPU implementation inspired by DeepAR, not
the original multi-series pipeline. Predictive intervals require empirical
calibration; see the household backtest in the README.
