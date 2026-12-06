# Uncertainty-Aware State Space Models for Non-Stationary Financial Time Series

Code and results for the master's thesis of Sidharth Gupta (Master's Degree in Machine Learning and Cybersecurity for Internet-Connected Systems, EPSEM, Universitat Politècnica de Catalunya, 2026; supervisor: Linus Manubens Gil).

The thesis re-implements the Deep Switching State Space Model (DS³M) of Xu, Peng and Chen ([arXiv:2106.02329](https://arxiv.org/abs/2106.02329); official code: [Sherry-Xu/Deep-Switching-State-Space-Model](https://github.com/Sherry-Xu/Deep-Switching-State-Space-Model)) in PyTorch, validates it on the authors' simulated data, and evaluates its predictive intervals on daily S&P 500 (SPY) returns from 2019 to 2024 against GARCH(1,1) and GJR-GARCH, with conformal recalibration (split conformal, adaptive conformal inference) and yearly walk-forward refits.

## Main findings

- **90% intervals:** DS³M beats symmetric GARCH(1,1) but only matches GJR-GARCH. It is sharper in calm years and worse in the persistent 2022 regime; in the COVID crash the two tie.
- **DS³M learns the leverage effect from data:** its intervals widen after falls and narrow after rises, more asymmetrically than GJR-GARCH.
- **Its regime layer is not used on SPY:** the posterior regime probability equals the stationary probability implied by the learned transition matrix in all five seeds. All useful behaviour comes from the continuous latent dynamics.
- **99% intervals:** DS³M's tails are too thin (miss rate about 2.6% instead of 1%); only the Student-t classical models are calibrated.
- **Conformal recalibration:** split conformal worsens coverage on this non-exchangeable data; ACI restores nominal coverage over 2019–2024.

All results, design decisions (several recorded before the experiment was run) and deviations from the paper are documented in [`notes/results_log.md`](notes/results_log.md).

## Repository layout

```
ds3m/                 DS³M implementation and evaluation tools
  generative.py       encoder, regime transition, transition and emission networks
  inference.py        backward RNN and posterior networks
  model.py            ELBO and Monte Carlo forecasting
  train.py            training loop (KL schedule, shuffling, gradient clipping)
  data.py             windowing and train/validation/test splits (toy and SPY)
  evaluation.py       Kupiec, Christoffersen, interval score, Diebold-Mariano (HLN)
  conformal.py        split conformal and adaptive conformal inference (ACI)
experiments/toy/      replication on the official simulated data
experiments/spy/      all SPY experiments, forecasts (CSV) and analysis scripts
  final/              1,000-sample robustness run (90% and 99% intervals)
notes/results_log.md  complete record of results and decisions
thesis_tex/           thesis source (UPC tfgitic class) and figures
```

## Setup

1. Create the Python environment (Python 3.11, PyTorch 2.2.2, NumPy 1.26, pandas, SciPy, statsmodels, arch, yfinance, matplotlib). A pinned environment file is provided as `environment.yml`.
2. For the toy replication, clone the official repository next to this one, so that `../Deep-Switching-State-Space-Model/data/Toy/` exists.
3. Download the SPY data (adjusted close, 2000–2024):
   ```bash
   python -m experiments.spy.download_spy
   ```
4. Figures are typeset with LaTeX (`text.usetex`), which needs a TeX distribution with `lmodern` and `cm-super` (e.g. MacTeX or TeX Live).

All commands are run from the repository root.

## Reproducing the results

Model weights (`*.pt`) and the data folder are not tracked, so the models must be retrained. Training is seeded (seeds 1–5). Times are for a MacBook Pro CPU.

| Step | Command | Time | Log section |
|---|---|---|---|
| Toy replication, 5 seeds | `python -m experiments.toy.run_seeds` | — | 3 |
| DS³M on SPY, one configuration, 5 seeds | set `VARIANT` in `experiments/spy/run_seeds_spy.py` (selected configuration: `"wide_nokl"`), then `python -m experiments.spy.run_seeds_spy` | ≈ 7 min per seed | 8–12 |
| GARCH and GJR-GARCH baselines | `python -m experiments.spy.garch_spy` | < 1 min | 6, 17 |
| Calibration-period forecasts (2016–2018) | `python -m experiments.spy.calib_forecasts` | a few minutes | 11 |
| Conformal recalibration | `python -m experiments.spy.conformal_spy` | < 1 min | 13, 17 |
| Interval scores and Diebold-Mariano tests | `python -m experiments.spy.interval_score_spy` | < 1 min | 14, 17 |
| Yearly walk-forward refits of DS³M | `python -m experiments.spy.run_refits_spy` | ≈ 4 h (30 models) | 15–16 |
| Yearly refits of the baselines | `python -m experiments.spy.garch_refit_spy` | < 1 min | 18 |
| Refit comparisons and coverage tests | `python -m experiments.spy.refit_analysis` | < 1 min | 16, 18 |
| Interval-score decomposition | `python -m experiments.spy.decompose_is` | < 1 min | 19 |
| News-impact regression | `python -m experiments.spy.news_impact` | < 1 min | 20 |
| Regime usage | `python -m experiments.spy.regime_usage` | ≈ 2 min | 21 |
| 1,000-sample forecasts, 90% and 99% | `python -m experiments.spy.final_forecasts` | ≈ 20 min | 22 |
| Robustness analysis | `python -m experiments.spy.final_analysis` | < 1 min | 22 |
| Thesis figures | `python -m experiments.spy.make_figures` | < 1 min | — |

Each step uses the outputs of the steps above it. The forecast CSV files produced by every step are tracked in `experiments/spy/`, so the analysis steps can be rerun without retraining.

**Note on the data.** `yfinance` returns dividend-adjusted prices, which can be revised over time; a fresh download may differ slightly from the data used here. The forecasts in the repository are the ones the reported results are based on.

## Reference

Xu, X., Peng, H. and Chen, Y. *Deep Switching State Space Model (DS³M) for Nonlinear Time Series Forecasting with Regime Switching.* arXiv:2106.02329.
