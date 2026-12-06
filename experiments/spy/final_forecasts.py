import numpy as np
import pandas as pd
import torch

from ds3m.data import load_spy
from ds3m.model import DS3M
from experiments.spy.garch_spy import garch_forecasts

SEEDS = [1, 2, 3, 4, 5]
YEARS = range(2019, 2025)
S = 1000
LEVELS = {"90": 0.90, "99": 0.99}
OUT = "experiments/spy/final"


def ds3m_samples(path, seed, **data_kwargs):
    torch.manual_seed(seed)
    splits, (mean, std), y_test, dates = load_spy(**data_kwargs)
    X, Y = splits["test"]
    model = DS3M(x_dim=1, y_dim=1, h_dim=10, z_dim=2, K=2, hidden_dim=16)
    model.load_state_dict(torch.load(path))
    model.eval()
    y_samples, _ = model.forecast(X, Y, S=S)
    return y_samples[..., 0].numpy() * std + mean, y_test[:, 0], dates


def table(samples, y, dates, level):
    a = (1 - level) / 2
    lo, hi = np.quantile(samples, [a, 1 - a], axis=1)
    return pd.DataFrame({"y": y, "mean": samples.mean(axis=1), "lo": lo, "hi": hi,
                         "covered": (y >= lo) & (y <= hi), "width": hi - lo}, index=dates)


def save(samples, y, dates, name):
    for tag, level in LEVELS.items():
        table(samples, y, dates, level).to_csv(f"{OUT}/{name}_{tag}.csv")


for seed in SEEDS:
    save(*ds3m_samples(f"experiments/spy/ds3m_spy_wide_nokl_seed{seed}.pt", seed),
         f"fixed_ds3m_seed{seed}")

    parts = [ds3m_samples(f"experiments/spy/ds3m_spy_refit{Y}_seed{seed}.pt", seed,
                          train_end=f"{Y - 4}-12-31", valid_end=f"{Y - 1}-12-31",
                          test_end=f"{Y}-12-31")
             for Y in YEARS]
    samples = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    dates = parts[0][2].append([p[2] for p in parts[1:]])
    save(samples, y, dates, f"refit_ds3m_seed{seed}")
    print(f"seed {seed} done")

for name, o in [("garch", 0), ("gjr", 1)]:
    for dist in ["normal", "t"]:
        garch_forecasts(dist, o=o, level=0.99).to_csv(f"{OUT}/fixed_{name}_{dist}_99.csv")
        refit = pd.concat([garch_forecasts(dist, start=f"{Y}-01-01", end=f"{Y}-12-31",
                                           fit_end=f"{Y}-01-01", o=o, level=0.99)
                           for Y in YEARS])
        refit.to_csv(f"{OUT}/refit_{name}_{dist}_99.csv")