import pandas as pd

from experiments.spy.evaluate_spy import PERIODS

SEEDS = [1, 2, 3, 4, 5]
ALPHA = 0.10


def load(name):
    return pd.read_csv(f"experiments/spy/{name}.csv", index_col=0, parse_dates=True)


def parts(df):
    y, lo, hi = df["y"], df["lo"], df["hi"]
    return pd.DataFrame({
        "width": 100 * (hi - lo),
        "pen_low": 100 * (2 / ALPHA) * (lo - y) * (y < lo),
        "pen_high": 100 * (2 / ALPHA) * (y - hi) * (y > hi),
    })


MODELS = {
    "DS3M fixed": [f"forecasts_wide_nokl_seed{s}" for s in SEEDS],
    "DS3M refit": [f"forecasts_refit_wide_nokl_seed{s}" for s in SEEDS],
    "GARCH-N": ["forecasts_garch_normal"],
    "GJR-N": ["forecasts_gjr_normal"],
    "GJR-N refit": ["forecasts_refit_gjr_normal"],
}

for period, (start, end) in [("overall", (None, None))] + list(PERIODS.items()):
    print(f"\n{period}")
    print("Model        | width  | penalty low | penalty high | total IS | misses low / high")
    for model, files in MODELS.items():
        dfs = [load(f).loc[start:end] for f in files]
        p = sum(parts(df).mean() for df in dfs) / len(dfs)
        n_low = sum((df["y"] < df["lo"]).sum() for df in dfs) / len(dfs)
        n_high = sum((df["y"] > df["hi"]).sum() for df in dfs) / len(dfs)
        print(f"{model:12s} | {p['width']:.3f}  | {p['pen_low']:.3f}       | {p['pen_high']:.3f}        | "
              f"{p.sum():.3f}    | {n_low:.1f} / {n_high:.1f}")