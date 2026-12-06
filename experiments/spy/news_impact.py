import numpy as np
import pandas as pd
import statsmodels.api as sm

SEEDS = [1, 2, 3, 4, 5]


def load(name):
    return pd.read_csv(f"experiments/spy/{name}.csv", index_col=0, parse_dates=True)


def news_impact(df):
    r_prev = 100 * df["y"].shift(1)
    data = pd.DataFrame({
        "dlogw": np.log(df["width"]).diff(),
        "down": r_prev.clip(upper=0).abs(),
        "up": r_prev.clip(lower=0),
    }).dropna()
    res = sm.OLS(data["dlogw"], sm.add_constant(data[["down", "up"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 5})
    p_equal = float(res.t_test("down - up = 0").pvalue)
    return res.params["down"], res.params["up"], p_equal


MODELS = {f"DS3M s{s}": f"forecasts_wide_nokl_seed{s}" for s in SEEDS}
MODELS.update({"GARCH-N": "forecasts_garch_normal", "GJR-N": "forecasts_gjr_normal"})

print("Model    | response to fall | response to rise | p (equal)")
for model, file in MODELS.items():
    down, up, p = news_impact(load(file))
    print(f"{model:8s} | {down:+.4f}          | {up:+.4f}          | {p:.3f}")