import numpy as np
import pandas as pd
from arch import arch_model

from experiments.spy.evaluate_spy import PERIODS

close = pd.read_csv("data/spy_close.csv", index_col="Date", parse_dates=True)["SPY"]
r = 100 * np.log(close).diff().dropna()


def garch_forecasts(dist, start="2019-01-01", end=None, fit_end="2016-01-01", o=0, level=0.90):
    target = r.loc[start:end]
    origin = r.index[r.index.get_loc(target.index[0]) - 1]

    am = arch_model(r, mean="Constant", vol="GARCH", p=1, o=o, q=1, dist=dist)
    res = am.fit(last_obs=fit_end, disp="off")
    fc = res.forecast(horizon=1, start=origin, reindex=False)

    mu = fc.mean["h.1"].values[:len(target)]
    sigma = np.sqrt(fc.variance["h.1"].values[:len(target)])
    assert len(mu) == len(target)

    a = round((1 - level) / 2, 6)
    if dist == "normal":
        z = {0.90: 1.6449, 0.99: 2.5758}[level]
        q_lo, q_hi = -z, z
    else:
        q_lo, q_hi = am.distribution.ppf([a, 1 - a], [res.params["nu"]])

    print(f"GARCH-{dist} (o={o}) parameters:\n{res.params.round(4)}\n")
    y = target.values / 100
    lo = (mu + q_lo * sigma) / 100
    hi = (mu + q_hi * sigma) / 100
    return pd.DataFrame({"y": y, "mean": mu / 100, "lo": lo, "hi": hi,
                         "covered": (y >= lo) & (y <= hi), "width": hi - lo},
                        index=target.index)


if __name__ == "__main__":
    for name, o in [("garch", 0), ("gjr", 1)]:
        for dist in ["normal", "t"]:
            df = garch_forecasts(dist, o=o)
            df.to_csv(f"experiments/spy/forecasts_{name}_{dist}.csv")
            print(f"{name}-{dist}: overall 90% coverage {df['covered'].mean():.3f}")
            print("Period       | days | coverage | mean width")
            for period, (start, end) in PERIODS.items():
                p = df.loc[start:end]
                print(f"{period:12s} | {len(p):4d} | {p['covered'].mean():.3f}    | {p['width'].mean():.4f}")
            print()