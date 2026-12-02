import pandas as pd

from experiments.spy.garch_spy import garch_forecasts

YEARS = range(2019, 2025)

for name, o in [("garch", 0), ("gjr", 1)]:
    for dist in ["normal", "t"]:
        parts = []
        for Y in YEARS:
            df = garch_forecasts(dist, start=f"{Y}-01-01", end=f"{Y}-12-31",
                                 fit_end=f"{Y}-01-01", o=o)
            parts.append(df)
        out = pd.concat(parts)

        fixed = pd.read_csv(f"experiments/spy/forecasts_{name}_{dist}.csv",
                            index_col=0, parse_dates=True)
        assert out.index.equals(fixed.index)

        out.to_csv(f"experiments/spy/forecasts_refit_{name}_{dist}.csv")
        print(f"refit {name}-{dist}: {len(out)} days | coverage fixed "
              f"{fixed['covered'].mean():.3f} -> refit {out['covered'].mean():.3f}\n")