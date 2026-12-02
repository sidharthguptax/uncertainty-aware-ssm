import pandas as pd
from ds3m.evaluation import interval_score, diebold_mariano
from experiments.spy.evaluate_spy import PERIODS
from ds3m.conformal import recalibrate

SEEDS = [1, 2, 3, 4, 5]


def load(name):
    return pd.read_csv(f"experiments/spy/{name}.csv", index_col=0, parse_dates=True)


def coverage_table(prefix):
    rows = []
    for s in SEEDS:
        df = load(f"{prefix}{s}")
        row = {"overall": df["covered"].mean()}
        for name, (start, end) in PERIODS.items():
            row[name] = df.loc[start:end, "covered"].mean()
        rows.append(row)
    return pd.DataFrame(rows, index=SEEDS)


fixed = coverage_table("forecasts_wide_nokl_seed")
refit = coverage_table("forecasts_refit_wide_nokl_seed")

print("Period       | fixed (mean ± std) | refit (mean ± std) | refit higher in")
for col in fixed.columns:
    higher = int((refit[col] > fixed[col]).sum())
    print(f"{col:12s} | {fixed[col].mean():.3f} ± {fixed[col].std():.3f}      | "
          f"{refit[col].mean():.3f} ± {refit[col].std():.3f}      | {higher}/5 seeds")


def scores(name):
    df = load(name)
    return pd.Series(100 * interval_score(df), index=df.index), df["width"]


print("\nPeriod       | width fixed | width refit | IS fixed | IS refit | refit lower | sig. better / worse")
for period, (start, end) in [("overall", (None, None))] + list(PERIODS.items()):
    w_f, w_r, is_f, is_r = [], [], [], []
    lower = better = worse = 0
    for s in SEEDS:
        f_is, f_w = scores(f"forecasts_wide_nokl_seed{s}")
        r_is, r_w = scores(f"forecasts_refit_wide_nokl_seed{s}")
        f_is, r_is = f_is.loc[start:end], r_is.loc[start:end]
        w_f.append(f_w.loc[start:end].mean())
        w_r.append(r_w.loc[start:end].mean())
        is_f.append(f_is.mean())
        is_r.append(r_is.mean())
        diff, _, p = diebold_mariano(r_is.values, f_is.values)
        lower += diff < 0
        better += (diff < 0) and (p < 0.05)
        worse += (diff > 0) and (p < 0.05)
    print(f"{period:12s} | {sum(w_f)/5:.4f}      | {sum(w_r)/5:.4f}      | "
          f"{sum(is_f)/5:.3f}    | {sum(is_r)/5:.3f}    | {lower}/5         | {better} / {worse}")

print("\nPeriod       | fixed cov | fixed widened | refit cov | width ratio")
for period, (start, end) in [("overall", (None, None))] + list(PERIODS.items()):
    f_cov, w_cov, r_cov, ratios = [], [], [], []
    for s in SEEDS:
        f = load(f"forecasts_wide_nokl_seed{s}").loc[start:end]
        r = load(f"forecasts_refit_wide_nokl_seed{s}").loc[start:end]
        ratio = r["width"].mean() / f["width"].mean()
        f_cov.append(f["covered"].mean())
        w_cov.append(recalibrate(f, ratio)["covered"].mean())
        r_cov.append(r["covered"].mean())
        ratios.append(ratio)
    print(f"{period:12s} | {sum(f_cov)/5:.3f}     | {sum(w_cov)/5:.3f}         | "
          f"{sum(r_cov)/5:.3f}     | {sum(ratios)/5:.3f}")