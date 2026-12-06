import pandas as pd
from ds3m.evaluation import interval_score, diebold_mariano, kupiec, christoffersen
from experiments.spy.evaluate_spy import PERIODS
from ds3m.conformal import recalibrate, aci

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

BASELINES = [("GARCH-N", "garch_normal"), ("GARCH-t", "garch_t"),
             ("GJR-N", "gjr_normal"), ("GJR-t", "gjr_t")]

print("\nBaselines, fixed -> refit")
print("Model    | Period       | coverage fixed -> refit | IS fixed -> refit | DM p")
for model, file in BASELINES:
    f_is, _ = scores(f"forecasts_{file}")
    r_is, _ = scores(f"forecasts_refit_{file}")
    f_cov = load(f"forecasts_{file}")["covered"]
    r_cov = load(f"forecasts_refit_{file}")["covered"]
    for period, (start, end) in [("overall", (None, None))] + list(PERIODS.items()):
        _, _, p = diebold_mariano(r_is.loc[start:end].values, f_is.loc[start:end].values)
        print(f"{model:8s} | {period:12s} | {f_cov.loc[start:end].mean():.3f} -> {r_cov.loc[start:end].mean():.3f}"
              f"          | {f_is.loc[start:end].mean():.3f} -> {r_is.loc[start:end].mean():.3f}  | {p:.3f}")
    print()

for s in SEEDS:
    df, _ = aci(load(f"calib_wide_nokl_seed{s}"), load(f"forecasts_refit_wide_nokl_seed{s}"))
    df.to_csv(f"experiments/spy/conformal_aci_forecasts_refit_wide_nokl_seed{s}.csv")
for model, file in BASELINES:
    df, _ = aci(load(f"calib_{file}"), load(f"forecasts_refit_{file}"))
    df.to_csv(f"experiments/spy/conformal_aci_forecasts_refit_{file}.csv")


def compare(prefix, label):
    print(f"\nRefit DS3M vs refit baselines ({label})")
    print("Baseline | Period       | cov base | cov DS3M | IS base | IS DS3M | DS3M lower in | sig. better / worse")
    d = {s: load(f"{prefix}forecasts_refit_wide_nokl_seed{s}") for s in SEEDS}
    d_is = {s: scores(f"{prefix}forecasts_refit_wide_nokl_seed{s}")[0] for s in SEEDS}
    for model, file in BASELINES:
        b = load(f"{prefix}forecasts_refit_{file}")
        b_is, _ = scores(f"{prefix}forecasts_refit_{file}")
        for period, (start, end) in [("overall", (None, None))] + list(PERIODS.items()):
            b_p = b_is.loc[start:end]
            lower = better = worse = 0
            for s in SEEDS:
                diff, _, p = diebold_mariano(d_is[s].loc[start:end].values, b_p.values)
                lower += diff < 0
                better += (diff < 0) and (p < 0.05)
                worse += (diff > 0) and (p < 0.05)
            d_mean = sum(d_is[s].loc[start:end].mean() for s in SEEDS) / 5
            d_cov = sum(d[s].loc[start:end, "covered"].mean() for s in SEEDS) / 5
            print(f"{model:8s} | {period:12s} | {b.loc[start:end, 'covered'].mean():.3f}    | {d_cov:.3f}    | "
                  f"{b_p.mean():.3f}  | {d_mean:.3f}  | {lower}/5           | {better} / {worse}")
        print()


compare("", "raw")
compare("conformal_aci_", "ACI")

print("\nCoverage tests on refit forecasts")
print("Model    | method | miss rate | Kupiec p | Christoffersen p | crash Kupiec p | 2022 Kupiec p")
models = ([(f"DS3M s{s}", f"forecasts_refit_wide_nokl_seed{s}") for s in SEEDS]
          + [(m, f"forecasts_refit_{f}") for m, f in BASELINES])
for prefix, method in [("", "raw"), ("conformal_aci_", "ACI")]:
    for model, file in models:
        miss = ~load(prefix + file)["covered"]
        p_uc = kupiec(miss)[1]
        p_ind = christoffersen(miss)[1]
        p_crash = kupiec(miss.loc["2020-02-20":"2020-04-30"])[1]
        p_2022 = kupiec(miss.loc["2022-01-01":"2022-12-31"])[1]
        print(f"{model:8s} | {method:6s} | {miss.mean():.3f}     | {p_uc:.3f}    | "
              f"{p_ind:.3f}            | {p_crash:.3f}          | {p_2022:.3f}")
    print()