import pandas as pd

from ds3m.evaluation import interval_score, diebold_mariano, kupiec
from experiments.spy.evaluate_spy import PERIODS

SEEDS = [1, 2, 3, 4, 5]
ALL = [("overall", (None, None))] + list(PERIODS.items())
BASELINES = [("GARCH-N", "garch_normal"), ("GARCH-t", "garch_t"),
             ("GJR-N", "gjr_normal"), ("GJR-t", "gjr_t")]
CRASH = ("2020-02-20", "2020-04-30")
Y2022 = ("2022-01-01", "2022-12-31")


def load(name):
    return pd.read_csv(f"experiments/spy/{name}.csv", index_col=0, parse_dates=True)


def is_series(df, alpha):
    return pd.Series(100 * interval_score(df, alpha=alpha), index=df.index)


def ds3m(version, level):
    return {s: load(f"final/{version}_ds3m_seed{s}_{level}") for s in SEEDS}


def baseline(version, file, level):
    if level == "99":
        return load(f"final/{version}_{file}_99")
    return load(f"forecasts_{file}" if version == "fixed" else f"forecasts_refit_{file}")


# Part 1: does going from 200 to 1,000 samples change DS3M's 90% results?
print("=== 90%: DS3M with 200 vs 1,000 samples (mean over seeds) ===")
print("Version | Period       | coverage 200 -> 1000 | IS 200 -> 1000")
old = {"fixed": "forecasts_wide_nokl_seed{}", "refit": "forecasts_refit_wide_nokl_seed{}"}
for version in ["fixed", "refit"]:
    new = ds3m(version, "90")
    prev = {s: load(old[version].format(s)) for s in SEEDS}
    for period, (start, end) in ALL:
        c0 = sum(prev[s].loc[start:end, "covered"].mean() for s in SEEDS) / 5
        c1 = sum(new[s].loc[start:end, "covered"].mean() for s in SEEDS) / 5
        i0 = sum(is_series(prev[s], 0.10).loc[start:end].mean() for s in SEEDS) / 5
        i1 = sum(is_series(new[s], 0.10).loc[start:end].mean() for s in SEEDS) / 5
        print(f"{version:7s} | {period:12s} | {c0:.3f} -> {c1:.3f}       | {i0:.3f} -> {i1:.3f}")
    print()


# Parts 2 and 3: DS3M (1,000 samples) vs baselines, at 90% and 99%
def compare(level, alpha):
    for version in ["fixed", "refit"]:
        d = ds3m(version, level)
        d_is = {s: is_series(d[s], alpha) for s in SEEDS}
        print(f"\n=== {level}%, {version}: DS3M (1,000 samples) vs baselines ===")
        print("Baseline | Period       | cov base | cov DS3M | IS base | IS DS3M | DS3M lower in | sig. better / worse")
        for model, file in BASELINES:
            b = baseline(version, file, level)
            b_is = is_series(b, alpha)
            for period, (start, end) in ALL:
                lower = better = worse = 0
                for s in SEEDS:
                    diff, _, p = diebold_mariano(d_is[s].loc[start:end].values,
                                                 b_is.loc[start:end].values)
                    lower += diff < 0
                    better += (diff < 0) and (p < 0.05)
                    worse += (diff > 0) and (p < 0.05)
                d_cov = sum(d[s].loc[start:end, "covered"].mean() for s in SEEDS) / 5
                d_mean = sum(d_is[s].loc[start:end].mean() for s in SEEDS) / 5
                print(f"{model:8s} | {period:12s} | {b.loc[start:end, 'covered'].mean():.3f}    | "
                      f"{d_cov:.3f}    | {b_is.loc[start:end].mean():.3f}  | {d_mean:.3f}  | "
                      f"{lower}/5           | {better} / {worse}")
            print()


compare("90", 0.10)
compare("99", 0.01)


# Part 4: formal coverage tests at 99%
print("\n=== 99% coverage tests (Kupiec, expected miss rate 0.01) ===")
print("Version | Model    | miss rate | Kupiec p | crash misses / p | 2022 misses / p")
for version in ["fixed", "refit"]:
    models = [(f"DS3M s{s}", df) for s, df in ds3m(version, "99").items()]
    models += [(m, baseline(version, f, "99")) for m, f in BASELINES]
    for model, df in models:
        miss = ~df["covered"]
        cr, y22 = miss.loc[CRASH[0]:CRASH[1]], miss.loc[Y2022[0]:Y2022[1]]
        print(f"{version:7s} | {model:8s} | {miss.mean():.4f}    | {kupiec(miss, p=0.01)[1]:.3f}    | "
              f"{int(cr.sum()):2d} / {kupiec(cr, p=0.01)[1]:.3f}        | "
              f"{int(y22.sum()):2d} / {kupiec(y22, p=0.01)[1]:.3f}")
    print()