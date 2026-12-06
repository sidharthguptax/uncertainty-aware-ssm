import json
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


from ds3m.evaluation import kupiec
from experiments.spy.evaluate_spy import PERIODS

OUT = "thesis_tex/figures"
WIDTH = 6.0
DS3M, GJR, GARCH = "#257de0", "#f47230", "#00b894"
RET, INK, INK2 = "#9c9c9c", "#191919", "#666666"

plt.rcParams.update({
    "font.family": "serif",
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}",
    "font.size": 9,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "savefig.bbox": "tight",
})


def load(name):
    return pd.read_csv(f"experiments/spy/{name}.csv", index_col=0, parse_dates=True)


def fig_data():
    close = pd.read_csv("data/spy_close.csv", index_col="Date", parse_dates=True)["SPY"]
    r = 100 * np.log(close).diff().dropna()

    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    spans = [("2000-01-01", "2015-12-31", "training", "#ffffff"),
             ("2016-01-01", "2018-12-31", "validation /\ncalibration", "#f0f0f0"),
             ("2019-01-01", "2024-12-31", "test", "#e6f0fb")]
    for start, end, label, color in spans:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=color, lw=0, zorder=0)
        mid = pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2
        ax.text(mid, 1.02, label, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", color=INK2, fontsize=8)
    for boundary in ["2016-01-01", "2019-01-01"]:
        ax.axvline(pd.Timestamp(boundary), color=INK2, lw=0.5, ls="--", zorder=1)

    ax.plot(r.index, r.values, color=RET, lw=0.4, zorder=2)

    bottom = r.min() - 4.5
    for date, label in [("2020-03-20", "COVID\ncrash"), ("2022-07-01", "2022")]:
        ax.text(pd.Timestamp(date), r.min() - 1.2, label, ha="center", va="top",
                fontsize=7.5, color=INK)
    ax.set_ylim(bottom, r.max() + 1)
    ax.set_yticks([-10, -5, 0, 5, 10])

    ax.set_ylabel(r"daily log return (\%)")
    ax.set_xlim(r.index[0], r.index[-1])
    fig.savefig(f"{OUT}/fig_data.pdf")
    plt.close(fig)

def fig_episodes(seed=3):
    d = load(f"final/fixed_ds3m_seed{seed}_90")
    g = load("forecasts_gjr_normal")
    windows = [("2020-02-01", "2020-05-29", "COVID crash, February--May 2020"),
               ("2022-01-01", "2022-12-30", "2022")]

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.6))
    for ax, (start, end, title) in zip(axes, windows):
        dd, gg = d.loc[start:end], g.loc[start:end]
        ax.fill_between(dd.index, 100 * dd["lo"], 100 * dd["hi"], step="mid",
                        color=DS3M, alpha=0.3, lw=0, label=r"DS$^3$M 90\% interval")
        for col in ["lo", "hi"]:
            ax.step(gg.index, 100 * gg[col], where="mid", color=GJR, lw=0.9, ls="--",
                    label=r"GJR-N 90\% interval" if col == "lo" else None)
        ax.plot(dd.index, 100 * dd["y"], "o", ms=2.2, color=INK, label="daily return")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.set_ylabel(r"return (\%)")
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_xlim(dd.index[0], dd.index[-1])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_episodes.pdf")
    plt.close(fig)

def fig_decomposition():
    def parts(names, start, end):
        out = []
        for name in names:
            df = load(name).loc[start:end]
            y, lo, hi = df["y"], df["lo"], df["hi"]
            out.append([(100 * (hi - lo)).mean(),
                        (100 * 20 * (lo - y) * (y < lo)).mean(),
                        (100 * 20 * (y - hi) * (y > hi)).mean()])
        return np.mean(out, axis=0)

    models = [(r"DS$^3$M", [f"forecasts_wide_nokl_seed{s}" for s in [1, 2, 3, 4, 5]]),
              ("GJR", ["forecasts_gjr_normal"])]
    periods = [("2019", "2019"), ("2020", "2020"), ("2021", "2021"), ("2022", "2022"),
               ("2023--24", "2023-2024"), ("COVID crash", "COVID crash")]
    components = [("width", "#c8c8c8", None),
                  ("penalty below", "#6a4ce2", None),
                  ("penalty above", "#f2a600", "////")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.8),
                                   gridspec_kw={"width_ratios": [5, 1.3]})
    for ax, group in [(ax1, periods[:5]), (ax2, periods[5:])]:
        ticks, ticklabels = [], []
        for i, (label, key) in enumerate(group):
            start, end = PERIODS[key]
            for j, (model, names) in enumerate(models):
                x = 2.6 * i + j
                bottom = 0
                for value, (comp, color, hatch) in zip(parts(names, start, end), components):
                    ax.bar(x, value, bottom=bottom, width=0.85, color=color, hatch=hatch,
                           edgecolor="white", lw=0.5, label=comp if (i, j) == (0, 0) else None)
                    bottom += value
                ticks.append(x)
                ticklabels.append(model)
            ax.text(2.6 * i + 0.5, -0.10, label, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8.5, color=INK)
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticklabels, fontsize=7)
        ax.tick_params(axis="x", length=0)
    ax2.set_yticks([0, 5, 10, 15])
    ax1.set_ylabel(r"interval score ($\times 100$)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_decomposition.pdf")
    plt.close(fig)

def fig_news_impact():
    def coefs(df):
        r_prev = 100 * df["y"].shift(1)
        data = pd.DataFrame({"dlogw": np.log(df["width"]).diff(),
                             "down": r_prev.clip(upper=0).abs(),
                             "up": r_prev.clip(lower=0)}).dropna()
        X = np.column_stack([np.ones(len(data)), data["down"], data["up"]])
        c = np.linalg.lstsq(X, data["dlogw"].values, rcond=None)[0]
        return c[1], c[2]

    r = np.linspace(-4, 4, 201)

    def curve(down, up):
        return 100 * (np.exp(down * np.clip(-r, 0, None) + up * np.clip(r, 0, None)) - 1)

    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    ax.axhline(0, color="#c8c8c8", lw=0.6, zorder=0)
    ax.axvline(0, color="#c8c8c8", lw=0.6, zorder=0)
    for s in [1, 2, 3, 4, 5]:
        down, up = coefs(load(f"forecasts_wide_nokl_seed{s}"))
        ax.plot(r, curve(down, up), color=DS3M, lw=1.0,
                label=r"DS$^3$M (5 seeds)" if s == 1 else None)
    for name, file, color, ls in [("GARCH-N", "forecasts_garch_normal", GARCH, ":"),
                                  ("GJR-N", "forecasts_gjr_normal", GJR, "--")]:
        down, up = coefs(load(file))
        ax.plot(r, curve(down, up), color=color, ls=ls, lw=1.4, label=name)

    ax.set_xlabel(r"previous day's return (\%)")
    ax.set_ylabel(r"change in interval width (\%)")
    ax.set_xlim(-4, 4)
    ax.legend(loc="upper center", ncol=3)
    fig.savefig(f"{OUT}/fig_news_impact.pdf")
    plt.close(fig)

def fig_regimes():
    fig, axes = plt.subplots(5, 1, figsize=(WIDTH, 3.6), sharex=True)
    for ax, s in zip(axes, [1, 2, 3, 4, 5]):
        df = load(f"regimes_wide_nokl_seed{s}")
        with open(f"experiments/spy/ds3m_spy_wide_nokl_seed{s}_gamma.json") as f:
            G = json.load(f)
        pi1 = G[0][1] / (G[0][1] + G[1][0])

        ax.axvspan(pd.Timestamp("2020-02-20"), pd.Timestamp("2020-04-30"),
                   color="#f0f0f0", lw=0, zorder=0)
        ax.plot(df.index, df["p_post"], color=DS3M, lw=0.5, zorder=2,
                label=r"posterior $P(d_t = 1)$" if s == 1 else None)
        ax.axhline(pi1, color=INK, lw=0.9, ls="--", zorder=3,
                   label=r"stationary $\pi_1$ implied by $\Gamma$" if s == 1 else None)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"], fontsize=7)
        ax.text(1.01, 0.5, f"seed {s}", transform=ax.transAxes, va="center", fontsize=8)
    axes[2].set_ylabel("probability of regime 1")
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(df.index[0], df.index[-1])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(h_pad=0.4)
    fig.savefig(f"{OUT}/fig_regimes.pdf")
    plt.close(fig)

def fig_tails():
    n = 1510
    rows = [(r"DS$^3$M", DS3M, "ds3m"), ("GARCH-N", GARCH, "garch_normal"),
            ("GARCH-t", GARCH, "garch_t"), ("GJR-N", GJR, "gjr_normal"), ("GJR-t", GJR, "gjr_t")]

    def files(version, file, level):
        if file == "ds3m":
            return [f"final/{version}_ds3m_seed{s}_{level}" for s in [1, 2, 3, 4, 5]]
        if level == "99":
            return [f"final/{version}_{file}_99"]
        return [f"forecasts_{file}" if version == "fixed" else f"forecasts_refit_{file}"]

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharey=True)
    for ax, level, p in [(axes[0], "90", 0.10), (axes[1], "99", 0.01)]:
        accept = [x for x in range(n + 1) if kupiec(np.r_[np.ones(x), np.zeros(n - x)], p=p)[0] < 3.841]
        ax.axvspan(100 * min(accept) / n, 100 * max(accept) / n, color="#ececec", lw=0, zorder=0)
        ax.axvline(100 * p, color=INK2, lw=0.8, zorder=1)
        for i, (label, color, file) in enumerate(rows):
            for version, dy, face in [("fixed", 0.13, color), ("refit", -0.13, "white")]:
                rates = [100 * (~load(f)["covered"]).mean() for f in files(version, file, level)]
                ax.plot(rates, [i + dy] * len(rates), "o", ms=4.5, mfc=face, mec=color, mew=1.0,
                        zorder=3, ls="none")
        ax.set_title(f"{level}\\% intervals (nominal miss rate {100 * p:g}\\%)", loc="left",
                     fontsize=8.5, color=INK)
        ax.set_xlabel(r"miss rate (\%)")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows])
    axes[0].invert_yaxis()
    markers = [plt.Line2D([], [], marker="o", ls="none", ms=4.5, mfc=face, mec=INK2, mew=1.0)
               for face in [INK2, "white"]]
    fig.legend(markers, ["fixed model", "yearly refits"], loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_tails.pdf")
    plt.close(fig)

if __name__ == "__main__":
    fig_data()
    fig_episodes()
    fig_decomposition()
    fig_news_impact()
    fig_regimes()
    fig_tails()