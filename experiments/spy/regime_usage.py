import numpy as np
import pandas as pd
import torch

from ds3m.data import load_spy
from ds3m.model import DS3M
from experiments.spy.evaluate_spy import PERIODS

SEEDS = [1, 2, 3, 4, 5]
S = 200


def regime_probs(seed):
    torch.manual_seed(seed)
    splits, _, y_test, dates = load_spy()
    X, Y = splits["test"]
    model = DS3M(x_dim=1, y_dim=1, h_dim=10, z_dim=2, K=2, hidden_dim=16)
    model.load_state_dict(torch.load(f"experiments/spy/ds3m_spy_wide_nokl_seed{seed}.pt"))
    model.eval()

    draws = []
    with torch.no_grad():
        for _ in range(S):
            model(X, Y)
            draws.append(model.d_last)
        Gamma = model.transition().numpy()

    p_post = torch.stack(draws, dim=1).float().mean(dim=1).numpy()
    p_pred = (1 - p_post) * Gamma[0, 1] + p_post * Gamma[1, 1]
    df = pd.DataFrame({"y": y_test[:, 0], "p_post": p_post, "p_pred": p_pred}, index=dates)
    return df, Gamma


for s in SEEDS:
    df, Gamma = regime_probs(s)
    df.to_csv(f"experiments/spy/regimes_wide_nokl_seed{s}.csv")
    width = pd.read_csv(f"experiments/spy/forecasts_wide_nokl_seed{s}.csv",
                        index_col=0, parse_dates=True)["width"]
    corr_y = np.corrcoef(df["p_post"], df["y"].abs())[0, 1]
    corr_w = np.corrcoef(df["p_post"], width)[0, 1]
    print(f"\nSeed {s} | Gamma diag ({Gamma[0, 0]:.3f}, {Gamma[1, 1]:.3f}) | "
          f"corr(p_post, |y|) {corr_y:+.2f} | corr(p_post, width) {corr_w:+.2f}")
    print("Period       | mean p_post | days p_post > 0.5 | mean p_pred | min / max p_pred")
    for period, (start, end) in [("overall", (None, None))] + list(PERIODS.items()):
        p = df.loc[start:end]
        print(f"{period:12s} | {p['p_post'].mean():.3f}       | {(p['p_post'] > 0.5).sum():4d} / {len(p):4d}       | "
              f"{p['p_pred'].mean():.3f}       | {p['p_pred'].min():.3f} / {p['p_pred'].max():.3f}")