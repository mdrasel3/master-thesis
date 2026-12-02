import numpy as np


# pred, true: (n_runs, 101, 28, 70) in kW/m3
def rel_l2(pred, true):
    num = np.sqrt(((pred - true) ** 2).sum(axis=(1, 2, 3)))
    den = np.sqrt((true ** 2).sum(axis=(1, 2, 3)))
    return num / den


def rmse(pred, true):
    return float(np.sqrt(((pred - true) ** 2).mean()))


def mae(pred, true):
    return float(np.abs(pred - true).mean())


def r2(pred, true):
    return float(1 - ((pred - true) ** 2).sum() / ((true - true.mean()) ** 2).sum())


def rmse_vs_time(pred, true):
    return np.sqrt(((pred - true) ** 2).mean(axis=(0, 2, 3)))


def total_vs_time(field):
    return field.sum(axis=(2, 3))


def report(name, pred, true):
    r = rel_l2(pred, true)
    out = {"rel_l2_mean": float(r.mean()), "rel_l2_max": float(r.max()),
           "rmse": rmse(pred, true), "mae": mae(pred, true), "r2": r2(pred, true)}
    print(name, " ".join(f"{k}={v:.4g}" for k, v in out.items()))
    return out


# Spread ratio: does the net reproduce how much the field varies with the parameters?
# Per timestep: std across runs at each cell, averaged over the 28x70 cells, for net and FDS;
# ratio = mean(std_pred) / mean(std_true). Ratio of means, not mean of per-cell ratios:
# most cells never burn, so their std_true is 0 and per-cell ratios would blow up.
# ddof cancels because pred and true have the same number of runs.
#   ~1  net varies with the parameters as much as FDS does
#   <<1 collapse towards one field for every run (RMSE can still look fine)
#   >1  over-dispersed / noisy output
# ~1 is necessary, not sufficient (noise of the right size also scores 1): read with RMSE vs time.
# FDS run-to-run turbulence is not explained by the 5 parameters, so even a perfect
# conditional-mean predictor sits below 1 at late, turbulent times.
def spread_vs_time(field):
    return field.std(axis=0).mean(axis=(1, 2))


def spread_ratio_vs_time(pred, true, rel_eps=1e-6):
    sp, st = spread_vs_time(pred), spread_vs_time(true)
    # NaN where FDS has (almost) no spread, e.g. t=0 when all runs are identical
    ok = st > rel_eps * st.max()
    return np.where(ok, sp / np.where(ok, st, 1.0), np.nan)
