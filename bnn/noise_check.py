import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import *
from metrics import *

# settings
windows = [3, 5, 9]        # snapshots in the moving average (3 = 6 s, 5 = 10 s, 9 = 18 s)
check_net = True           # also compare the trained network with the smoothed FDS
run = "latest"             # run folder in results/runs/ whose network is checked (if check_net)

if check_net:
    # use the runs the network was evaluated on, so floor and net are compared on the same data;
    # outputs go into that run's eval/ folder
    from model import predict_runs
    from runs import resolve_run, load_run, check_split, split_arrays, eval_dir
    run_dir = resolve_run(run)
    model, meta = load_run(run_dir, "cpu")
    check_split(meta)
    train, validation, test = split_arrays(meta)
    out_dir = eval_dir(run_dir)
    print("network of run", os.path.basename(run_dir))
else:
    # data-only noise floor: does not belong to any run
    train, validation, test = split_runs()
    out_dir = os.path.join(results_dir, "noise_floor")
    os.makedirs(out_dir, exist_ok=True)
P_te, Y_te = load_runs(test)


# moving average over time for every cell; near t=0 and t=200 s the window gets shorter
def smooth(Y, w):
    h = w // 2
    S = np.empty_like(Y)
    for k in range(Y.shape[1]):
        S[:, k] = Y[:, max(0, k - h):k + h + 1].mean(axis=1)
    return S


# smoothed FDS = an ideal smooth model; its error against raw FDS = rough error floor
out = {}
for w in windows:
    out[f"floor_w{w}"] = report(f"smoothed FDS (w={w}) vs raw FDS, test", smooth(Y_te, w), Y_te)

# mean field over the training runs = a model that ignores the 5 parameters
_, Y_tr = load_runs(train)
mean_field = Y_tr.mean(axis=0)
del Y_tr
baseline = np.broadcast_to(mean_field, Y_te.shape)
out["baseline_vs_rawFDS"] = report("baseline vs raw FDS, test", baseline, Y_te)
for w in windows:
    out[f"baseline_vs_smooth_w{w}"] = report(
        f"baseline vs smoothed FDS (w={w}), test", baseline, smooth(Y_te, w)
    )

if check_net:
    pred = to_physical(predict_runs(model, P_te), meta["scaling"])
    out["net_vs_raw"] = report("net vs raw FDS, test", pred, Y_te)
    for w in windows:
        out[f"net_vs_smooth_w{w}"] = report(f"net vs smoothed FDS (w={w}), test", pred, smooth(Y_te, w))

with open(os.path.join(out_dir, "noise_check.json"), "w") as f:
    json.dump(out, f, indent=1)

# one test run: slice sum raw vs smoothed
sec = np.arange(n_times) * 2
plt.figure(figsize=(9, 4))
plt.plot(sec, Y_te[0].sum(axis=(1, 2)), "k-", lw=1, label="FDS raw")
for w in windows:
    plt.plot(sec, smooth(Y_te[:1], w)[0].sum(axis=(1, 2)), label=f"smoothed, w={w}")
plt.title(f"Run_{test[0]}: slice sum of HRRPUV"); plt.xlabel("t [s]"); plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "noise_check.png"), dpi=120)
print("saved noise_check.json and noise_check.png in", out_dir)
