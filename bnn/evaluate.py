import json
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import *
from metrics import *
from model import predict_runs
from runs import resolve_run, load_run, check_split, split_arrays, eval_dir

# settings
run = "latest"        # folder name in results/runs/ (e.g. "legacy_n128"), or "latest"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
run_dir = resolve_run(run)
results_out = eval_dir(run_dir)     # every output of this script goes next to the model it belongs to
print("evaluating", os.path.basename(run_dir))

# scaling, split and settings come from the checkpoint, not from the current data.py
model, meta = load_run(run_dir, device)
check_split(meta)
cfg, scaling = meta["config"], meta["scaling"]
train, validation, test = split_arrays(meta)
sizes = cfg.get("sizes", {})

_, Y_train = load_runs(train)
mean_field = Y_train.mean(axis=0)
del Y_train

res, spread = {}, {}
row = {k: cfg.get(k) for k in ("n_train", "seed", "epochs", "lr", "batch_size")}
row.update(best_epoch=meta["best_epoch"], commit=meta["commit"], run_id=os.path.basename(run_dir),
           n_validation=len(validation), n_test=len(test))
row["model"] = "deterministic" if not sizes else f"deterministic_h{sizes['n_hidden']}_c{sizes['c0']}"
for name, runs in (("val", validation), ("test", test)):
    P, Y = load_runs(runs)
    pred = to_physical(predict_runs(model, P), scaling)
    res[name] = report("net " + name, pred, Y)
    res[name + "_baseline"] = report("baseline " + name, np.broadcast_to(mean_field, Y.shape), Y)
    add_metrics(row, name, res[name])
    # computed inside the loop because pred is overwritten on the next pass
    spread[name] = spread_ratio_vs_time(pred, Y)
    res[name + "_spread_ratio"] = [None if np.isnan(v) else float(v) for v in spread[name]]
pred_te, true_te = pred, Y

sec = np.arange(n_times) * 2
for name, r in spread.items():
    k = int(np.nanargmin(r))
    print(f"spread ratio {name}: mean={np.nanmean(r):.3f}  min={r[k]:.3f} at t={sec[k]} s  "
          f"({int(np.isnan(r).sum())} frames without FDS spread)")
np.save(os.path.join(results_out, "spread_ratio.npy"), np.stack([spread["val"], spread["test"]]))
with open(os.path.join(results_out, "eval_metrics.json"), "w") as f:
    json.dump(res, f, indent=1)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(sec, spread["test"], label="net test")
ax.plot(sec, spread["val"], label="net val", alpha=0.6)
ax.axhline(1, color="k", ls="--", lw=1, label="FDS spread")
ax.axhline(0, color="C3", ls=":", lw=1, label="mean-field baseline")
ax.set_xlabel("t [s]"); ax.set_ylabel("mean std(net) / mean std(FDS)")
ax.set_title("spread ratio across runs"); ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(results_out, "eval_spread.png"), dpi=120)
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
h = np.load(os.path.join(run_dir, "loss_history.npy"))
ax[0].semilogy(h[:, 0], label="train"); ax[0].semilogy(h[:, 1], label="val")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel(f"loss ({cfg.get('loss', '?')})"); ax[0].legend()
for k in range(min(4, len(test))):
    ax[1].plot(sec, total_vs_time(true_te)[k], "-", color=f"C{k}")
    ax[1].plot(sec, total_vs_time(pred_te)[k], "--", color=f"C{k}", label=f"Run_{test[k]}")
ax[1].set_title("slice sum of HRRPUV (solid FDS, dashed net)"); ax[1].set_xlabel("t [s]")
ax[1].legend()
ax[2].plot(sec, rmse_vs_time(pred_te, true_te), label="net")
ax[2].plot(sec, rmse_vs_time(np.broadcast_to(mean_field, true_te.shape), true_te), label="baseline")
ax[2].set_title("RMSE vs time (test) [kW/m3]"); ax[2].set_xlabel("t [s]"); ax[2].legend()
plt.tight_layout()
plt.savefig(os.path.join(results_out, "eval_curves.png"), dpi=120)

worst = int(np.argmax(rel_l2(pred_te, true_te)))
# rows: t = 50, 100, 200 s; columns: FDS, net (same colour scale), abs error
fig, ax = plt.subplots(3, 3, figsize=(10, 16), layout="constrained")
for j, k in enumerate((25, 50, 100)):
    vmax = true_te[worst, k].max()
    im = show_field(ax[j, 0], true_te[worst, k], vmin=0, vmax=vmax); ax[j, 0].set_title(f"FDS t={sec[k]} s")
    show_field(ax[j, 1], pred_te[worst, k], vmin=0, vmax=vmax); ax[j, 1].set_title(f"net t={sec[k]} s")
    plt.colorbar(im, ax=ax[j, :2].tolist(), label="HRRPUV [kW/m3]")
    im = show_field(ax[j, 2], np.abs(pred_te[worst, k] - true_te[worst, k])); ax[j, 2].set_title("abs error")
    plt.colorbar(im, ax=ax[j, 2], label="kW/m3")
plt.suptitle(f"worst test run (Run_{test[worst]})")
plt.savefig(os.path.join(results_out, "eval_fields.png"), dpi=120)
print("saved plots")
# last, so a logging problem never loses the metrics and figures above
log_experiment(row)
