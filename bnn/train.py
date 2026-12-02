import os
import numpy as np
import torch
from data import *
from model import Decoder
from runs import new_run, write_config, data_info

# settings
epochs = 300
batch_size = 256
lr = 1e-3
# decoder size: hidden units of the dense layer and channels of the conv layers
# (512 / 64,32,16 gave the same error as this, see experiments.csv -> small decoder kept)
sizes = {"n_hidden": 256, "c0": 32, "c1": 16, "c2": 8}
boundary_weight = 0.2
hrrpuv_min = 0.0
hrrpuv_max = 50000.0
# short label for what this run tries, added to the folder name (e.g. "physloss"); "" = none
run_tag = ""

# own folder per run in results/runs/, so a new run never overwrites an old one
run_dir, commit = new_run(n_train, run_tag)
ckpt_file = os.path.join(run_dir, "best_model.pt")

torch.manual_seed(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device", device)

train, validation, test = split_runs()
P_train, Y_train = load_runs(train)
P_val, Y_val = load_runs(validation)
v_min, v_max = fit_min_max(Y_train)
t = np.arange(n_times) / (n_times - 1)

# everything needed to use the checkpoint later, stored inside it (and as config.json):
# evaluate.py takes scaling and split from here, never from the current data.py
meta = {"format": 2,
        "scaling": {"method": "minmax", "v_min": v_min, "v_max": v_max},
        "config": {"n_train": n_train, "n_validation": n_validation, "n_test": n_test, "seed": seed,
                   "epochs": epochs, "lr": lr, "batch_size": batch_size, "sizes": sizes,
                   "loss": "physical_mse+boundary", "boundary_weight": boundary_weight,
                   "hrrpuv_min": hrrpuv_min, "hrrpuv_max": hrrpuv_max, "run_tag": run_tag},
        "split": {"train": train.tolist(), "validation": validation.tolist(), "test": test.tolist()},
        "commit": commit, "data": data_info(), "best_epoch": None}
write_config(run_dir, meta)


def physical_loss(pred_scaled, true_scaled, v_min, v_max):
    scale = v_max - v_min
    pred = pred_scaled * scale + v_min
    true = true_scaled * scale + v_min
    mse = torch.mean(torch.square(true - pred))
    lower_penalty = torch.mean(torch.square(torch.relu(hrrpuv_min - pred)))
    upper_penalty = torch.mean(torch.square(torch.relu(pred - hrrpuv_max)))
    return mse + boundary_weight * (lower_penalty + upper_penalty)


# one row per (run, time step): [5 scaled params, t] -> scaled field
def make_pairs(P, Y):
    n = len(P)
    X = np.concatenate([np.repeat(P, n_times, axis=0), np.tile(t, n)[:, None]], axis=1)
    T = to_scaled(Y, v_min, v_max).reshape(n * n_times, 1, 28, 70)
    return torch.tensor(X, dtype=torch.float32, device=device), torch.tensor(T, dtype=torch.float32, device=device)


X_tr, T_tr = make_pairs(P_train, Y_train)
X_va, T_va = make_pairs(P_val, Y_val)
del Y_train, Y_val
print("train runs", len(train), "pairs", X_tr.shape[0], "| val runs", len(validation), "pairs", X_va.shape[0])

model = Decoder(**sizes).to(device)
print("parameters", sum(p.numel() for p in model.parameters()))
opt = torch.optim.Adam(model.parameters(), lr=lr)

best = float("inf")
best_epoch = 0
history = []
for epoch in range(1, epochs + 1):
    model.train()
    perm = torch.randperm(X_tr.shape[0], device=device)
    tot = 0.0
    for k in range(0, len(perm), batch_size):
        b = perm[k:k + batch_size]
        opt.zero_grad()
        loss = physical_loss(model(X_tr[b]), T_tr[b], v_min, v_max)
        loss.backward()
        opt.step()
        tot += loss.item() * len(b)
    train_loss = tot / len(perm)

    model.eval()
    with torch.no_grad():
        val_tot = sum(
            physical_loss(model(X_va[k:k + 1024]), T_va[k:k + 1024], v_min, v_max).item()
            * len(X_va[k:k + 1024])
            for k in range(0, X_va.shape[0], 1024)
        )
        val_loss = val_tot / X_va.shape[0]
    history.append([train_loss, val_loss])

    if val_loss < best:
        best, best_epoch = val_loss, epoch
        meta["best_epoch"] = best_epoch
        torch.save({"model": model.state_dict(), "meta": meta}, ckpt_file)
    if epoch % 10 == 0 or epoch == 1:
        print(f"epoch {epoch} train {train_loss:.5f} val {val_loss:.5f} best {best:.5f} (epoch {best_epoch})")

np.save(os.path.join(run_dir, "loss_history.npy"), np.array(history))
write_config(run_dir, meta)   # again, now with best_epoch
print("done:", os.path.basename(run_dir), "| best epoch", best_epoch, "| next: evaluate.py with run = 'latest'")
