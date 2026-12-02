import os
import csv
import json
import datetime
import subprocess
import numpy as np
import h5py

here = os.path.dirname(os.path.abspath(__file__))
h5_file = os.path.join(here, "..", "hrrpuv_data_500_runs_float32.h5")
split_file = os.path.join(here, "split.json")
log_file = os.path.join(here, "experiments.csv")
results_dir = os.path.join(here, "results")

n_train = 10         # training runs: Run_1 ... Run_n_train (at most 400)      
n_validation = 5
n_test =  5
seed = 0
n_times = 101         # t = 0, 2, ..., 200 s

# sampling bounds from input_space_sampling.py: E, mma_com, mma_radf, cp, em
lower = np.array([0.9 * 1.64e5, 0.9 * 25610, 0.9 * 0.33, 0.9 * 1.0, 0.9 * 0.96])
upper = np.array([1.1 * 1.64e5, 1.1 * 25610, 1.1 * 0.33, 1.1 * 1.0, 1.0 * 0.96])

os.makedirs(results_dir, exist_ok=True)


# run numbers (Run_1 -> 1) from split.json; validation and test runs never change
def split_runs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split the runs into training, validation, and test sets.
    Returns:
        tuple: A tuple containing the training, validation, and test run numbers.
    """
    
    with open(split_file) as f:
        s = json.load(f)
    assert n_train <= len(s["train_pool"])
    assert n_validation <= len(s["validation"])
    assert n_test <= len(s["test"])
    train = np.array(s["train_pool"][:n_train])
    validation = np.array(s["validation"][:n_validation])
    test = np.array(s["test"][:n_test])
    return train, validation, test


# scaled parameters and fields (float32) for a list of run numbers
def load_runs(runs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Load scaled parameters and fields for a list of run numbers.
    Parameters:
        runs (list): A list of run numbers to load.

    Returns:
        tuple: A tuple containing the scaled parameters and fields 
        for the specified runs.
    """
    
    with h5py.File(h5_file, "r") as f:
        doe = f["Parameter/DOE"][:]
        g = f["slices/HRRPUV_PBY=0.04"]
        Y = np.stack([g["Run_" + str(r)][:] for r in runs])
    assert Y.shape == (len(runs), n_times, 28, 70)
    return scale_params(doe[runs - 1]), Y.astype(np.float32)



def scale_params(doe: np.ndarray) -> np.ndarray:
    """
    Scale the input parameters to the range [0, 1] based on the provided 
    lower and upper bounds.
    """
    return ((doe - lower) / (upper - lower)).astype(np.float32)


def fit_min_max(Y_train: np.ndarray) -> tuple[float, float]:
    """
    Fit global min/max bounds using the training fields.
    Parameters:
        Y_train (np.ndarray): The training fields used to derive the bounds.
    Returns:
        tuple[float, float]: The training-data minimum and maximum.
    """
    v_min = float(np.min(Y_train))
    v_max = float(np.max(Y_train))
    if v_min == v_max:
        raise ValueError("Cannot min-max scale constant training data")
    return v_min, v_max


def to_scaled(Y: np.ndarray, v_min: float, v_max: float) -> np.ndarray:
    return (Y - v_min) / (v_max - v_min)


def to_physical(Z: np.ndarray, scaling) -> np.ndarray:
    """
    Undo the output scaling recorded in a checkpoint (meta["scaling"]), so every
    checkpoint is converted with the scaling it was trained with, not today's.
      {"method": "minmax", "v_min", "v_max"}  current scaling (since 0f33f07)
      {"method": "log1p", "s"}                old scaling log1p(max(Y,0)) / s
    Bare values from checkpoints without meta: float s -> log1p, (v_min, v_max) -> minmax.
    """
    if isinstance(scaling, (int, float)):
        scaling = {"method": "log1p", "s": float(scaling)}
    elif isinstance(scaling, (tuple, list)):
        scaling = {"method": "minmax", "v_min": scaling[0], "v_max": scaling[1]}
    method = scaling.get("method")
    if method == "minmax":
        return Z * (scaling["v_max"] - scaling["v_min"]) + scaling["v_min"]
    if method == "log1p":
        return np.expm1(np.maximum(Z, 0) * scaling["s"])
    raise ValueError(f"unknown output scaling method {method!r}; add it to to_physical in data.py")


# plot one (28, 70) field: x (28 cells) horizontal, z (70 cells) vertical, 4 cm cells
cell = 0.04


def show_field(ax, field, **kw):
    im = ax.imshow(field.T, origin="lower", extent=[0, 28 * cell, 0, 70 * cell], **kw)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    return im


# experiment log: one row per evaluated model, with the git commit it was trained on;
# run_id = folder in results/runs/ that holds the checkpoint, config and plots of that row
log_cols = ["date", "commit", "run_id", "model", "n_train", "n_validation", "n_test", "seed", "epochs", "lr", "batch_size", "best_epoch"] + \
           [s + "_" + k for s in ("val", "test") for k in ("rel_l2_mean", "rel_l2_max", "mse", "rmse", "mae", "r2")]


def git_version():
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here, capture_output=True, text=True).stdout.strip()
        return (h or "unknown") + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def add_metrics(row, name, res):
    for k, v in res.items():
        row[name + "_" + k] = round(v, 5)


def log_experiment(row):
    # row["commit"] (the training commit) wins over the commit at evaluation time
    row = {"date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "commit": git_version(), **row}
    cols = log_cols
    if os.path.exists(log_file):
        with open(log_file, newline="") as f:
            r = csv.DictReader(f)
            header, rows = r.fieldnames or [], list(r)
        # columns added to log_cols later: rewrite the file with the union, old rows keep their values
        cols = log_cols + [c for c in header if c not in log_cols]
        if header != cols:
            with open(log_file, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols, restval="")
                w.writeheader()
                w.writerows(rows)
            print("migrated", os.path.basename(log_file), "header:", len(rows), "rows kept")
    new = not os.path.exists(log_file)
    with open(log_file, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="", extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print("logged to", os.path.basename(log_file), "commit", row["commit"], "run", row.get("run_id", ""))
