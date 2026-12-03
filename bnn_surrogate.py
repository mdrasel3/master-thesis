# Bayesian neural network (BNN) surrogate for the FDS HRRPUV slice (PBY = 0.04), all in one file.
#
#   0 settings | 1 run folder | 2 data + scaling | 3 Bayesian decoder | 4 ELBO training
#   5 loss plots | 6 test metrics | 7 comparison plots | 8 UQ: 10k Sobol -> moments -> score | 9 save + log
#
# Task: (5 uncertain PMMA parameters, time t) -> HRRPUV field (28 x 70) for all 101 snapshots (t = 0..200 s).
# The Bayesian parts are ported from Misc/BNN (bnn_model.py, bnn_train.py, bnn_moments.py);
# the decoder geometry and the bookkeeping (one folder per run, scaling stored in the checkpoint)
# come from bnn/ (model.py, data.py, runs.py, metrics.py, evaluate.py).
#
# Run from Code/:  ../thesis-env/Scripts/python.exe bnn_surrogate.py
# Date: 2026-12-02
# Author: Md Rasel

# %% 0. Settings
import os
import sys
import csv
import json
import math
import time
import shutil
import datetime
import subprocess

import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis, norm

SMOKE = True          # True: 10/5/5 runs and a few epochs, only to check the pipeline end to end
TRAIN = True          # False: skip training, load the checkpoint of RUN and redo evaluation + moments
RUN = "latest"        # used when TRAIN = False: folder name in bnn_surrogate_results/runs/, or "latest"
RUN_TAG = ""          # short label for what this run tries, added to the folder name (e.g. "klruns")

# data split: validation/test are the fixed runs of bnn/split.json, training = first N_TRAIN of the pool
N_TRAIN, N_VAL, N_TEST = 400, 50, 50
SEED = 0

# optimisation
EPOCHS = 300
BATCH_SIZE = 256      # (run, t) pairs per step; 40,400 pairs / 256 = 158 steps per epoch
LR = 1e-3             # Adam default, as for the deterministic decoder

# decoder size: same as the deterministic bnn/model.py Decoder (512/64 gave the same error there)
SIZES = {"n_hidden": 256, "c0": 32, "c1": 16, "c2": 8}

# Bayesian settings (see the cells below for the why)
PRIOR_SIGMA = 1.0         # prior N(0, 1) on every weight, as in Misc/BNN
RHO_INIT = -5.0           # initial weight std softplus(-5) ~ 0.007: start almost deterministic
KL_ANNEAL_EPOCHS = 100    # beta goes 0 -> 1 over these epochs
KL_PER = "pairs"          # "pairs": KL / 40,400 (exact ELBO) | "runs": KL / 400 (101x stronger prior)
NOISE_INIT = 0.1          # initial aleatoric std (scaled units), as in Misc/BNN
NOISE_FLOOR = 1e-3        # smallest aleatoric std (scaled units)

# evaluation
EVAL_EVERY = 5            # validation NLL every N epochs (and at epoch 1 and the last epoch)
N_MC_VAL = 10             # weight samples for the validation prediction
N_MC_TEST = 50            # weight samples for the test prediction
PLOT_TIMES_S = (50, 100, 200)
N_PLOT_RUNS = 5           # test runs with a full field comparison figure

# UQ / moments (previous SBI thesis Eq. 2.32-2.33, PODI.py)
# Cell 8 answers a different question than field prediction: "if the 5 inputs are uncertain, what is
# the distribution of the field?" (Farzad's SBI use case). For predicting one run's transient field,
# cells 6-7 are the evaluation; switch this off to skip cell 8 (and the chaospy import).
COMPUTE_MOMENTS = False
MOMENT_TIMES_S = (50, 100, 200)   # 200 s is always added: the headline number comparable to PODI
N_NEW = 10000                     # new Sobol inputs pushed through the surrogate
MOMENT_CHUNK = 100                # sample mode: one fresh weight draw per chunk of this many inputs
N_MC_MEAN_MODE = 20               # mean mode: weight samples averaged per input
N_BOOT = 200                      # bootstrap resamples of the 500-run reference
MOMENT_WEIGHTS = {"mean": 0.45, "std": 0.35, "skew": 0.15, "kurt": 0.05}   # Table 2.1

if SMOKE:
    N_TRAIN, N_VAL, N_TEST = 10, 5, 5
    EPOCHS, KL_ANNEAL_EPOCHS, EVAL_EVERY = 4, 2, 1
    N_MC_VAL, N_MC_TEST, N_MC_MEAN_MODE = 3, 5, 3
    N_NEW, N_BOOT = 1000, 20
MOMENT_TIMES_S = tuple(sorted(set(MOMENT_TIMES_S) | {200}))

# fixed facts about the data
N_TIMES = 101                 # t = 0, 2, ..., 200 s
DT = 2                        # seconds between snapshots
SHAPE = (28, 70)              # (x, z) cells
CELL = 0.04                   # cell size [m]
# sampling bounds from input_space_sampling.py: E, mma_com, mma_radf, cp, em (em upper bound = nominal)
LOWER = np.array([0.9 * 1.64e5, 0.9 * 25610, 0.9 * 0.33, 0.9 * 1.0, 0.9 * 0.96])
UPPER = np.array([1.1 * 1.64e5, 1.1 * 25610, 1.1 * 0.33, 1.1 * 1.0, 1.0 * 0.96])

# paths relative to this file, so the script works from any working directory
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
H5_FILE = os.path.join(HERE, "hrrpuv_data_500_runs_float32.h5")
SPLIT_FILE = os.path.join(HERE, "bnn", "split.json")
PODI_DIR = os.path.join(HERE, "PODI_output_files")
RESULTS_DIR = os.path.join(HERE, "bnn_surrogate_results")
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")
LATEST_FILE = os.path.join(RESULTS_DIR, "latest.txt")
CSV_FILE = os.path.join(RESULTS_DIR, "experiments.csv")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# %% 1. Seeds and run folder
# Every training run gets its own folder bnn_surrogate_results/runs/<date>_<time>_n<N>[_tag]/ that is
# never overwritten (Farzad's single results folder is overwritten on every run). The folder holds a
# copy of this script = the exact code of the run, and the checkpoint stores scaling, split and settings,
# so evaluation never takes them from the *current* code (that caused the old to_physical TypeError).
torch.manual_seed(SEED)
np.random.seed(SEED)


def git_version():
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE,
                               capture_output=True, text=True).stdout.strip()
        return (h or "unknown") + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


class Tee:
    # print to the console and to a log file in the run folder at the same time
    def __init__(self, path):
        self.console = getattr(sys.stdout, "console", sys.stdout)   # do not stack Tees when a cell is rerun
        self.file = open(path, "a", encoding="utf-8")

    def write(self, s):
        # flush every write: if the process is killed (out of memory, closed laptop) the log on disk is
        # still complete up to the last line instead of empty
        self.console.write(s)
        self.file.write(s)
        self.file.flush()

    def flush(self):
        self.console.flush()
        self.file.flush()


if TRAIN:
    base = datetime.datetime.now().strftime("%Y-%m-%d_%H%M") + f"_n{N_TRAIN}" + ("_smoke" if SMOKE else "") \
        + (f"_{RUN_TAG}" if RUN_TAG else "")
    run_dir, k = os.path.join(RUNS_DIR, base), 2
    while os.path.exists(run_dir):            # two runs in the same minute
        run_dir, k = os.path.join(RUNS_DIR, f"{base}_{k}"), k + 1
    os.makedirs(run_dir)
    with open(LATEST_FILE, "w") as f:
        f.write(os.path.basename(run_dir))
    if "__file__" in globals():
        shutil.copy(os.path.abspath(__file__), os.path.join(run_dir, "bnn_surrogate.py"))
else:
    name = RUN
    if name == "latest":
        with open(LATEST_FILE) as f:
            name = f.read().strip()
    run_dir = os.path.join(RUNS_DIR, name)
    if not os.path.isfile(os.path.join(run_dir, "best_model.pt")):
        raise FileNotFoundError(f"no best_model.pt in {run_dir}; available: {sorted(os.listdir(RUNS_DIR))}")

ckpt_file = os.path.join(run_dir, "best_model.pt")
out_dir = os.path.join(run_dir, "eval")       # everything after training; redone when TRAIN = False
os.makedirs(out_dir, exist_ok=True)
sys.stdout = Tee(os.path.join(run_dir, "train.log" if TRAIN else "eval.log"))
print("=" * 70)
print("run folder", run_dir)
print("commit", git_version(), "| device", device, "| SMOKE", SMOKE, "| TRAIN", TRAIN)


# %% 2. Data and scaling
# Inputs: physical parameters -> [0, 1] with the sampling bounds. This is the Uniform CDF, i.e. the same
# unit cube PODI and the 10k Sobol points live in, so the surrogate can be fed Sobol points directly.
# Outputs: global min-max over the TRAINING runs only (validation/test must not leak into the scaling).
# One number for the whole field (not per cell): keeps the relative size of cells, so the hot flame
# core is not blown up to the same range as cells that barely burn.
def scale_params(doe):
    return ((doe - LOWER) / (UPPER - LOWER)).astype(np.float32)


def load_runs(runs, times=slice(None)):
    """Scaled parameters (n, 5) and physical fields (n, 101, 28, 70) [or the selected times] in kW/m3."""
    with h5py.File(H5_FILE, "r") as f:
        doe = f["Parameter/DOE"][:]
        g = f["slices/HRRPUV_PBY=0.04"]
        Y = np.stack([g[f"Run_{r}"][times] for r in runs]).astype(np.float32)
    return scale_params(doe[np.asarray(runs) - 1]), Y


T_GRID = (np.arange(N_TIMES) / (N_TIMES - 1)).astype(np.float32)   # t / 200 s in [0, 1]


def make_inputs(P):
    # one row per (run, t): [5 scaled params, t/200]; run-major order, so reshape(n, 101, ...) undoes it
    return np.concatenate([np.repeat(P, N_TIMES, axis=0), np.tile(T_GRID, len(P))[:, None]], axis=1)


if TRAIN:
    with open(SPLIT_FILE) as f:
        s = json.load(f)
    split = {"train": s["train_pool"][:N_TRAIN], "validation": s["validation"][:N_VAL], "test": s["test"][:N_TEST]}
    ckpt = None
else:
    # split, scaling and model settings come from the checkpoint, never from the settings above
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    split = ckpt["meta"]["split"]
train_runs, val_runs, test_runs = (np.array(split[k]) for k in ("train", "validation", "test"))

P_train, Y_train = load_runs(train_runs)
if TRAIN:
    v_min, v_max = float(Y_train.min()), float(Y_train.max())
else:
    v_min, v_max = ckpt["meta"]["scaling"]["v_min"], ckpt["meta"]["scaling"]["v_max"]
R = v_max - v_min
mean_field = Y_train.mean(axis=0)     # baseline: a "model" that ignores the 5 parameters


def to_scaled(Y):
    return (Y - v_min) / R


print(f"runs: train {len(train_runs)} | val {len(val_runs)} | test {len(test_runs)}")
print(f"output scaling (train runs): v_min {v_min:.4f}  v_max {v_max:.2f} kW/m3")


# %% 3. Bayesian decoder
# A normal layer has one number per weight. Here every weight is a Gaussian N(mu, s^2): the network learns
# mu AND s and draws new weights on every forward pass. Different draws -> different fields; their spread
# is the epistemic (model) uncertainty. s = softplus(rho) > 0 for any real rho the optimiser chooses.
def kl_gauss(mu, rho, prior_sigma):
    # closed-form KL( N(mu, s^2) || N(0, p^2) ) = log(p/s) + (s^2 + mu^2) / (2 p^2) - 1/2, summed
    s = F.softplus(rho)
    return (torch.log(prior_sigma / s) + (s ** 2 + mu ** 2) / (2 * prior_sigma ** 2) - 0.5).sum()


class BayesLayer(nn.Module):
    """Shared part of all Bayesian layers: weight/bias means and rhos, sampling, KL."""

    def __init__(self, w_shape, n_out, fan_in, prior_sigma, rho_init):
        super().__init__()
        self.prior_sigma = prior_sigma
        # means initialised like the deterministic layers (uniform +-1/sqrt(fan_in)), so the signal
        # neither explodes nor dies through the layers at the start
        bound = 1 / math.sqrt(fan_in)
        self.w_mu = nn.Parameter(torch.empty(w_shape).uniform_(-bound, bound))
        self.b_mu = nn.Parameter(torch.empty(n_out).uniform_(-bound, bound))
        # rho = -5 -> s ~ 0.007: almost deterministic at the start, so the mean is learned first;
        # the KL term then widens s wherever the data allow it
        self.w_rho = nn.Parameter(torch.full(w_shape, rho_init))
        self.b_rho = nn.Parameter(torch.full((n_out,), rho_init))

    def sample(self):
        # reparameterisation trick: w = mu + s * eps, eps ~ N(0, 1). The randomness is only in eps,
        # so gradients flow into mu and s. One draw per forward call, shared by the whole batch.
        w = self.w_mu + F.softplus(self.w_rho) * torch.randn_like(self.w_mu)
        b = self.b_mu + F.softplus(self.b_rho) * torch.randn_like(self.b_mu)
        return w, b

    def kl(self):
        return kl_gauss(self.w_mu, self.w_rho, self.prior_sigma) + kl_gauss(self.b_mu, self.b_rho, self.prior_sigma)


class BayesLinear(BayesLayer):
    def __init__(self, n_in, n_out, **kw):
        super().__init__((n_out, n_in), n_out, n_in, **kw)

    def forward(self, x):
        w, b = self.sample()
        return F.linear(x, w, b)


class BayesConvTranspose2d(BayesLayer):
    # upsampling: the same small kernel at every position -> "neighbouring cells look alike" is built in
    def __init__(self, c_in, c_out, kernel, stride, padding, **kw):
        kh, kw_ = (kernel, kernel) if isinstance(kernel, int) else kernel
        super().__init__((c_in, c_out, kh, kw_), c_out, c_in * kh * kw_, **kw)   # torch layout (in, out, kh, kw)
        self.stride, self.padding = stride, padding

    def forward(self, x):
        w, b = self.sample()
        return F.conv_transpose2d(x, w, b, stride=self.stride, padding=self.padding)


class BayesConv2d(BayesLayer):
    def __init__(self, c_in, c_out, kernel, padding, **kw):
        super().__init__((c_out, c_in, kernel, kernel), c_out, c_in * kernel * kernel, **kw)
        self.padding = padding

    def forward(self, x):
        w, b = self.sample()
        return F.conv2d(x, w, b, padding=self.padding)


class BayesDecoder(nn.Module):
    """(5 scaled params, t/200) -> mean and std of the scaled 28x70 field.

    Same geometry as the deterministic bnn/model.py Decoder: dense 6 -> 256 -> 32x7x35,
    transposed convs 7x35 -> 14x70 -> 28x70, 3x3 conv to the output.
    Output has 2 channels: the field mean and the aleatoric std. Why an input-dependent std: the
    noise the 5 parameters cannot explain is ~0 at ignition (all runs identical) and dominated by
    turbulent flicker late; the old per-cell noise map of Misc/BNN was made for t = 200 s only and
    would be too wide early and too narrow late.
    """

    def __init__(self, n_input=6, n_hidden=256, c0=32, c1=16, c2=8,
                 prior_sigma=1.0, rho_init=-5.0, noise_init=0.1, noise_floor=1e-3):
        super().__init__()
        kw = {"prior_sigma": prior_sigma, "rho_init": rho_init}
        self.c0 = c0
        self.log_noise_init = math.log(noise_init)
        self.noise_floor = noise_floor
        self.fc1 = BayesLinear(n_input, n_hidden, **kw)
        self.fc2 = BayesLinear(n_hidden, c0 * 7 * 35, **kw)
        self.up1 = BayesConvTranspose2d(c0, c1, 4, 2, 1, **kw)                 # 7x35  -> 14x70
        self.up2 = BayesConvTranspose2d(c1, c2, (4, 3), (2, 1), (1, 1), **kw)  # 14x70 -> 28x70
        self.out = BayesConv2d(c2, 2, 3, 1, **kw)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h)).view(-1, self.c0, 7, 35)
        h = F.relu(self.up1(h))
        h = F.relu(self.up2(h))
        o = self.out(h)
        mu = o[:, 0]
        # std = floor + exp(raw + log(noise_init)): starts at ~noise_init and can never go below the
        # floor. Without a floor the NLL runs to -infinity on cells that are always 0 (error -> 0,
        # log s -> -inf). A smooth floor instead of clamp keeps a gradient everywhere.
        sigma = self.noise_floor + torch.exp(torch.clamp(o[:, 1] + self.log_noise_init, max=10.0))
        return mu, sigma

    def kl(self):
        return sum(m.kl() for m in self.modules() if isinstance(m, BayesLayer))


def gaussian_nll(y, mu, sigma):
    # negative log-likelihood of y under N(mu, sigma^2), per cell:
    #   0.5 ((y - mu) / sigma)^2 + log sigma + 0.5 log(2 pi)
    # SUM over the 1960 cells: a field's likelihood is the product over its cells; a MEAN over cells
    # would make the data 1960x weaker against the KL term. Returns one value per field.
    return (0.5 * ((y - mu) / sigma) ** 2 + torch.log(sigma) + 0.5 * math.log(2 * math.pi)).flatten(1).sum(1)


@torch.no_grad()
def mc_predict(model, X, n_mc, chunk=1024):
    """n_mc weight samples per input -> predictive mean, epistemic and aleatoric variance (scaled units).

    epistemic var = variance of mu over weight draws   (what more training data would reduce)
    aleatoric var = mean of sigma^2 over weight draws  (what the 5 parameters cannot explain)
    Also: one predictive draw per input (weight sample + noise), and mean/var of the slice sum
    (the noise of different cells is independent in the likelihood, so its variances add up).
    Accumulated in float64: var = E[mu^2] - E[mu]^2 cancels badly in float32 when var << mean^2.
    """
    model.eval()
    n = len(X)
    out = {k: np.empty((n, *SHAPE), np.float32) for k in ("mean", "epi_var", "ale_var", "draw")}
    out["sum_mean"], out["sum_var"] = np.empty(n), np.empty(n)
    for a in range(0, n, chunk):
        x = torch.as_tensor(X[a:a + chunk], dtype=torch.float32, device=device)
        s1 = s2 = sa = t1 = t2 = ta = 0.0
        for k in range(n_mc):
            mu, sig = model(x)
            if k == 0:
                out["draw"][a:a + chunk] = (mu + sig * torch.randn_like(sig)).cpu().numpy()
            mu, var = mu.double(), sig.double() ** 2
            s1, s2, sa = s1 + mu, s2 + mu ** 2, sa + var
            tot = mu.sum((1, 2))
            t1, t2, ta = t1 + tot, t2 + tot ** 2, ta + var.sum((1, 2))
        m, tm = s1 / n_mc, t1 / n_mc
        out["mean"][a:a + chunk] = m.cpu().numpy()
        out["epi_var"][a:a + chunk] = torch.clamp(s2 / n_mc - m ** 2, min=0).cpu().numpy()
        out["ale_var"][a:a + chunk] = (sa / n_mc).cpu().numpy()
        out["sum_mean"][a:a + chunk] = tm.cpu().numpy()
        out["sum_var"][a:a + chunk] = (torch.clamp(t2 / n_mc - tm ** 2, min=0) + ta / n_mc).cpu().numpy()
    return out


def nll_per_cell(y, mean, var):
    # NLL of the Gaussian approximation of the predictive distribution (mean, epistemic + aleatoric var)
    return float(np.mean(0.5 * (y - mean) ** 2 / var + 0.5 * np.log(var) + 0.5 * math.log(2 * math.pi)))


cfg_model = {**SIZES, "prior_sigma": PRIOR_SIGMA, "rho_init": RHO_INIT,
             "noise_init": NOISE_INIT, "noise_floor": NOISE_FLOOR}
if not TRAIN:
    cfg_model = ckpt["meta"]["config"]["model"]
model = BayesDecoder(**cfg_model).to(device)
n_weights = sum(p.numel() for n_, p in model.named_parameters() if n_.endswith("_mu"))
print("Bayesian weights:", n_weights, "(x2 learnable: mu and rho)")


# %% 4. ELBO training
# Loss = NLL (how badly the sampled network fits the data) + beta * KL / N (how far the weight
# distributions moved from the prior). Minimising it with beta = 1 = maximising the ELBO.
# KL / N: the NLL is per training pair, the KL is for the whole network, so both are put "per pair".
#   KL_PER = "pairs": N = number of (run, t) pairs (40,400 for 400 runs): the exact ELBO if every
#                     snapshot were an independent observation.
#   KL_PER = "runs":  N = number of runs (400): the 101 snapshots of one run are strongly correlated,
#                     so the data carry far less information than 40,400 independent fields. This
#                     weights the prior 101x stronger; compare it if the epistemic std collapses.
# The boundary penalty of bnn/train.py (HRRPUV in [0, 50000]) is not used: it has no meaning inside a
# likelihood. Physical fields are clipped at 0 when predicting instead.
# Model selection on validation NLL (not on test, unlike Farzad's PTC script): NLL also punishes a std
# that is too large OR too small; the test runs are only used for reporting.
history = []
if TRAIN:
    commit = git_version()
    X_tr = torch.tensor(make_inputs(P_train), device=device)
    Y_tr = torch.tensor(to_scaled(Y_train).reshape(-1, *SHAPE), device=device)
    P_val, Y_val = load_runs(val_runs)
    X_va = make_inputs(P_val)
    Y_va = to_scaled(Y_val).reshape(-1, *SHAPE)
    n_kl = len(X_tr) if KL_PER == "pairs" else len(train_runs)
    print(f"train pairs {len(X_tr)} | val pairs {len(X_va)} | KL divided by {n_kl} ({KL_PER})")

    meta = {"format": 3, "model": "bayes_decoder",
            "scaling": {"method": "minmax", "v_min": v_min, "v_max": v_max},
            "config": {"model": cfg_model, "n_train": int(len(train_runs)), "n_validation": int(len(val_runs)),
                       "n_test": int(len(test_runs)), "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
                       "lr": LR, "kl_anneal_epochs": KL_ANNEAL_EPOCHS, "kl_per": KL_PER, "n_mc_val": N_MC_VAL,
                       "run_tag": RUN_TAG, "smoke": SMOKE},
            "split": {k: [int(r) for r in v] for k, v in split.items()},
            "commit": commit,
            "data": {"file": os.path.basename(H5_FILE), "bytes": os.stat(H5_FILE).st_size,
                     "modified": datetime.datetime.fromtimestamp(os.stat(H5_FILE).st_mtime).isoformat(timespec="seconds")},
            "best_epoch": None, "best_val_nll": None}

    def save_progress():
        # config.json (with the current best_epoch) and loss_history.csv are rewritten at every validation
        # step, not only at the end: a killed run then keeps everything up to its last validation, and
        # cells 5-9 can be run on it with TRAIN = False
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(meta, f, indent=1)
        if history:
            with open(os.path.join(run_dir, "loss_history.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(history[0]))
                w.writeheader()
                w.writerows(history)

    save_progress()

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best = float("inf")
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        # KL annealing: at the start the KL term is large and would only push the weights back to the
        # prior before anything is learned. beta = 0 lets the mean fit first; from KL_ANNEAL_EPOCHS on
        # beta = 1 = the real ELBO.
        beta = min(1.0, epoch / KL_ANNEAL_EPOCHS) if KL_ANNEAL_EPOCHS > 0 else 1.0
        model.train()
        perm = torch.randperm(len(X_tr), device=device)
        tot_nll = tot_kl = 0.0
        for a in range(0, len(perm), BATCH_SIZE):
            b = perm[a:a + BATCH_SIZE]
            mu, sigma = model(X_tr[b])                   # ONE weight sample per step: cheap, and the
            nll = gaussian_nll(Y_tr[b], mu, sigma).mean()   # gradient is still right on average
            kl = model.kl() / n_kl
            loss = nll + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_nll += nll.item() * len(b)
            tot_kl += kl.item() * len(b)
        row = {"epoch": epoch, "beta": beta, "train_nll": tot_nll / len(perm) / (SHAPE[0] * SHAPE[1]),
               "kl_per_n": tot_kl / len(perm), "val_nll": np.nan, "val_rmse": np.nan, "seconds": time.time() - t0}

        if epoch % EVAL_EVERY == 0 or epoch in (1, EPOCHS):
            pv = mc_predict(model, X_va, N_MC_VAL)
            row["val_nll"] = nll_per_cell(Y_va, pv["mean"], pv["epi_var"] + pv["ale_var"])
            row["val_rmse"] = float(np.sqrt(np.mean((pv["mean"] - Y_va) ** 2))) * R    # kW/m3
            # only judged once beta = 1: before that the loss is not yet the real ELBO
            if beta == 1.0 and row["val_nll"] < best:
                best = row["val_nll"]
                meta["best_epoch"], meta["best_val_nll"] = epoch, best
                torch.save({"model": model.state_dict(), "meta": meta}, ckpt_file)
            print(f"epoch {epoch:4d} | beta {beta:.2f} | train NLL/cell {row['train_nll']:8.3f} | "
                  f"KL/N {row['kl_per_n']:9.2f} | val NLL/cell {row['val_nll']:8.3f} | "
                  f"val RMSE {row['val_rmse']:7.1f} kW/m3 | best epoch {meta['best_epoch']} | {row['seconds']:.0f}s")
        history.append(row)
        if not np.isnan(row["val_nll"]):
            save_progress()

    if meta["best_epoch"] is None:   # beta never reached 1 (KL_ANNEAL_EPOCHS > EPOCHS): keep the last model
        print("warning: beta never reached 1, saving the last epoch")
        meta["best_epoch"], meta["best_val_nll"] = EPOCHS, history[-1]["val_nll"]
        torch.save({"model": model.state_dict(), "meta": meta}, ckpt_file)
    save_progress()                             # final version, with best_epoch
    del X_tr, Y_tr, Y_val, X_va, Y_va
    # restore the best checkpoint, as Farzad's PTC script does, so everything below uses the selected model
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    print(f"training done in {time.time() - t0:.0f}s | best epoch {meta['best_epoch']} | val NLL/cell {best:.3f}")
model.load_state_dict(ckpt["model"])
meta = ckpt["meta"]
del Y_train


# %% 5. Loss plots
# NLL can be negative (log sigma < 0), so it is plotted on a linear axis; KL and RMSE are positive -> log.
hist_file = os.path.join(run_dir, "loss_history.csv")
if os.path.exists(hist_file):
    with open(hist_file) as f:
        H = {k: np.array([float(r[k]) for r in rows]) for rows in [list(csv.DictReader(f))] for k in rows[0]}
    ev = ~np.isnan(H["val_nll"])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(H["epoch"], H["train_nll"], label="train (1 weight sample)")
    ax[0].plot(H["epoch"][ev], H["val_nll"][ev], "o-", ms=3, label=f"val ({meta['config']['n_mc_val']} samples)")
    ax[0].set_ylabel("NLL per cell (scaled units)")
    ax[1].semilogy(H["epoch"], H["kl_per_n"])
    ax[1].set_ylabel(f"KL / N  (N = {meta['config']['kl_per']})")
    ax[2].semilogy(H["epoch"][ev], H["val_rmse"][ev], "o-", ms=3)
    ax[2].set_ylabel("val RMSE of predictive mean [kW/m3]")
    for a in ax:
        a.axvline(meta["best_epoch"], color="green", ls="--", lw=1.5, label=f"best ({meta['best_epoch']})")
        a.axvline(meta["config"]["kl_anneal_epochs"], color="gray", ls=":", lw=1, label="beta = 1")
        a.set_xlabel("epoch")
        a.grid(True, alpha=0.3)
    ax[0].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "loss_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()


# %% 6. Test metrics
# Point metrics as in bnn/metrics.py (physical units, per-run relative L2 = headline), compared with
# the mean-field baseline. New for the BNN: is the uncertainty right?
#   NLL: punishes a std that is too small (overconfident) and too large (useless).
#   coverage: fraction of FDS values inside the central p-interval of the prediction; should be ~p.
#   Measured on "active" cells only (FDS > 1% of the max): cells that never burn are trivially covered
#   and would make any model look calibrated.
def rel_l2(pred, true):
    return np.sqrt(((pred - true) ** 2).sum(axis=(1, 2, 3))) / np.sqrt((true ** 2).sum(axis=(1, 2, 3)))


def point_metrics(pred, true):
    r = rel_l2(pred, true)
    return {"rel_l2_mean": float(r.mean()), "rel_l2_max": float(r.max()),
            "rmse": float(np.sqrt(((pred - true) ** 2).mean())), "mae": float(np.abs(pred - true).mean()),
            "r2": float(1 - ((pred - true) ** 2).sum() / ((true - true.mean()) ** 2).sum())}


def spread_ratio_vs_time(pred, true, rel_eps=1e-6):
    # per t: mean over cells of the std across runs, net / FDS (ratio of means: cells that never burn
    # have std 0 and would blow up a mean of ratios). ~1 the net varies with the parameters as much
    # as FDS; << 1 collapse towards one field; NaN where FDS has no spread (t = 0).
    sp, st = pred.std(axis=0).mean(axis=(1, 2)), true.std(axis=0).mean(axis=(1, 2))
    ok = st > rel_eps * st.max()
    return np.where(ok, sp / np.where(ok, st, 1.0), np.nan)


LEVELS = np.linspace(0.05, 0.95, 19)


def coverage(true, mean, std, mask, levels=LEVELS):
    z = np.abs(true - mean)[mask] / std[mask]
    return np.array([np.mean(z <= norm.ppf(0.5 + p / 2)) for p in levels])


sec = np.arange(N_TIMES) * DT
res, curves = {}, {}
torch.manual_seed(SEED + 1)    # same MC samples whether the model was just trained or reloaded
for name, runs in (("val", val_runs), ("test", test_runs)):
    P, Y = load_runs(runs)
    n = len(runs)
    pr = mc_predict(model, make_inputs(P), N_MC_TEST)
    to_phys = lambda Z: Z.reshape(n, N_TIMES, *SHAPE) * R + v_min
    mean_p = np.clip(to_phys(pr["mean"]), 0, None)                   # HRRPUV >= 0
    draw_p = np.clip(to_phys(pr["draw"]), 0, None)
    epi_std = np.sqrt(pr["epi_var"]).reshape(n, N_TIMES, *SHAPE) * R
    ale_std = np.sqrt(pr["ale_var"]).reshape(n, N_TIMES, *SHAPE) * R
    tot_std = np.sqrt(epi_std ** 2 + ale_std ** 2)
    active = Y > 0.01 * Y.max()

    m = point_metrics(mean_p, Y)
    m["nll_scaled"] = nll_per_cell(to_scaled(Y).reshape(-1, *SHAPE), pr["mean"], pr["epi_var"] + pr["ale_var"])
    cov = coverage(Y, to_phys(pr["mean"]), tot_std, active)
    m["cov95_active"] = float(coverage(Y, to_phys(pr["mean"]), tot_std, active, [0.95])[0])
    m["cov95_all"] = float(coverage(Y, to_phys(pr["mean"]), tot_std, np.ones_like(active), [0.95])[0])
    m["epi_std_active"] = float(epi_std[active].mean())
    m["ale_std_active"] = float(ale_std[active].mean())
    base = point_metrics(np.broadcast_to(mean_field, Y.shape), Y)
    res[name], res[name + "_baseline"] = m, base
    print(f"{name:4s} BNN      " + " ".join(f"{k}={v:.4g}" for k, v in m.items()))
    print(f"{name:4s} baseline " + " ".join(f"{k}={v:.4g}" for k, v in base.items()))
    curves[name] = {"coverage": cov, "spread_mean": spread_ratio_vs_time(mean_p, Y),
                    "spread_draw": spread_ratio_vs_time(draw_p, Y),
                    "rmse_t": np.sqrt(((mean_p - Y) ** 2).mean(axis=(0, 2, 3))),
                    "rmse_t_base": np.sqrt(((mean_field - Y) ** 2).mean(axis=(0, 2, 3))),
                    "epi_t": np.array([epi_std[:, k][active[:, k]].mean() if active[:, k].any() else np.nan
                                       for k in range(N_TIMES)]),
                    "ale_t": np.array([ale_std[:, k][active[:, k]].mean() if active[:, k].any() else np.nan
                                       for k in range(N_TIMES)])}
# keep the test arrays for the plots (the loop ends with "test")
Y_te, mean_te, tot_te, P_te = Y, mean_p, tot_std, P
sum_mean_te = (pr["sum_mean"] * R + v_min * SHAPE[0] * SHAPE[1]).reshape(n, N_TIMES)
sum_std_te = (np.sqrt(pr["sum_var"]) * R).reshape(n, N_TIMES)
with open(os.path.join(out_dir, "metrics.json"), "w") as f:
    json.dump({**res, "curves": {k: {c: [None if np.isnan(x) else float(x) for x in v] for c, v in d.items()}
                                 for k, d in curves.items()}}, f, indent=1)


# %% 7. Comparison plots
def show_field(ax, field, **kw):
    # x (28 cells) horizontal, z (70 cells) vertical, flame rises upwards
    im = ax.imshow(field.T, origin="lower", extent=[0, SHAPE[0] * CELL, 0, SHAPE[1] * CELL], **kw)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    return im


# (a) per test run, like Farzad's 5 sample comparisons: rows = PLOT_TIMES_S,
#     columns = FDS | BNN mean (same colour scale) | abs error | predictive std (epistemic + aleatoric)
for i in range(min(N_PLOT_RUNS, len(test_runs))):
    fig, ax = plt.subplots(len(PLOT_TIMES_S), 4, figsize=(13, 5.3 * len(PLOT_TIMES_S)), layout="constrained")
    for j, ts in enumerate(PLOT_TIMES_S):
        k = ts // DT
        vmax = max(Y_te[i, k].max(), mean_te[i, k].max())
        im = show_field(ax[j, 0], Y_te[i, k], vmin=0, vmax=vmax)
        ax[j, 0].set_title(f"FDS t={ts} s")
        show_field(ax[j, 1], mean_te[i, k], vmin=0, vmax=vmax)
        ax[j, 1].set_title(f"BNN mean t={ts} s")
        plt.colorbar(im, ax=ax[j, :2].tolist(), label="HRRPUV [kW/m3]")
        err = np.abs(mean_te[i, k] - Y_te[i, k])
        smax = max(err.max(), tot_te[i, k].max())       # error and std on one scale: is the std the right size?
        im = show_field(ax[j, 2], err, cmap="hot", vmin=0, vmax=smax)
        ax[j, 2].set_title("|error|")
        show_field(ax[j, 3], tot_te[i, k], cmap="hot", vmin=0, vmax=smax)
        ax[j, 3].set_title("predictive std")
        plt.colorbar(im, ax=ax[j, 2:].tolist(), label="kW/m3")
    r = rel_l2(mean_te[i:i + 1], Y_te[i:i + 1])[0]
    fig.suptitle(f"test Run_{test_runs[i]} | rel L2 (all t) = {100 * r:.1f}%", fontsize=14, fontweight="bold")
    plt.savefig(os.path.join(out_dir, f"test_Run_{test_runs[i]:03d}.png"), dpi=120)
    plt.close()

# (b) curves over time and calibration
c = curves["test"]
fig, ax = plt.subplots(2, 3, figsize=(18, 9))
for i in range(min(4, len(test_runs))):
    ax[0, 0].plot(sec, Y_te[i].sum(axis=(1, 2)), "-", color=f"C{i}")
    ax[0, 0].plot(sec, sum_mean_te[i], "--", color=f"C{i}", label=f"Run_{test_runs[i]}")
    ax[0, 0].fill_between(sec, sum_mean_te[i] - 2 * sum_std_te[i], sum_mean_te[i] + 2 * sum_std_te[i],
                          color=f"C{i}", alpha=0.15)
ax[0, 0].set_title("slice sum of HRRPUV (solid FDS, dashed BNN +- 2 std)")
ax[0, 0].legend()
ax[0, 1].plot(sec, c["rmse_t"], label="BNN mean")
ax[0, 1].plot(sec, c["rmse_t_base"], label="mean-field baseline")
ax[0, 1].set_title("RMSE vs time (test) [kW/m3]")
ax[0, 1].legend()
ax[0, 2].plot(sec, c["spread_mean"], label="BNN mean")
ax[0, 2].plot(sec, c["spread_draw"], label="BNN one predictive draw")
ax[0, 2].axhline(1, color="k", ls="--", lw=1, label="FDS spread")
ax[0, 2].set_ylim(0, 3)     # the first frames after ignition have tiny FDS spread -> huge ratios
ax[0, 2].set_title("spread ratio across test runs")
ax[0, 2].legend()
ax[1, 0].plot(sec, c["epi_t"], label="epistemic")
ax[1, 0].plot(sec, c["ale_t"], label="aleatoric")
ax[1, 0].set_title("mean predictive std on active cells [kW/m3]")
ax[1, 0].legend()
ax[1, 1].plot(LEVELS, c["coverage"], "o-", label="test")
ax[1, 1].plot(LEVELS, curves["val"]["coverage"], "o-", alpha=0.6, label="val")
ax[1, 1].plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
ax[1, 1].set_xlabel("nominal coverage")
ax[1, 1].set_ylabel("observed coverage (active cells)")
ax[1, 1].set_title("calibration: below the line = overconfident")
ax[1, 1].legend()
ax[1, 2].bar(np.arange(len(test_runs)) - 0.2, 100 * rel_l2(mean_te, Y_te), 0.4, label="BNN")
ax[1, 2].bar(np.arange(len(test_runs)) + 0.2, 100 * rel_l2(np.broadcast_to(mean_field, Y_te.shape), Y_te), 0.4,
             label="baseline")
ax[1, 2].set_title("relative L2 per test run [%]")
ax[1, 2].set_xlabel("test run index")
ax[1, 2].legend()
for a in list(ax[0]) + [ax[1, 0]]:
    a.set_xlabel("t [s]")
for a in ax.flat:
    a.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "test_curves.png"), dpi=120)
plt.close()
del Y_te, mean_te, tot_te


# %% 8. UQ: 10k Sobol inputs -> moments -> weighted score
# Same method as the previous SBI thesis (Eq. 2.32-2.33) and PODI.py: push many Sobol inputs through the
# surrogate, compute mean/std/skewness/kurtosis per cell, compare with the FDS reference (all 500 runs).
# PODI conventions exactly, so the numbers are comparable:
#   scipy skew/kurtosis with the default bias=True; NaN -> 0; the mask comes from the REFERENCE mean
#   (> 1% of its max) and is applied to both fields (the old bnn_moments.py masked each field by its
#   own mean; Farzad uses bias=False and the predicted mean: not comparable).
# Two ways to use the BNN:
#   mean mode:   average of N_MC_MEAN_MODE weight samples per input = one smooth field per input,
#                what a deterministic surrogate gives; misses the flicker -> std too small.
#   sample mode: one predictive draw per input (weight sample + aleatoric noise) = a plausible
#                FDS-like outcome, flicker included. One fresh weight draw per MOMENT_CHUNK inputs
#                (one draw for all 10k would make the epistemic part a common shift with no spread).


def moments(fields, mask):
    m = {"mean": fields.mean(0), "std": fields.std(0),
         "skew": np.nan_to_num(skew(fields, axis=0)), "kurt": np.nan_to_num(kurtosis(fields, axis=0))}
    m["skew"][~mask] = 0.0
    m["kurt"][~mask] = 0.0
    return m


def weighted_score(pred, ref):
    # Eq. 2.33: weighted relative L2 error of the four moment fields, in %
    return 100 * sum(w * np.linalg.norm(pred[k] - ref[k]) / np.linalg.norm(ref[k]) for k, w in MOMENT_WEIGHTS.items())


def mse_per_moment(pred, ref):
    # Eq. 2.32
    return {k: float(np.mean((pred[k] - ref[k]) ** 2)) for k in MOMENT_WEIGHTS}


@torch.no_grad()
def surrogate_fields(t_s, mode):
    x = torch.tensor(np.concatenate([X_new, np.full((len(X_new), 1), t_s / 200.0, np.float32)], 1), device=device)
    model.eval()
    out = []
    if mode == "mean":
        for a in range(0, len(x), 2000):
            out.append(torch.stack([model(x[a:a + 2000])[0] for _ in range(N_MC_MEAN_MODE)]).mean(0))
    else:
        for a in range(0, len(x), MOMENT_CHUNK):
            mu, sig = model(x[a:a + MOMENT_CHUNK])
            out.append(mu + sig * torch.randn_like(sig))
    return np.clip(torch.cat(out).cpu().numpy() * R + v_min, 0, None)   # physical, HRRPUV >= 0


uq = {}
if COMPUTE_MOMENTS:
    import chaospy

    U = chaospy.Uniform
    # The first 500 points of the Sobol sequence ARE the 500 FDS runs (input_space_sampling.py), so draw
    # N_NEW + 500 and drop them: the surrogate is only evaluated at inputs it has never seen.
    X_new = chaospy.J(U(0, 1), U(0, 1), U(0, 1), U(0, 1), U(0, 1)).sample(N_NEW + 500, rule="sobol").T[500:]
    X_new = X_new.astype(np.float32)

    all_runs = np.arange(1, 501)
    t_idx = [ts // DT for ts in MOMENT_TIMES_S]
    _, Y_ref_all = load_runs(all_runs, t_idx)          # (500, len(times), 28, 70)

    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED + 2)
    for j, ts in enumerate(MOMENT_TIMES_S):
        Y_ref = Y_ref_all[:, j].astype(np.float64)
        mask = Y_ref.mean(0) > 0.01 * Y_ref.mean(0).max()
        ref = moments(Y_ref, mask)
        results = {"BNN mean mode": moments(surrogate_fields(ts, "mean"), mask),
                   "BNN sample mode": moments(surrogate_fields(ts, "sample"), mask)}
        if ts == 200:
            # check that this reference is the one PODI.py computed (only possible at t = 200 s)
            try:
                for k_, fname in (("mean", "mean"), ("std", "sdt")):
                    f_ = np.loadtxt(os.path.join(PODI_DIR, f"{fname}_QMC_500_samples.txt"))
                    print(f"reference check t=200 s, {k_} vs PODI_output_files: max |diff| = "
                          f"{np.abs(f_ - ref[k_]).max():.3g} (field max {np.abs(f_).max():.3g})")
                podi = {k_: np.loadtxt(os.path.join(PODI_DIR, f"{fname}_PODI_cubic_500_10000_samples.txt"))
                        for k_, fname in (("mean", "mean"), ("std", "sdt"), ("skew", "skew"), ("kurt", "kurt"))}
                podi["skew"][~mask] = 0.0
                podi["kurt"][~mask] = 0.0
                results["PODI (cubic, 10k)"] = podi
            except OSError as e:
                print("PODI files not found, PODI row skipped:", e)
        # how noisy is the 500-run reference itself? Resample the runs with replacement and score each
        # resample against the full reference; a surrogate within this range is as good as we can tell.
        boot = np.array([weighted_score(moments(Y_ref[rng.integers(0, 500, 500)], mask), ref) for _ in range(N_BOOT)])

        print(f"\nmoments at t = {ts} s  ({len(X_new)} surrogate inputs, reference = 500 FDS runs)")
        print("%-20s %12s %12s %8s %8s %9s" % ("", "MSE mean", "MSE std", "skew", "kurt", "score %"))
        uq[ts] = {"boot_mean": float(boot.mean()), "boot_std": float(boot.std())}
        for name, mm in results.items():
            e = mse_per_moment(mm, ref)
            sc = weighted_score(mm, ref)
            uq[ts][name] = {"score": float(sc), **{"mse_" + k_: v for k_, v in e.items()}}
            print("%-20s %12.1f %12.1f %8.3f %8.2f %9.2f" % (name, e["mean"], e["std"], e["skew"], e["kurt"], sc))
        print(f"reference noise floor (bootstrap): {boot.mean():.2f} % +- {boot.std():.2f}")

        # moment maps: rows mean/std/skew/kurt, columns FDS | BNN mean mode | BNN sample mode [| PODI]
        names = ["FDS (500 runs)"] + list(results)
        all_m = [ref] + list(results.values())
        fig, ax = plt.subplots(4, len(names), figsize=(3.2 * len(names), 15), layout="constrained")
        for r_, k_ in enumerate(MOMENT_WEIGHTS):
            vmin, vmax = ref[k_].min(), ref[k_].max()     # reference scale, as in Farzad's plot
            for c_, (nm, mm) in enumerate(zip(names, all_m)):
                im = show_field(ax[r_, c_], mm[k_], cmap="viridis" if r_ % 2 == 0 else "plasma", vmin=vmin, vmax=vmax)
                ax[r_, c_].set_title(f"{nm}\n{k_}", fontsize=9)
            plt.colorbar(im, ax=ax[r_, :].tolist())
        fig.suptitle(f"moments at t = {ts} s", fontweight="bold")
        plt.savefig(os.path.join(out_dir, f"moments_t{ts:03d}.png"), dpi=120)
        plt.close()
        np.savez(os.path.join(out_dir, f"moments_t{ts:03d}.npz"),
                 **{f"{nm}__{k_}": mm[k_] for nm, mm in zip(names, all_m) for k_ in MOMENT_WEIGHTS})
    with open(os.path.join(out_dir, "moments.json"), "w") as f:
        json.dump(uq, f, indent=1)
else:
    print("\nCOMPUTE_MOMENTS = False: moments skipped (cells 6-7 hold the field-prediction evaluation)")


# %% 9. Save summary and log
# One row per evaluation in bnn_surrogate_results/experiments.csv; run_id links it to its folder,
# commit = the training commit. Done last, so a logging problem never loses the results above.
cfg = meta["config"]
row = {"date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "commit": meta["commit"],
       "run_id": os.path.basename(run_dir), "smoke": cfg.get("smoke"), "n_train": cfg["n_train"],
       "n_validation": cfg["n_validation"], "n_test": cfg["n_test"], "epochs": cfg["epochs"],
       "best_epoch": meta["best_epoch"], "kl_per": cfg["kl_per"], "prior_sigma": cfg["model"]["prior_sigma"],
       "lr": cfg["lr"], "batch_size": cfg["batch_size"], "n_mc_test": N_MC_TEST,
       "n_new": len(X_new) if COMPUTE_MOMENTS else 0}
for name in ("val", "test", "test_baseline"):
    for k, v in res[name].items():
        row[f"{name}_{k}"] = round(v, 5)
for ts, d in uq.items():
    for name, v in d.items():
        if isinstance(v, dict):
            row[f"score_t{ts}_{name.split(' (')[0].replace(' ', '_')}"] = round(v["score"], 3)
    row[f"score_t{ts}_boot"] = round(d["boot_mean"], 3)
with open(os.path.join(out_dir, "summary.json"), "w") as f:
    json.dump(row, f, indent=1)

old_rows, cols = [], list(row)
if os.path.exists(CSV_FILE):
    with open(CSV_FILE, newline="") as f:
        r = csv.DictReader(f)
        old_rows = list(r)
        cols = (r.fieldnames or []) + [k for k in row if k not in (r.fieldnames or [])]
with open(CSV_FILE, "w", newline="") as f:       # rewritten with the union of columns: old rows keep their values
    w = csv.DictWriter(f, fieldnames=cols, restval="")
    w.writeheader()
    w.writerows(old_rows + [row])
print("\nlogged to", CSV_FILE)
print("done. results in", run_dir)
# %% EOF
