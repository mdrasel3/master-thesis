# Training `bnn_surrogate.py` on the GPU laptop

How to train the Bayesian surrogate on the second laptop (GPU, more RAM) and bring the results back.
The script needs no changes for this:

- `device = cuda if torch.cuda.is_available() else cpu` (cell 0) picks the GPU by itself;
- all paths are built from the script's own folder, so it does not matter where the repo lives;
- checkpoints are loaded with `map_location=device`, so a model trained on the GPU can be evaluated
  on the CPU laptop and the other way round.

Why move: on the CPU laptop one epoch takes ~37 s (300 epochs ≈ 3 h), and the first full run
(`2026-12-02_2217_n400_pairs`) was killed at epoch 185 by low system memory.

---

## 1. What you need on the GPU laptop

| what | where | how to get it |
|---|---|---|
| the repo, branch `bnn-surrogate` | anywhere, e.g. `...\Master_THESIS\Code` | step 2 |
| `hrrpuv_data_500_runs_float32.h5` (396 MB) | directly in `Code/` | git-ignored. Probably already there from the deterministic `bnn/train.py` runs (same file). Otherwise copy it by USB stick / cloud drive. |
| Python env with CUDA torch | your existing venv from the deterministic runs | step 3 checks it |
| `bnn/split.json` | `Code/bnn/` | comes with git |
| `PODI_output_files/` | `Code/` | only needed with `COMPUTE_MOMENTS = True` (git-ignored, copy it then) |

Check the data file is the same as on the CPU laptop (optional, but cheap):

```powershell
(Get-Item .\hrrpuv_data_500_runs_float32.h5).Length     # must be 396139296
```

## 2. Get the current code

The code is on the GitHub branch **`bnn-surrogate`**. It holds the CPU laptop's `dev`, which was not
pushed to `dev` because GitHub's `dev` has the 2026-11-20 deletions of `PODI.py` and
`input_space_samples_500.h5` that are not merged yet.

In `Code/` (the git repo that contains `bnn_surrogate.py`):

```powershell
git status                       # should be clean; commit or stash local changes first
git fetch origin
git checkout bnn-surrogate       # creates the local branch from origin/bnn-surrogate
git pull origin bnn-surrogate    # later updates
git log --oneline -3             # the top commit must be the same as on the CPU laptop
```

No repo there yet? Run `git clone https://github.com/mdrasel3/master-thesis.git`, then
`git checkout bnn-surrogate`.

## 3. Check the environment

Activate the venv you used for the deterministic network, then:

```powershell
python -c "import torch, numpy, scipy, h5py, matplotlib; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', '| numpy', numpy.__version__, '| scipy', scipy.__version__)"
```

- `cuda True` and the GPU name must appear. If it says `False`, the CPU build of torch is active
  (wrong venv?).
- `bnn/` does not import **scipy**, so it may be missing: `pip install scipy`.
- Keep `numpy` at 1.26.x (`pip install numpy==1.26.4`) if you also want moments: chaospy breaks with numpy 2.
  `chaospy==4.3.21 numpoly==1.2.12` are only needed for `COMPUTE_MOMENTS = True`.

## 4. Smoke test (1 minute)

The settings are constants at the top of `bnn_surrogate.py` (cell 0). For the test:

```python
SMOKE = True
TRAIN = True
```

Run it **from a terminal**, not from the VS Code interactive window. When it runs as a script it can
copy itself into the run folder, which keeps the exact code of every run:

```powershell
cd <path>\Code
$env:MPLBACKEND = "Agg"          # plots go to files, no windows
python -u bnn_surrogate.py
```

Check in the output header:

```
commit <hash> | device cuda | SMOKE True | TRAIN True
```

`device cpu` means torch does not see the GPU (go back to step 3). The run creates
`bnn_surrogate_results/runs/<date>_<time>_n10_smoke/`; you can delete it afterwards.

## 5. Full run

Change in cell 0:

```python
SMOKE = False
TRAIN = True
EPOCHS = 150          # why: the CPU run stopped improving after ~epoch 125 (val NLL flat at -5.40 ... -5.42)
KL_PER = "pairs"      # first run; "runs" is the second (section 8)
RUN_TAG = "gpu_pairs" # goes into the folder name
```

Keep everything else as it is, in particular `BATCH_SIZE = 256`, `LR`, `SIZES`, `KL_ANNEAL_EPOCHS = 100`
and `SEED`. Why: then the only difference from the CPU runs is the hardware, and the results stay
comparable. (A larger batch would use the GPU better but changes the optimisation; try that only as a
separate, tagged run.)

Start it the same way as the smoke test (`python -u bnn_surrogate.py`). Then:

- **Time per epoch:** the epoch-1 line prints the elapsed seconds. Multiply by 150 for the total.
  The CPU needs ~37 s/epoch.
- **Watch progress** from a second terminal (the log is written line by line):
  ```powershell
  Get-Content .\bnn_surrogate_results\runs\<folder>\train.log -Wait -Tail 5
  nvidia-smi              # GPU busy? memory used?
  ```
  The training data on the GPU is ~0.3 GB (40,400 fields), so any GPU with ≥ 2 GB is enough.
- **Do not let the laptop sleep:** keep it plugged in, and in Windows *Settings → System → Power* set
  "sleep" to *Never* while it runs. Sleep pauses or kills the run.
- Changing the settings in `bnn_surrogate.py` makes the git tree dirty, so the run records
  `<hash>-dirty`. That is fine: the run folder holds a copy of the exact script that ran.

What to look for in the log: `best epoch` should keep moving until roughly epoch 110–140, and
`val RMSE` should settle around 460–470 kW/m³ (CPU run: 463.9 at the best epoch).

When it finishes, the script goes on by itself: test evaluation, figures in `<folder>/eval/`, a row
in `bnn_surrogate_results/experiments.csv`.

## 6. If the run is killed

What is on disk at any time:

- `train.log`, complete up to the last printed line;
- `loss_history.csv` and `config.json`, as of the last validation step (every 5 epochs);
- `best_model.pt`, the best model so far (only saved once β = 1, i.e. after epoch 100).

To evaluate the best checkpoint without retraining:

```python
TRAIN = False
RUN = "<folder name>"      # e.g. "2026-12-04_1015_n400_gpu_pairs"
```

and run the script again. This runs cells 5–9 (loss plot, test metrics, figures, CSV row) on the
saved model. It takes a few minutes. Before epoch 100 there is no checkpoint yet, so the run has to
be restarted.

## 7. Bring the results back to the CPU laptop

Copy the whole run folder (the checkpoint is ~16 MB):

```
GPU laptop:  Code\bnn_surrogate_results\runs\<folder>\
CPU laptop:  Code\bnn_surrogate_results\runs\<folder>\
```

`bnn_surrogate_results/` is git-ignored, so use USB stick or cloud drive, not git.

- The other laptop's `experiments.csv` row does not come along. To get the row here, run the
  evaluation on the CPU laptop with `TRAIN = False`, `RUN = "<folder>"`. It overwrites `<folder>/eval/`
  with the CPU evaluation.
- `latest.txt` is not updated by copying, so always name the folder in `RUN`.
- The evaluation draws random weight samples. CUDA and CPU use different random number generators, so
  evaluating the same checkpoint on the two machines gives slightly different numbers (about the 3rd
  digit). This is Monte Carlo noise, not a different model. **For the thesis tables, evaluate every run
  on the same machine.**

## 8. Suggested runs

1. `KL_PER = "pairs"`, `EPOCHS = 150`, `RUN_TAG = "gpu_pairs"`: repeats the killed CPU run, to the end.
2. `KL_PER = "runs"`, `EPOCHS = 150`, `RUN_TAG = "gpu_runs"`: 101× stronger prior (KL divided by
   400 runs instead of 40,400 pairs). Why: the 101 frames of one run are strongly correlated, so
   "pairs" may give too little epistemic uncertainty. Compare `epi_std_active`, `cov95_active` and
   `nll_scaled` between the two.

Compare them in `experiments.csv` and in `<folder>/eval/` (test figures, `metrics.json`). The
reference numbers are:

| model | test rel-L2 | test RMSE (kW/m³) | cov95_active |
|---|---|---|---|
| mean-field baseline | 0.713 | 527 | – |
| deterministic decoders | 0.652–0.660 | 491–498 | – |
| BNN pilot (30 epochs, CPU) | 0.6415 | 485 | 0.898 |
