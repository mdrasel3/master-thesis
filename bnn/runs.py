import os
import sys
import json
import datetime
import subprocess
import numpy as np
import torch
from data import here, results_dir, h5_file, split_file, git_version
from model import Decoder

# Every training run gets its own folder results/runs/<date>_<time>_n<n_train>[_<tag>]/ that is
# never overwritten. The checkpoint stores everything needed to use it (scaling, split, settings,
# commit), so evaluate.py / noise_check.py never take these from the *current* code, and
# their outputs go into <run>/eval/, next to the model they belong to.
runs_dir = os.path.join(results_dir, "runs")
latest_file = os.path.join(results_dir, "latest.txt")   # name of the newest run (no symlinks on Windows)


class Tee:
    # print to the console and to <run>/train.log at the same time
    def __init__(self, path):
        self.file = open(path, "a", encoding="utf-8")
        self.console = sys.stdout

    def write(self, s):
        self.console.write(s)
        self.file.write(s)

    def flush(self):
        self.console.flush()
        self.file.flush()


def data_info():
    # cheap fingerprint of the data file: if it is rebuilt, size or date changes
    st = os.stat(h5_file)
    return {"file": os.path.basename(h5_file), "bytes": st.st_size,
            "modified": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")}


def new_run(n_train, tag=""):
    """Create the run folder, save code.patch if the code is uncommitted, point latest.txt at it,
    and copy all further printing into train.log. Returns (run_dir, commit)."""
    base = datetime.datetime.now().strftime("%Y-%m-%d_%H%M") + f"_n{n_train}" + (f"_{tag}" if tag else "")
    run_dir, k = os.path.join(runs_dir, base), 2
    while os.path.exists(run_dir):            # two runs in the same minute
        run_dir, k = os.path.join(runs_dir, f"{base}_{k}"), k + 1
    os.makedirs(run_dir)
    commit = git_version()
    if commit.endswith("-dirty"):
        # commit hash + this patch = the exact code that produced the run
        diff = subprocess.run(["git", "diff", "HEAD"], cwd=here, capture_output=True,
                              text=True, encoding="utf-8", errors="replace").stdout
        with open(os.path.join(run_dir, "code.patch"), "w", encoding="utf-8") as f:
            f.write(diff)
    with open(latest_file, "w") as f:
        f.write(os.path.basename(run_dir))
    sys.stdout = Tee(os.path.join(run_dir, "train.log"))
    print("run folder", run_dir, "| commit", commit)
    return run_dir, commit


def write_config(run_dir, meta):
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(meta, f, indent=1)


def resolve_run(name="latest"):
    """'latest', a folder name in results/runs/, or a path -> absolute run folder."""
    if name == "latest":
        if not os.path.exists(latest_file):
            raise FileNotFoundError("no results/latest.txt yet: run train.py first, or set run = '<folder name>'")
        with open(latest_file) as f:
            name = f.read().strip()
    for cand in (os.path.join(runs_dir, name), name):
        if os.path.isfile(os.path.join(cand, "best_model.pt")):
            return os.path.abspath(cand)
    available = sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []
    raise FileNotFoundError(f"run {name!r} not found (needs best_model.pt). Available in results/runs/: {available}")


def eval_dir(run_dir):
    d = os.path.join(run_dir, "eval")
    os.makedirs(d, exist_ok=True)
    return d


def legacy_meta(ck):
    # checkpoints from before run folders: settings at the top level, scaling as a bare "s"
    s = ck["s"]
    if isinstance(s, (tuple, list)):
        scaling = {"method": "minmax", "v_min": float(s[0]), "v_max": float(s[1])}
    else:
        scaling = {"method": "log1p", "s": float(s)}
    split = {k: [int(r) for r in ck[k]] for k in ("train", "validation", "test")}
    config = {k: ck.get(k) for k in ("n_train", "seed", "epochs", "lr", "batch_size")}
    config.update(n_validation=len(split["validation"]), n_test=len(split["test"]),
                  sizes=ck.get("sizes") or {},
                  loss="mse_scaled" if scaling["method"] == "log1p" else "unknown")
    return {"format": 1, "scaling": scaling, "config": config, "split": split,
            "commit": "unknown", "best_epoch": ck.get("best_epoch")}


def load_run(run_dir, device="cpu"):
    """Load <run_dir>/best_model.pt -> (model, meta). Old checkpoints get a meta built from their
    top-level keys; the training commit then comes from config.json if the folder has one."""
    ck = torch.load(os.path.join(run_dir, "best_model.pt"), map_location=device, weights_only=False)
    if "meta" in ck:
        meta = ck["meta"]
    else:
        meta = legacy_meta(ck)
        cfg_file = os.path.join(run_dir, "config.json")
        if os.path.exists(cfg_file):
            with open(cfg_file) as f:
                meta["commit"] = json.load(f).get("commit", "unknown")
    model = Decoder(**meta["config"].get("sizes", {})).to(device)
    model.load_state_dict(ck["model"])
    return model, meta


def check_split(meta):
    """Warn only if the checkpoint's runs are not the first entries of split.json's lists.
    A smaller n_test (smoke tests) is fine: those are still the same fixed runs."""
    with open(split_file) as f:
        s = json.load(f)
    ok = True
    for key, pool in (("train", "train_pool"), ("validation", "validation"), ("test", "test")):
        runs = list(meta["split"][key])
        if runs != s[pool][:len(runs)]:
            print(f"warning: the {key} runs of this checkpoint are not the first {len(runs)} of split.json['{pool}']")
            ok = False
    return ok


def split_arrays(meta):
    return tuple(np.array(meta["split"][k]) for k in ("train", "validation", "test"))
