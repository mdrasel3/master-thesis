# Master Thesis: Surrogate Modeling of Fire Dynamics

This repository contains the data-processing and surrogate-modeling code used in a master's thesis on PMMA fire simulations. The workflow generates sampled material-property inputs, converts FDS HRRPUV slice data into HDF5 format, summarizes the simulation data, trains a neural-field decoder in PyTorch, and evaluates it against a baseline predictor.

The current implementation represents each 28 x 70 simulation slice as a function of five scaled PMMA material parameters and normalized simulation time.

## Method Overview

1. Use Latin/Sobol-style input-space sampling for five PMMA properties.
2. Convert the sampled FDS run data into a consolidated HDF5 dataset.
3. Inspect and summarize the resulting HRRPUV fields.
4. Train a convolutional decoder with one 28 x 70 field output for each input parameter/time pair.
5. Evaluate predictions on validation and test runs and compare them with a mean-field baseline.

## Repository Structure

```text
.
├── bnn/
│   ├── baseline.py       # Mean-field baseline metrics
│   ├── data.py           # Data loading, scaling, and train/validation/test splits
│   ├── data_summary.py   # Data summaries and plots
│   ├── evaluate.py       # Model evaluation and result plots
│   ├── metrics.py        # Relative L2, RMSE, MAE, R-squared, and time metrics
│   ├── model.py          # PyTorch decoder architecture
│   └── train.py          # Training loop and checkpoint generation
├── convert_all_timesteps_to_hdf5.py
├── convert_single_timestep_to_hdf5.py
├── input_space_sampling.py
├── simulation_data_inspect.py
└── data_checksum.txt
```

## Input Parameters

The parameter-generation script uses:

| Parameter | Physical meaning | Distribution range | Unit |
| --- | --- | --- | --- |
| `E` | Activation Energy | 90%-110% of 164,000 | kJ/mol |
| `mma_com` | Heat of combustion | 90%-110% of 25,610 | kJ/kg |
| `mma_radf` | Radiative fraction | 90%-110% of 0.33 | - |
| `cp` | Hpecific heat scaling | 90%-110% of 1.0 | - |
| `em` | Emissivity | 90%-100% of 0.96 | - |

The distributions are sampled with a five-dimensional Sobol sequence, producing `input_space_sobol_samples_500.h5`.

## Requirements

- Python 3.10 or newer
- NumPy
- Chaospy
- h5py
- PyTorch
- Matplotlib

You can install the primary Python dependencies with:

```bash
python -m pip install numpy chaospy h5py torch matplotlib
```

## Expected Data Layout

Large raw datasets and HDF5 files are excluded by `.gitignore`. Place the simulation data locally before running the scripts.

The consolidated HDF5 file is expected at:

```text
hrrpuv_data_500_runs_float32.h5
```

Its expected structure is:

```text
Parameter/
  DOE                 # 500 x 5 parameter matrix
  DOE.names           # Dataset attribute containing parameter names
slices/
  HRRPUV_PBY=0.04/
    Run_1 ... Run_500 # Arrays with shape (101, 28, 70)
```

For the Numpy conversion scripts, raw slice files are expected in folders such as:

```text
data_raw/data_npy_HRRPUV_slice_PBY=0.04/
  Run_1/
    Run_1_HRRPUV_slice_PBY=0.04_0.npy
    Run_1_HRRPUV_slice_PBY=0.04_2.npy
    ...
  Run_2/
    ...
```

## Usage

### 1. Generate Sobol input samples

```bash
python input_space_sampling.py
```

This creates `input_space_sobol_samples_500.h5`.

### 2. Convert simulation slices to HDF5

```bash
python convert_all_timesteps_to_hdf5.py
```

This creates `hrrpuv_data_500_runs_float32.h5` by combining timesteps from 0 to 200 seconds at 2-second intervals. The script requires 500 matching runs and a complete set of expected Numpy files.

For a fixed-timestep conversion workflow, use `convert_single_timestep_to_hdf5.py` and set the timestep variable before running it.

### 3. Inspect individual simulation fields

```bash
python simulation_data_inspect.py
```

This loads raw `.npy` slices, prints basic statistics, and generates heatmaps.

### 4. Summarize the dataset

Run from the repository root:

```bash
python bnn/data_summary.py
```

The script writes `bnn/results/data_summary.png`.

### 5. Train the surrogate model

```bash
cd bnn
python train.py
```

The training script:

- Uses 128 runs: 102 for training, 13 for validation, and 13 for testing.
- Uses time in 101 steps from 0 to 200 seconds.
- Trains a dense/transpose-convolution decoder.
- Uses log scaling of positive HRRPUV values.
- Saves the best validation checkpoint and loss history under `bnn/results/`.

The checkpoint is written to `bnn/results/best_model.pt`.

### 6. Run the baseline and evaluate

```bash
cd bnn
python baseline.py
python evaluate.py
```

Baseline metrics are saved to `bnn/results/baseline_metrics.json`. Model evaluation writes `eval_metrics.json`, `eval_curves.png`, and `eval_fields.png`.

## Output Files

`bnn/results/` is generated locally and ignored by Git. Typical outputs include:

- `best_model.pt`
- `loss_history.npy`
- `baseline_metrics.json`
- `eval_metrics.json`
- `eval_curves.png`
- `eval_fields.png`
- `data_summary.png`

## Notes

- Run scripts from the repository root unless a command explicitly changes to `bnn/`.
- The model uses the first 128 runs by default in `bnn/data.py`, even though the consolidated dataset may contain 500 runs.
- GPU acceleration is used automatically when CUDA is available.
- Update paths and run counts in the scripts if the local simulation dataset differs from the 500-run layout.
