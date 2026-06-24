# ORBIT2 — Deep-Learning Downscaling of GEFS Forecasts over Rwanda

ORBIT2 is an end-to-end pipeline that **downscales coarse global weather forecasts into high-resolution local forecasts** using a deep learning model. It learns the statistical relationship between low-resolution **GEFS** (~50 km) forecasts and high-resolution **WRF** (2 km) reanalysis over Rwanda, and then applies that mapping operationally to fresh GEFS data.

The repository covers the three stages of the workflow:

1. **Training** — learn the GEFS → WRF mapping with a Residual-Slim Vision Transformer (*Reslim*).
2. **Inference** — download operational/archive GEFS, regrid it to the 2 km Rwanda domain, and run the trained model to produce downscaled forecasts.
3. **Validation** — score both the raw GEFS forecasts and the ORBIT2 downscaled forecasts against MADIS surface observations with the [MET](https://dtcenter.org/community-code/model-evaluation-tools-met) verification package.

---

## Table of Contents

- [Pipeline Overview](#pipeline-overview)
- [Repository Layout](#repository-layout)
- [The ORBIT2 Model](#the-orbit2-model)
- [Domain & Data](#domain--data)
- [Requirements](#requirements)
- [1. Training](#1-training)
- [2. Inference](#2-inference)
- [3. Validation](#3-validation)
- [Configuration Reference](#configuration-reference)
- [Notes & Tips](#notes--tips)

---

## Pipeline Overview

```
                      ┌──────────────────────────────────────────────┐
                      │                  TRAINING                    │
   GEFS 0.5°       ──►│  WeatherDataset → Normalizer → Reslim ViT    │──► best.pt
   WRF 2 km        ──►│  (MSE + gradient-penalty loss, Accelerate)   │    normalizer.pkl
   DEM (Static)    ──►│                                              │
                      └──────────────────────────────────────────────┘
                                          │
                                          ▼
                      ┌──────────────────────────────────────────────┐
                      │                 INFERENCE                    │
   GEFS archive ─────►│  download → crop → remap to 2 km grid → zarr │
   (AWS S3)           │  → InferencePipeline (best.pt) → downscaled  │──► GEFS_f###.nc
                      │   NetCDF on the Rwanda Lambert grid          │    (2km)
                      └──────────────────────────────────────────────┘
                                          │
                                          ▼
                      ┌──────────────────────────────────────────────┐
                      │                 VALIDATION                   │
   MADIS METAR ──────►│  MET point_stat: GEFS vs obs  &              │──► combine_all.txt
   observations       │              ORBIT2 vs obs   (MAE, PODY…)    │    (per fcst hour)
                      └──────────────────────────────────────────────┘
```

---

## Repository Layout

```
ORBIT2_CODE/
├── environment.yml                    # Conda env "hyperlocal" (Python + geo binaries)
├── requirements.txt                   # Pip-only Python deps
├── training/                          # Stage 1 — model training
│   ├── orbit.sh                       # Launch multi-GPU training (conda + accelerate)
│   ├── ORBIT.md                       # Development / change notes
│   └── Orbit/
│       ├── main.py                    # Entry point: builds Config and runs Trainer
│       ├── config.py                  # Dataclasses: Data / Model / Training config
│       ├── data_preprocessing.py      # WeatherDataset, dataloaders, normalization stats
│       ├── model_architecture.py      # Reslim ViT + DownscalingModel (+ loss)
│       ├── normalization_utils.py     # Z-score Normalizer (fit/transform/save/load)
│       ├── training.py                # Trainer: loop, checkpoints, metrics, plots
│       ├── visualize_pipeline.py      # Draws a schematic of the pipeline
│       └── README.md                  # Original training quick-start notes
│
├── inference/                         # Stage 2 — operational downscaling
│   ├── STEP1_Prepare_GEFS_Archive.sh       # Driver loop over forecast cycles
│   ├── STEP1_Download_GEFS_Data_Archive.sh # Download GEFS from NOAA S3 + crop domain
│   ├── STEP2_Process_GEFS_Input_Archive.sh # Select vars, remap to target grid, → zarr
│   ├── convert_grib_to_zarr.py             # GRIB2 → Zarr conversion helper
│   ├── target_grid.txt                     # CDO grid description (2 km Lambert Conformal)
│   └── Rwanda/
│       ├── inference_GEFS.py               # Run inference for one cycle
│       ├── inference_pipeline_GEFS.py      # InferencePipeline class (load/predict/save)
│       ├── Inference_Batch_Mode_GEFS.sh    # Loop inference + post-processing over cycles
│       ├── post_processing_GEFS.sh         # Stamp valid time, rename to GEFS_f###.nc
│       ├── config.py / model_architecture.py / normalization_utils.py  # (mirror training)
│       ├── target_grid.txt
│       └── Predictors/DEM_d03.grib2        # Static predictor (elevation)
│
└── validation/                        # Stage 3 — forecast verification
    ├── MADIS/
    │   ├── download_MADIS.sh           # Download METAR NetCDF from MADIS archive
    │   ├── process_MADIS.sh            # madis2nc → MET-readable point obs
    │   ├── Madis2NcConfig_default
    │   └── da_advance_time.exe
    └── MET/
        ├── MASTER_SCRIPT_pointstat.sh        # Driver loop over cycles
        ├── Complete_Met_Run_pointstat.sh     # Verify GEFS *and* ORBIT2 per cycle
        ├── GEFS/met_run_pointstat.sh         # point_stat for raw GEFS
        └── NEURALIO_MODEL/met_run_pointstat.sh  # point_stat for ORBIT2 output
```

---

## The ORBIT2 Model

ORBIT2 uses **Reslim** (*Residual Slim Vision Transformer*), a tile-based ViT designed to super-resolve large 2-D meteorological fields while preserving spatial structure. See `training/Orbit/model_architecture.py`.

**Components**

- **Patch-embedding ViT backbone** — overlapping `TILES` split the full field into `256×256` tiles (16 px overlap) so attention scales to the large Rwanda grid. Each tile is patch-embedded (`patch_size = 8`), passed through `num_layers` transformer blocks with `num_heads` attention heads, decoded back to pixels, and the tiles are blended back together (overlap-averaged).
- **Residual convolutional path** — a parallel `ResidualConvPath` adds a learned residual so the network refines, rather than replaces, the upsampled input.
- **Adaptive spatial compression** — `AdaptiveSpatialCompression` computes a gradient-magnitude density map (hook for quad-tree compression; currently pass-through).
- **Loss** — `MSE + λ · gradient-penalty`. The gradient penalty matches spatial derivatives of prediction and target to enforce spatially consistent, non-blurry fields (`gradient_penalty_weight = 0.1`).

**Inputs / outputs**

- **Input channels:** GEFS + static predictors (DEM) + optional dynamic predictors (temperature/RH at 18 pressure levels, total cloud cover) when `USE_DYNAMIC_PREDICTORS = True`.
- **Output:** a single-channel field on the 2 km Rwanda grid.

> **Default configuration** runs **without** dynamic/pressure-level predictors — only GEFS + DEM are used (`USE_DYNAMIC_PREDICTORS = False` in training, `USE_PRESSURE_LEVELS = False` in inference). This was found to give the best results because of the resolution mismatch between GEFS pressure-level fields and the 2 km target.

---

## Domain & Data

| | |
|---|---|
| **Region** | Rwanda (and surrounding box: lat −6.7…2.7, lon 24.6…34.4) |
| **Target grid** | 543 × 522, 2 km spacing, Lambert Conformal Conic (central meridian 29.5°E, origin −2.0°) — see `target_grid.txt` |
| **Predictor (low-res)** | GEFS `gec00` control member, 0.5° (`pgrb2a.0p50`) |
| **Target (high-res)** | WRF `WRFPRS_d03` 2 km |
| **Static predictor** | DEM (`Predictors/DEM_d03.grib2`) |
| **Observations** | MADIS METAR surface stations (for validation) |

Training expects GEFS and WRF stored as **Zarr** stores, one per cycle/forecast hour:

```
<gfs_base_path>/<YYYYMMDD12>/control_member/gefs.0p50.<YYYYMMDD12>.f<FFF>.zarr
<wrf_base_path>/<YYYYMMDD12>/WRFPRS_d03.<FH>.zarr
```

---

## Requirements

The shell scripts activate a conda env named **`hyperlocal`** (`conda activate hyperlocal`).
Two manifests reconstruct it:

| File | Use it for |
|---|---|
| [`environment.yml`](environment.yml) | **Recommended.** Full from-scratch rebuild of `hyperlocal` — Python packages **and** the geospatial binaries the pipeline shells out to (`cdo`, `gdalwarp`, ecCodes). |
| [`requirements.txt`](requirements.txt) | Pip-only Python deps, for installing into an existing venv/conda env. |

```bash
# Recommended: rebuild the full hyperlocal environment
conda env create -f environment.yml
conda activate hyperlocal

# Alternative: pip-only into an existing environment
pip install -r requirements.txt
```

A **CUDA-capable GPU** is required for training (`main.py` raises if CUDA is unavailable).
On Linux + NVIDIA, `pip install torch` pulls a CUDA build by default; for a specific
CUDA version install it explicitly, e.g.
`pip install torch --index-url https://download.pytorch.org/whl/cu121`.

**Python packages** (see the manifests for pinned versions): `torch`, `accelerate`,
`einops`, `numpy`, `matplotlib`, `tqdm`, `xarray`, `dask`, `zarr`, `netCDF4`,
`cftime`, `cfgrib`, `cartopy`.

**External command-line tools** used by the shell pipeline. The first three are
included in `environment.yml`; **MET** must be installed separately.

- [`cdo`](https://code.mpimet.mpg.de/projects/cdo) — cropping, variable selection, regridding, time stamping *(conda-forge: `cdo`)*
- [`gdalwarp`](https://gdal.org/) (GDAL) — reprojection to EPSG:4326 *(conda-forge: `gdal`)*
- `wget` — downloading GEFS / MADIS archives
- `ksh` — runs `post_processing_GEFS.sh`
- [MET](https://dtcenter.org/community-code/model-evaluation-tools-met) — provides `point_stat`, `stat_analysis`, and `madis2nc` (used for validation; also installable via conda-forge `met`)

> Most shell scripts use **relative paths from the repository root** (e.g. `./inference`, `./validation`). Run them from the `ORBIT2/` directory, or adjust the paths inside.

---

## 1. Training

Configure your data paths and hyper-parameters in **`training/Orbit/config.py`**:

```python
@dataclass
class DataConfig:
    gfs_base_path: str = "./DATA/GEFS_LowRes"   # GEFS Zarr stores
    wrf_base_path: str = "./DATA/WRF_HighRes"   # WRF Zarr stores
    static_predictors_path: str = "./DATA/Predictors"
    start_date / end_date            # training period (default 2017–2020)
    val_start_date / val_end_date    # validation period (default 2021)
    USE_DYNAMIC_PREDICTORS = False   # pressure-level predictors off by default
```

Run training:

```bash
# Single GPU
python Orbit/main.py
#   or
accelerate launch Orbit/main.py

# Multi-GPU (e.g. 4 GPUs)
accelerate launch --num_processes=4 Orbit/main.py

# Convenience launcher (conda env + NCCL/debug env vars, runs Orbit/main.py)
bash training/orbit.sh
```

**Outputs** (under `./RESULTS/ORBIT2/`):

- `checkpoints/best.pt`, `checkpoints/latest.pt` — model + optimizer + scheduler state
- `checkpoints/normalizer.pkl` — z-score statistics (**required at inference time**)
- `logs/metrics_epoch###.json` — per-epoch RMSE, MAE, bias, correlation
- `logs/visualizations/*.png` — prediction vs. target panels and loss/LR history

Training resumes automatically from `latest.pt` when `RESUME_FROM_CHECKPOINT = True`; set it to `False` in `config.py` to start fresh.

---

## 2. Inference

Inference is a two-step process: **prepare the GEFS input**, then **run the model**.

### Step A — Download & prepare GEFS input

`STEP1_Prepare_GEFS_Archive.sh` loops over a date range and, for each cycle, calls:

1. `STEP1_Download_GEFS_Data_Archive.sh` — downloads the GEFS control member from the [NOAA GEFS S3 bucket](https://noaa-gefs-pds.s3.amazonaws.com/) for forecast hours `0…168` (3-h steps) and crops to the Rwanda box.
2. `STEP2_Process_GEFS_Input_Archive.sh` — **remaps to the 2 km target grid** (`cdo remapnn`), and converts the result to Zarr (`convert_grib_to_zarr.py`).

```bash
# Edit the START_DATE / FINAL_DATE range inside the script first
bash inference/STEP1_Prepare_GEFS_Archive.sh
```

This produces model-ready inputs at:
```
./DATA/GEFS/Rwanda/<HH>/<YYYYMMDD>/control_member/MODEL_INPUT/GEFS_f<FFF>.grib2.zarr
```

### Step B — Run the ORBIT2 model

`inference_GEFS.py` loads `best.pt` + `normalizer.pkl`, builds the input tensor for every forecast hour, runs the model, and writes downscaled NetCDF on the Rwanda Lambert Conformal grid. `Inference_Batch_Mode_GEFS.sh` loops over cycles and chains the post-processing step.

```bash
# Edit FIRST_CYCLE / LAST_CYCLE inside the script, then:
bash inference/Rwanda/Inference_Batch_Mode_GEFS.sh
```

Internally per cycle it runs:

```bash
python inference_GEFS.py 00 <YYYYMMDD>          # 00 = init hour, YYYYMMDD = init date
ksh    post_processing_GEFS.sh 00 <YYYYMMDD>    # set valid-time metadata, rename to GEFS_f###.nc
```

A standalone CLI is also available in `inference_pipeline_GEFS.py`:

```bash
python inference_pipeline_GEFS.py \
  --model_checkpoint  ../training/RESULTS/ORBIT2/checkpoints/best.pt \
  --normalizer        ../training/RESULTS/ORBIT2/checkpoints/normalizer.pkl \
  --gefs_path         <.../MODEL_INPUT> \
  --output_dir        <output_dir> \
  --forecast_hours 12 15 18 \
  --no_pressure_levels        # surface + static only (recommended)
```

**Outputs** (under `./DATA/DOWNSCALED/GEFS/Rwanda/<HH>/<YYYYMMDD>/control_member/ORBIT2/`):
- `GEFS_f<FFF>.nc` — downscaled forecasts, CF-compliant, with valid-time stamp.

---

## 3. Validation

Forecasts are verified against **MADIS METAR** surface observations using **MET `point_stat`**, comparing both the raw GEFS forecast and the ORBIT2 downscaled forecast to the same observations.

### Step A — Get & process observations

```bash
# Download METAR NetCDF from the MADIS archive (YYYYMMDDHH start/end)
bash validation/MADIS/download_MADIS.sh 2023050100 2023050323

# Convert to MET point-observation format
bash validation/MADIS/process_MADIS.sh  2023050100 2023050323
```

### Step B — Run point-stat verification

```bash
# Edit FIRST_CYCLE / LAST_CYCLE inside the master script, then:
bash validation/MET/MASTER_SCRIPT_pointstat.sh
```

For each cycle this runs `Complete_Met_Run_pointstat.sh`, which calls `point_stat` for:

- **GEFS** — `validation/MET/GEFS/met_run_pointstat.sh`
- **ORBIT2** — `validation/MET/NEURALIO_MODEL/met_run_pointstat.sh`

and then uses `stat_analysis` to filter out the key scores per forecast lead time.

**Outputs** (under `./validation/OUTPUT_MET/pointstat/.../stat/`):
- `combine_all.txt` — continuous statistics (e.g. **MAE** from the `CNT` line type)
- `combine_all_cts.txt` — categorical statistics (e.g. **PODY** from the `CTS` line type)

Comparing the GEFS and ORBIT2 score files quantifies the skill added by downscaling.

---

## Configuration Reference

Key parameters (defaults shown) in `config.py`:

| Parameter | Default | Meaning |
|---|---|---|
| `embed_dim` | 64 | Transformer embedding dimension |
| `num_heads` | 4 | Attention heads |
| `num_layers` | 4 | Transformer blocks |
| `patch_size` | 8 | ViT patch size (tile_size must be divisible by it) |
| `tile_size` / `tile_overlap` | 256 / 16 | Tiling of the full field |
| `batch_size` | 4 | Per-GPU batch size |
| `learning_rate` | 1e-4 | AdamW learning rate |
| `epochs` | 250 | Total epochs (cosine schedule) |
| `use_amp` | True | Mixed-precision (fp16) |
| `mse_weight` / `gradient_penalty_weight` | 1.0 / 0.1 | Loss term weights |
| `USE_DYNAMIC_PREDICTORS` | False | Use WRF/GEFS pressure-level + cloud predictors |
| `forecast_hours` | 12…36 (train) | Lead times used per cycle |
| `input_shape` | (522, 543) | Target field height × width |

**For limited GPU memory:** reduce `batch_size` to 1–2, shrink the model (`embed_dim = 256, num_layers = 2`), use smaller tiles (`tile_size = 128`), and/or enable gradient accumulation via `accelerate`.

---

## Notes & Tips

- **Keep `normalizer.pkl` with the checkpoint.** Inference de-normalises predictions with the exact training statistics.
- **Pressure levels off by default.** Both training and inference are configured to use only DEM as a static predictor. Toggling them on requires matching `USE_DYNAMIC_PREDICTORS` (training) and `USE_PRESSURE_LEVELS` (inference) **and** a model trained with those channels.
- **Channel count must match.** The model's expected input-channel count is derived from the config; the inference pipeline warns on a mismatch. Train and infer with the same predictor settings.
- **Run scripts from the repo root.** The `./inference`, `./validation`, and `./DATA` relative paths assume the working directory is `ORBIT2_CODE/`.
- **Conda environment.** The shell scripts `conda activate hyperlocal`; adjust to your environment name if different.

---

*ORBIT2 — Neuralio AI · Numerical Weather Prediction · Hyperlocal downscaling for Rwanda.*
```
