import os
import sys
from pathlib import Path
import subprocess
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import datetime 
from datetime import timedelta
import time

from inference_pipeline_GEFS import InferencePipeline
from inference_pipeline_GEFS import calculate_valid_date
from inference_pipeline_GEFS import reproject_grib_to_4326
from inference_pipeline_GEFS import reproject_netcdf_to_4326

start_time = time.time()
init_date=str(sys.argv[2])
init_hour=str(sys.argv[1])

# === CONFIGURATION - ADJUST THESE PATHS ===

# Path to your trained model and normalizer
MODEL_DIR = "../training/RESULTS/ORBIT2/checkpoints"
MODEL_CHECKPOINT = os.path.join(MODEL_DIR, "best.pt")  # or "latest.pt"
NORMALIZER_PATH = os.path.join(MODEL_DIR, "normalizer.pkl")

# Path to GEFS input data
GEFS_DATA_DIR = f"./inference/DATA/GEFS/Rwanda/{init_hour}/{init_date}/control_member/MODEL_INPUT"  # Directory containing GEFS_f*.grib2.zarr files

# Output directory for results
OUTPUT_DIR = f"./inference/DATA/DOWNSCALED/GEFS/Rwanda/{init_hour}/{init_date}/control_member/ORBIT2"

# Forecast hours to process (None = all available)
FORECAST_HOURS = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 123, 126, 129, 132, 135, 138, 141, 144, 147, 150, 153, 156, 159, 162, 165, 168]  # Match training hours

# Device to use
DEVICE = "cuda"  # or "cpu"

# ========== PRESSURE LEVELS CONFIGURATION ==========
# Set to False to skip pressure level data and use only surface + static predictors
# Based on your tests, False may give better results due to resolution mismatch
USE_PRESSURE_LEVELS = False  # Change this to True to use pressure levels
# ===================================================

# === END CONFIGURATION ===

print("=" * 60)
print("ORBIT2 Downscaling Inference")
print("=" * 60)
print(f"Model checkpoint: {MODEL_CHECKPOINT}")
print(f"Normalizer: {NORMALIZER_PATH}")
print(f"GEFS data: {GEFS_DATA_DIR}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Device: {DEVICE}")
print(f"Use pressure levels: {USE_PRESSURE_LEVELS}")
print("=" * 60)

if not USE_PRESSURE_LEVELS:
    print("\n⚠️  RUNNING WITHOUT PRESSURE LEVEL DATA")
    print("   Using only GEFS surface temperature + static predictors")
    print("   Pressure level channels will be filled with neutral values\n")

# Check if files exist
if not os.path.exists(MODEL_CHECKPOINT):
    raise FileNotFoundError(f"Model checkpoint not found: {MODEL_CHECKPOINT}")
if not os.path.exists(NORMALIZER_PATH):
    raise FileNotFoundError(f"Normalizer not found: {NORMALIZER_PATH}")
if not os.path.exists(GEFS_DATA_DIR):
    raise FileNotFoundError(f"GEFS data directory not found: {GEFS_DATA_DIR}")

# Initialize the inference pipeline
print("\nInitializing inference pipeline...")
pipeline = InferencePipeline(
    model_checkpoint=MODEL_CHECKPOINT,
    normalizer_path=NORMALIZER_PATH,
    config_path=None,  # Will use default config
    device=DEVICE
)

# Process all forecasts with the pressure levels setting
print("\nProcessing forecasts...")
results = pipeline.process_all_forecasts(
    gefs_path=GEFS_DATA_DIR,
    output_dir=OUTPUT_DIR,
    forecast_hours=FORECAST_HOURS,
    save_plots=False,  # Save visualization plots
    use_pressure_levels=USE_PRESSURE_LEVELS  # Pass the configuration here
)

print(f"\n✓ Successfully processed {len(results)} forecast hours")
print(f"✓ Outputs saved to: {OUTPUT_DIR}")
end_time = time.time()
job_time = end_time - start_time
print(f"Inference time for cycle: {job_time:.2f} seconds")
