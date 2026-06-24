import os, shutil
import glob
import xarray as xr
import zarr
import cfgrib
import sys

import warnings
# Suppress all warnings
warnings.filterwarnings("ignore")

def convert_grib2_to_zarr(grib_files_directory):
    
    LowRes_dir = grib_files_directory
    for idx_file in glob.glob(f"{LowRes_dir}/*.idx"):
        os.remove(idx_file)
    for zarr_dir in glob.glob(f"{LowRes_dir}/*.zarr"):
        shutil.rmtree(zarr_dir)
    LowRes_files = glob.glob(f"{LowRes_dir}/*")
    
    for file in LowRes_files:
        ds = xr.open_dataset(file, engine="cfgrib", chunks={'longitude': 100, 'latitude': 100})
        store_path = f'{file}.zarr'
        ds.to_zarr(store_path, mode="w")
        zarr.consolidate_metadata(store_path)
        print(f"Saved and consolidated {store_path}")

convert_grib2_to_zarr(str(sys.argv[1]))
