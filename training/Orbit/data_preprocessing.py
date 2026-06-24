import os
import numpy as np
import xarray as xr
import zarr
from datetime import datetime, timedelta
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional, Dict
import torch.nn.functional as F
import warnings
import time
import logging
warnings.filterwarnings('ignore')

from config import Config
from normalization_utils import Normalizer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WeatherDataset(Dataset):
    def __init__(self, config: Config, mode: str = 'train', normalizer: Optional[Normalizer] = None):
        self.config = config
        self.mode = mode
        self.normalizer = normalizer if normalizer is not None else Normalizer()
        
        # Set date range based on mode
        if mode == 'train':
            self.start_date = config.data.start_date
            self.end_date = config.data.end_date
        else:
            self.start_date = config.data.val_start_date
            self.end_date = config.data.val_end_date
            
        # Load static predictors
        self.static_data = self._load_static_predictors()
        
        # Get valid date-hour combinations with better error handling
        self.valid_samples = self._get_valid_samples()
        
        if len(self.valid_samples) == 0:
            raise ValueError(f"No valid samples found for {mode} mode! Check your data paths.")
        
        # If training mode and first time, compute normalization statistics
        if mode == 'train' and len(self.normalizer.stats) == 0:
            print("Computing normalization statistics...")
            print(f"USE_DYNAMIC_PREDICTORS: {config.data.USE_DYNAMIC_PREDICTORS}")
            self._compute_normalization_stats()
            
        print(f"Found {len(self.valid_samples)} valid samples for {mode}")
        
    def _load_static_predictors(self) -> Dict[str, np.ndarray]:
        """Load static predictors and resize to config dimensions"""
        import torch.nn.functional as F
        
        static_data = {}
        target_h, target_w = self.config.data.input_shape  # Use config dimensions
        
        for predictor in self.config.data.static_predictors:
            path = os.path.join(self.config.data.static_predictors_path, predictor)
            if os.path.exists(path):
                try:
                    ds = xr.open_dataset(path, engine='cfgrib')
                    var_name = list(ds.data_vars)[0]
                    data = ds[var_name].values
                    
                    # Handle NaN values
                    if np.any(np.isnan(data)):
                        print(f"Warning: NaN values found in {predictor}, filling with zeros")
                        data = np.nan_to_num(data, nan=0.0)
                    
                    predictor_name = predictor.split('.')[0]
                    static_data[predictor_name] = data
                    print(f"Loaded static predictor: {predictor}, shape: {data.shape}")
                except Exception as e:
                    print(f"Error loading static predictor {predictor}: {e}")
            else:
                print(f"Warning: Static predictor {predictor} not found at {path}")
                
        return static_data

    def _compute_normalization_stats(self):
        """Compute normalization statistics on a subset of training data"""
        print("Sampling data to compute normalization statistics...")
        
        # Sample first 10 timestamps to compute stats
        sample_size = min(10, len(self.valid_samples))
        
        # Collect samples for each variable
        gfs_samples = []
        wrf_samples = []
        dynamic_samples = {pred: [] for pred in self.config.data.dynamic_predictors} if self.config.data.USE_DYNAMIC_PREDICTORS else {}
        
        successful_samples = 0
        for i in range(min(sample_size * 2, len(self.valid_samples))):  # Try more samples in case some fail
            if successful_samples >= sample_size:
                break
                
            date, fhour = self.valid_samples[i]
            try:
                gfs_t2m, wrf_t2m, dynamic_preds = self._load_dynamic_data(date, fhour)
                
                gfs_samples.append(gfs_t2m.flatten())
                wrf_samples.append(wrf_t2m.flatten())
                
                # Only collect dynamic predictor samples if USE_DYNAMIC_PREDICTORS is True
                if self.config.data.USE_DYNAMIC_PREDICTORS:
                    for pred, data in dynamic_preds.items():
                        if data.ndim == 2:
                            dynamic_samples[pred].append(data.flatten())
                        else:  # Multiple levels
                            dynamic_samples[pred].append(data.reshape(data.shape[0], -1))
                
                successful_samples += 1
            except Exception as e:
                print(f"Skipping sample {i} due to error: {e}")
                continue
        
        if successful_samples == 0:
            raise ValueError("Could not load any samples for normalization statistics!")
        
        # Compute stats for GFS
        gfs_all = np.concatenate(gfs_samples)
        self.normalizer.fit(gfs_all, 'gfs_t2m')
        
        # Compute stats for WRF target
        wrf_all = np.concatenate(wrf_samples)
        self.normalizer.fit(wrf_all, 'wrf_t2m')
        
        # Compute stats for static predictors
        for name, data in self.static_data.items():
            self.normalizer.fit(data.flatten(), f'static_{name}')
        
        # Compute stats for dynamic predictors (only if enabled)
        if self.config.data.USE_DYNAMIC_PREDICTORS:
            for pred in self.config.data.dynamic_predictors:
                if pred in ['t', 'r']:  # Variables with pressure levels
                    all_data = np.concatenate([s.flatten() for s in dynamic_samples[pred]])
                    self.normalizer.fit(all_data, f'dynamic_{pred}')
                else:  # Surface variables
                    all_data = np.concatenate(dynamic_samples[pred])
                    self.normalizer.fit(all_data, f'dynamic_{pred}')
        
        self.normalizer.print_stats()
    
    def _check_file_exists_with_retry(self, path: str, max_retries: int = 3, delay: float = 1.0) -> bool:
        """Check if file exists with retry logic for NFS/parallel file systems"""
        for attempt in range(max_retries):
            try:
                if os.path.exists(path):
                    # Double-check by trying to access file metadata
                    os.stat(path)
                    return True
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(delay)
                    continue
                else:
                    return False
        return False
    
    def _get_valid_samples(self) -> List[Tuple[datetime, int]]:
        """Get list of valid (date, forecast_hour) combinations with better error handling"""
        valid_samples = []
        missing_files = []
        
        current_date = self.start_date
        while current_date <= self.end_date:
            date_str = current_date.strftime("%Y%m%d12")
            
            for fhour in self.config.data.forecast_hours:
                # Check if both GFS and WRF data exist
                gfs_path = os.path.join(
                    self.config.data.gfs_base_path,
                    date_str,
                    f"control_member/gefs.0p50.{date_str}.f{fhour:03d}.zarr"
                )
                wrf_path = os.path.join(
                    self.config.data.wrf_base_path,
                    date_str,
                    f"WRFPRS_d03.{fhour}.zarr"
                )
                
                # Use retry logic for file existence check
                gfs_exists = self._check_file_exists_with_retry(gfs_path)
                wrf_exists = self._check_file_exists_with_retry(wrf_path)
                
                if gfs_exists and wrf_exists:
                    valid_samples.append((current_date, fhour))
                else:
                    if not gfs_exists:
                        missing_files.append(f"GEFS: {gfs_path}")
                    if not wrf_exists:
                        missing_files.append(f"WRF: {wrf_path}")
                    
            current_date += timedelta(days=1)
        
        # Log missing files summary
        if missing_files:
            logger.warning(f"Found {len(missing_files)} missing files in {self.mode} dataset")
            if len(missing_files) <= 10:
                for mf in missing_files:
                    logger.warning(f"  Missing: {mf}")
            else:
                logger.warning(f"  Showing first 10 missing files...")
                for mf in missing_files[:10]:
                    logger.warning(f"  Missing: {mf}")
                logger.warning(f"  ... and {len(missing_files) - 10} more")
            
        return valid_samples
    
    def _load_dynamic_data(self, date: datetime, fhour: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Load GFS input, WRF target, and optionally WRF dynamic predictors"""
        date_str = date.strftime("%Y%m%d12")
        
        # Load GFS t2m
        gfs_path = os.path.join(
            self.config.data.gfs_base_path,
            date_str,
            f"control_member/gefs.0p50.{date_str}.f{fhour:03d}.zarr"
        )
        
        # Load WRF data path
        wrf_path = os.path.join(
            self.config.data.wrf_base_path,
            date_str,
            f"WRFPRS_d03.{fhour}.zarr"
        )
        
        # Check files exist before trying to load
        if not self._check_file_exists_with_retry(gfs_path):
            raise FileNotFoundError(f"GEFS file not found: {gfs_path}")
        if not self._check_file_exists_with_retry(wrf_path):
            raise FileNotFoundError(f"WRF file not found: {wrf_path}")
        
        try:
            gfs_ds = xr.open_zarr(gfs_path)
            gfs_t2m = gfs_ds[self.config.data.target_variable].values
        except Exception as e:
            raise RuntimeError(f"Error loading GFS data from {gfs_path}: {e}")
        
        try:
            wrf_ds = xr.open_zarr(wrf_path)
            wrf_t2m = wrf_ds[self.config.data.target_variable].values
        except Exception as e:
            raise RuntimeError(f"Error loading WRF data from {wrf_path}: {e}")
        
        # Load dynamic predictors only if USE_DYNAMIC_PREDICTORS is True
        dynamic_preds = {}
        if self.config.data.USE_DYNAMIC_PREDICTORS:
            for pred in self.config.data.dynamic_predictors:
                if pred in ['t', 'r']:  # Variables at pressure levels
                    pred_data = []
                    for level in self.config.data.pressure_levels:
                        try:
                            level_data = wrf_ds[pred].sel(isobaricInhPa=level).values
                            pred_data.append(level_data)
                        except Exception as e:
                            print(f"Warning: Could not load {pred} at {level} hPa: {e}")
                            # Use zeros as fallback
                            pred_data.append(np.zeros_like(wrf_t2m))
                    dynamic_preds[pred] = np.stack(pred_data, axis=0)
                else:  # Surface variables
                    try:
                        surface_data = wrf_ds[pred].values
                        dynamic_preds[pred] = surface_data
                    except Exception as e:
                        print(f"Warning: Could not load surface variable {pred}: {e}")
                        dynamic_preds[pred] = np.zeros_like(wrf_t2m)
                
        return gfs_t2m, wrf_t2m, dynamic_preds
    
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        date, fhour = self.valid_samples[idx]
        
        # Try to load data with error handling
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Load dynamic data
                gfs_t2m, wrf_t2m, dynamic_preds = self._load_dynamic_data(date, fhour)
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"Attempt {attempt + 1} failed for {date} fhour={fhour}: {e}")
                    time.sleep(1.0)  # Wait before retry
                else:
                    # If all retries failed, skip to next valid sample
                    logger.error(f"Failed to load {date} fhour={fhour} after {max_retries} attempts: {e}")
                    # Return next sample (with wraparound)
                    return self.__getitem__((idx + 1) % len(self.valid_samples))

        # Ensure 2D arrays
        if gfs_t2m.ndim > 2:
            gfs_t2m = gfs_t2m.squeeze()
        if wrf_t2m.ndim > 2:
            wrf_t2m = wrf_t2m.squeeze()

        # Create input tensor with normalization
        inputs = []
        
        # Normalize GFS t2m
        gfs_norm = self.normalizer.transform(gfs_t2m, 'gfs_t2m')
        inputs.append(gfs_norm[np.newaxis, ...])
        
        # Normalize and add static predictors
        for key, data in self.static_data.items():
            data_norm = self.normalizer.transform(data, f'static_{key}')
            inputs.append(data_norm[np.newaxis, ...])
            
        # Normalize and add dynamic predictors ONLY if USE_DYNAMIC_PREDICTORS is True
        if self.config.data.USE_DYNAMIC_PREDICTORS:
            for key, data in dynamic_preds.items():
                if data.ndim == 2:  # Surface variable
                    data_norm = self.normalizer.transform(data, f'dynamic_{key}')
                    inputs.append(data_norm[np.newaxis, ...])
                else:  # Multiple levels
                    # Normalize all levels with same statistics
                    for i in range(data.shape[0]):
                        data_norm = self.normalizer.transform(data[i], f'dynamic_{key}')
                        inputs.append(data_norm[np.newaxis, ...])
                    
        # Stack all inputs
        input_tensor = np.concatenate(inputs, axis=0)
        
        # Normalize target
        target_norm = self.normalizer.transform(wrf_t2m, 'wrf_t2m')
        
        # Debug first batch
        if idx == 0 and self.mode == 'train':
            print(f"Dataset created input tensor with {input_tensor.shape[0]} channels")
            if not self.config.data.USE_DYNAMIC_PREDICTORS:
                print("  (Dynamic predictors are DISABLED)")
        
        # Convert to torch tensors
        input_tensor = torch.from_numpy(input_tensor).float()
        target_tensor = torch.from_numpy(target_norm).float()
            
        return {
            'input': input_tensor,
            'target': target_tensor,
            'target_original': torch.from_numpy(wrf_t2m).float(),  # Keep original for visualization
            'date': date.strftime("%Y%m%d"),
            'fhour': fhour
        }

def create_dataloaders(config: Config, normalizer: Optional[Normalizer] = None) -> Tuple[DataLoader, DataLoader, Normalizer]:
    """Create train and validation dataloaders with better error handling"""
    # Create training dataset first to compute normalization stats
    train_dataset = WeatherDataset(config, mode='train', normalizer=normalizer)
    
    # Use the same normalizer for validation
    val_dataset = WeatherDataset(config, mode='val', normalizer=train_dataset.normalizer)
    
    # Use persistent_workers=False to avoid issues with file handles
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=False,  # Changed to False
        prefetch_factor=2 if config.num_workers > 0 else None
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=False,  # Changed to False
        prefetch_factor=2 if config.num_workers > 0 else None
    )
    
    return train_loader, val_loader, train_dataset.normalizer
