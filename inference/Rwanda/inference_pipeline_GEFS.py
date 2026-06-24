import os
import torch
import numpy as np
import xarray as xr
import zarr
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import subprocess

warnings.filterwarnings('ignore')

# Import your existing modules
from config import Config
from model_architecture import DownscalingModel
from normalization_utils import Normalizer

def run(cmd):
        print("→", " ".join(cmd))
        subprocess.run(cmd, check=True)

def calculate_valid_date(forecast_hour, INIT_DATE, INIT_HOUR):
    init_date = datetime.strptime(INIT_DATE + INIT_HOUR, '%Y%m%d%H')
    valid_date = init_date + timedelta(hours=int(forecast_hour))
    YEAR = valid_date.strftime('%Y')
    MONTH = valid_date.strftime('%m')
    DAY = valid_date.strftime('%d')
    HOUR = valid_date.strftime('%H')

    return YEAR, MONTH, DAY, HOUR

def reproject_grib_to_4326(input_grib, output_grib):

    # Reproject to EPSG:4326
    run([
        "gdalwarp",
        "-overwrite",
        "-of", "GRIB",
        "-t_srs", "EPSG:4326",
        f'{input_grib}',
        f'{output_grib}'
    ])
    print(f"Saved file to: {output_grib}\n")

def reproject_netcdf_to_4326(input_nc, output_nc):

    # Reproject to EPSG:4326
    run([
        "gdalwarp",
        "-overwrite",
        "-of", "NetCDF",
        "-t_srs", "EPSG:4326",
        f'{input_nc}',
        f'{output_nc}'
    ])
    print(f"Saved file to: {output_nc}\n")

class InferencePipeline:
    """Pipeline for running inference on new GFS/GEFS data"""
    
    def __init__(self, 
                 model_checkpoint: str,
                 normalizer_path: str,
                 config_path: Optional[str] = None,
                 device: str = 'cuda',
                 wrf_template_path: Optional[str] = None):
        """
        Initialize inference pipeline
        
        Args:
            model_checkpoint: Path to model checkpoint (best.pt or latest.pt)
            normalizer_path: Path to normalizer.pkl
            config_path: Optional path to saved config (will use default if not provided)
            device: Device to run inference on
            wrf_template_path: Optional path to a WRF file to extract lat/lon coordinates
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load configuration
        if config_path and os.path.exists(config_path):
            import pickle
            with open(config_path, 'rb') as f:
                self.config = pickle.load(f)
        else:
            self.config = Config()
            print("Using default configuration")
        
        # Load normalizer
        self.normalizer = Normalizer()
        self.normalizer.load(normalizer_path)
        print(f"Loaded normalizer with {len(self.normalizer.stats)} variables")
        
        # Load model
        self.model = self._load_model(model_checkpoint)
        print("Model loaded successfully")
        
        # Load static predictors (same as training)
        self.static_data = self._load_static_predictors()
        
        # Load lat/lon coordinates from WRF template if provided
        self.lat_coords = None
        self.lon_coords = None
        if wrf_template_path and os.path.exists(wrf_template_path):
            self._load_wrf_coordinates(wrf_template_path)
    
    def _load_wrf_coordinates(self, wrf_path: str):
        """Load latitude and longitude coordinates from a WRF file"""
        try:
            ds = xr.open_zarr(wrf_path)
            if 'latitude' in ds:
                self.lat_coords = ds['latitude'].values
            if 'longitude' in ds:
                self.lon_coords = ds['longitude'].values
            print(f"Loaded lat/lon coordinates from WRF template")
        except Exception as e:
            print(f"Could not load coordinates from WRF template: {e}")
        
    def _load_model(self, checkpoint_path: str) -> DownscalingModel:
        """Load trained model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Create model
        model = DownscalingModel(self.config)
        
        # Load state dict (handle module prefix if needed)
        state_dict = checkpoint['model_state_dict']
        
        # Check for module prefix mismatch
        model_keys = list(model.state_dict().keys())
        checkpoint_keys = list(state_dict.keys())
        
        if checkpoint_keys and checkpoint_keys[0].startswith('module.'):
            # Remove module prefix if present
            new_state_dict = {}
            for k, v in state_dict.items():
                new_state_dict[k.replace('module.', '')] = v
            state_dict = new_state_dict
        
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        
        print(f"Model loaded from epoch {checkpoint.get('epoch', 'unknown')}")
        print(f"Validation loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
        
        return model
    
    def _load_static_predictors(self) -> Dict[str, np.ndarray]:
        """Load static predictors (DEM, Land Cover, Soil Type)"""
        static_data = {}
        
        for predictor in self.config.data.static_predictors:
            print(f'Predictor: {predictor}')
            path = os.path.join(self.config.data.static_predictors_path, predictor)
            if os.path.exists(path):
                try:
                    ds = xr.open_dataset(path, engine='cfgrib')
                    var_name = list(ds.data_vars)[0]
                    data = ds[var_name].values
                    
                    # Handle NaN values
                    if np.any(np.isnan(data)):
                        #mean_val_dem = self.normalizer.stats['static_DEM_d03']['mean']
                        #mean_val_soil = self.normalizer.stats['static_SoilType_0-5cm_mean']['mean']
                        #mean_val_land = self.normalizer.stats['static_Land_Cover']['mean']
                        print(f"Warning: NaN values found in {predictor}, filling with mean value")            
                        #if predictor=="DEM_d03.grib2":
                        #    data = np.nan_to_num(data, nan=mean_val_dem)
                        #if predictor=="Land_Cover.grib2":
                        #    data = np.nan_to_num(data, nan=mean_val_land)
                        #if predictor=="SoilType_0-5cm_mean.grib2":
                        #    data = np.nan_to_num(data, nan=mean_val_soil)
                        data = np.nan_to_num(data, nan=0.0)
                    
                    predictor_name = predictor.split('.')[0]
                    static_data[predictor_name] = data
                    print(f"Loaded static predictor: {predictor_name}, shape: {data.shape}")
                except Exception as e:
                    print(f"Error loading static predictor {predictor}: {e}")
            else:
                raise FileNotFoundError(f"Static predictor not found: {path}")
                
        return static_data
    
    def load_gefs_data(self, gefs_path: str, forecast_hour: int, use_pressure_levels: bool = True) -> Dict[str, np.ndarray]:
        """
        Load GEFS data for a specific forecast hour
        
        Args:
            gefs_path: Base path to GEFS data directory
            forecast_hour: Forecast hour to load (e.g., 12, 15, 18, etc.)
            use_pressure_levels: If False, skip loading pressure level data
        
        Returns:
            Dictionary containing all required variables
        """
        # Construct file path
        file_path = os.path.join(gefs_path, f"GEFS_f{forecast_hour:03d}.grib2.zarr")
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"GEFS file not found: {file_path}")
        
        print(f"Loading GEFS data from: {file_path}")
        
        # Open zarr dataset
        ds = xr.open_zarr(file_path)
        
        data = {}
        
        # Load t2m (main input)
        if 't2m' in ds:
            data['t2m'] = ds['t2m'].values
            if data['t2m'].ndim > 2:
                data['t2m'] = data['t2m'].squeeze()
        else:
            raise ValueError("t2m not found in GEFS data")
        
        # Only load pressure level data if use_pressure_levels is True
        if use_pressure_levels:
            print("  Loading pressure level data from GEFS...")
            
            # Temperature at pressure levels
            if 't' in ds:
                t_levels = []
                # Get mean temperature for missing levels from normalizer or use typical value
                if hasattr(self, 'normalizer') and 'dynamic_t' in self.normalizer.stats:
                    t_mean = self.normalizer.stats['dynamic_t']['mean']
                else:
                    t_mean = 250.0  # Typical atmospheric temperature in Kelvin
                
                for level in self.config.data.pressure_levels:
                    try:
                        t_level = ds['t'].sel(isobaricInhPa=level).values
                        if t_level.ndim > 2:
                            t_level = t_level.squeeze()
                        t_levels.append(t_level)
                    except:
                        print(f"  Warning: Temperature at {level} hPa not found, using mean value {t_mean:.1f}K")
                        t_levels.append(np.full_like(data['t2m'], t_mean))
                data['t'] = np.stack(t_levels, axis=0)
            
            # Relative humidity at pressure levels
            if 'r' in ds:
                r_levels = []
                # Get mean RH for missing levels from normalizer or use typical value
                if hasattr(self, 'normalizer') and 'dynamic_r' in self.normalizer.stats:
                    r_mean = self.normalizer.stats['dynamic_r']['mean']
                else:
                    r_mean = 50.0  # Typical atmospheric RH in percent
                
                for level in self.config.data.pressure_levels:
                    try:
                        r_level = ds['r'].sel(isobaricInhPa=level).values
                        if r_level.ndim > 2:
                            r_level = r_level.squeeze()
                        r_levels.append(r_level)
                    except:
                        print(f"  Warning: Relative humidity at {level} hPa not found, using mean value {r_mean:.1f}%")
                        r_levels.append(np.full_like(data['t2m'], r_mean))
                data['r'] = np.stack(r_levels, axis=0)
            
            # Total cloud cover
            if 'tcc' in ds:
                data['tcc'] = ds['tcc'].values
                if data['tcc'].ndim > 2:
                    data['tcc'] = data['tcc'].squeeze()
            else:
                # Get mean TCC from normalizer or use typical value
                if hasattr(self, 'normalizer') and 'dynamic_tcc' in self.normalizer.stats:
                    tcc_mean = self.normalizer.stats['dynamic_tcc']['mean']
                else:
                    tcc_mean = 0.5  # Typical cloud cover (50%)
                print(f"  Warning: TCC not found, using mean value {tcc_mean:.2f}")
                data['tcc'] = np.full_like(data['t2m'], tcc_mean)
        else:
            print("  Skipping pressure level data (using surface + static only)")
            # Don't load pressure level data at all
            # The prepare_input method will handle creating neutral values
        
        # Get metadata
        if 'valid_time' in ds:
            data['valid_time'] = ds['valid_time'].values
        
        print(f"Loaded GEFS data shapes:")
        for key, val in data.items():
            if isinstance(val, np.ndarray):
                print(f"  {key}: {val.shape}")
        
        return data
    
    def prepare_input(self, gefs_data: Dict[str, np.ndarray], use_pressure_levels: bool = True) -> torch.Tensor:
        """
        Prepare input tensor for the model
        
        Args:
            gefs_data: Dictionary containing GEFS variables
            use_pressure_levels: If False, use mean values for all pressure level data
        
        Returns:
            Normalized input tensor ready for model
        """
        inputs = []
        
        # 1. GFS/GEFS t2m (main input)
        t2m_norm = self.normalizer.transform(gefs_data['t2m'], 'gfs_t2m')
        inputs.append(t2m_norm[np.newaxis, ...])
        
        # 2. Static predictors
        for key, data in self.static_data.items():
            data_norm = self.normalizer.transform(data, f'static_{key}')
            inputs.append(data_norm[np.newaxis, ...])
        
        # 3. Dynamic predictors from GEFS data
        if use_pressure_levels and 't' in gefs_data:
            # Use actual pressure level data
            print("  Using actual GEFS pressure level data")
            # Temperature at pressure levels
            for i in range(gefs_data['t'].shape[0]):
                t_norm = self.normalizer.transform(gefs_data['t'][i], 'dynamic_t')
                inputs.append(t_norm[np.newaxis, ...])
        #else:
        #    # Use MEAN values for temperature levels (becomes ~0 after normalization)
        #    if not use_pressure_levels:
        #        print("  ⚠️  Using neutral values for temperature at pressure levels")
        #    else:
        #        print("  ⚠️  Pressure level data not available, using neutral values")
        #        
        #    # Create field with mean temperature value
        #    if 'dynamic_t' in self.normalizer.stats:
        #        mean_value = self.normalizer.stats['dynamic_t']['mean']
        #        neutral_field = np.full_like(gefs_data['t2m'], mean_value)
        #        print(f"    Using mean T value: {mean_value:.1f}K")
        #        #print(f'Normilizer stats: {self.normalizer.stats}')
        #    else:
        #        # If stats not available, use typical atmospheric temperature
        #        neutral_field = np.full_like(gefs_data['t2m'], 250.0)  # ~250K is typical
        #        print(f"    Using default T value: 250.0K")
        #    
        #    for _ in range(len(self.config.data.pressure_levels)):  # 18 levels
        #        # This will become ~0 after normalization
        #        neutral_norm = self.normalizer.transform(neutral_field, 'dynamic_t')
        #        inputs.append(neutral_norm[np.newaxis, ...])
        
        # Relative humidity at pressure levels  
        if use_pressure_levels and 'r' in gefs_data:
            # Use actual RH data
            for i in range(gefs_data['r'].shape[0]):
                r_norm = self.normalizer.transform(gefs_data['r'][i], 'dynamic_r')
                inputs.append(r_norm[np.newaxis, ...])
        #else:
        #    # Use MEAN values for RH levels
        #    if not use_pressure_levels:
        #        print("  ⚠️  Using neutral values for relative humidity at pressure levels")
        #    else:
        #        print("  ⚠️  RH data not available, using neutral values")
        #        
        #    if 'dynamic_r' in self.normalizer.stats:
        #        mean_value = self.normalizer.stats['dynamic_r']['mean']
        #        neutral_field = np.full_like(gefs_data['t2m'], mean_value)
        #        print(f"    Using mean RH value: {mean_value:.1f}%")
        #    else:
        #        # If stats not available, use typical RH
        #        neutral_field = np.full_like(gefs_data['t2m'], 50.0)  # ~50% is typical
        #        print(f"    Using default RH value: 50.0%")
        #    
        #    for _ in range(len(self.config.data.pressure_levels)):  # 18 levels
        #        neutral_norm = self.normalizer.transform(neutral_field, 'dynamic_r')
        #        inputs.append(neutral_norm[np.newaxis, ...])
        
        # Total cloud cover
        if use_pressure_levels and 'tcc' in gefs_data:
            tcc_norm = self.normalizer.transform(gefs_data['tcc'], 'dynamic_tcc')
            inputs.append(tcc_norm[np.newaxis, ...])
        #else:
        #    # Use mean value for TCC
        #    if not use_pressure_levels:
        #        print("  ⚠️  Using neutral value for total cloud cover")
        #    else:
        #        print("  ⚠️  TCC data not available, using neutral value")
        #        
        #    if 'dynamic_tcc' in self.normalizer.stats:
        #        mean_value = self.normalizer.stats['dynamic_tcc']['mean']
        #        neutral_field = np.full_like(gefs_data['t2m'], mean_value)
        #        print(f"    Using mean TCC value: {mean_value:.2f}")
        #    else:
        #        neutral_field = np.full_like(gefs_data['t2m'], 0.5)  # 50% cloud cover
        #        print(f"    Using default TCC value: 0.5")
        #    
        #    tcc_norm = self.normalizer.transform(neutral_field, 'dynamic_tcc')
        #    inputs.append(tcc_norm[np.newaxis, ...])
        
        # Stack all inputs
        input_tensor = np.concatenate(inputs, axis=0)
        
        print(f"Prepared input tensor with {input_tensor.shape[0]} channels")
        #if not use_pressure_levels:
        #    print(f"  Channels 1-4: Real data (GEFS t2m + static predictors)")
        #    print(f"  Channels 5-40: Neutral values (normalized to ~0)")
        #    print(f"  Channel 41: Neutral TCC value")
        
        # Verify channel count
        if input_tensor.shape[0] != self.model.reslim.in_channels:
            print(f"Warning: Channel mismatch! Got {input_tensor.shape[0]}, expected {self.model.reslim.in_channels}")
        
        # Convert to torch tensor and add batch dimension
        input_tensor = torch.from_numpy(input_tensor).float().unsqueeze(0)
        
        return input_tensor
    
    @torch.no_grad()
    def run_inference(self, input_tensor: torch.Tensor) -> np.ndarray:
        """
        Run model inference
        
        Args:
            input_tensor: Prepared input tensor
        
        Returns:
            Downscaled temperature in Kelvin
        """
        input_tensor = input_tensor.to(self.device)
        
        # Run model
        output = self.model(input_tensor)
        
        # Move to CPU and remove batch dimension
        output = output.cpu().squeeze(0).numpy()
        
        # Denormalize to get temperature in Kelvin
        output_denorm = self.normalizer.inverse_transform(output, 'wrf_t2m')
        
        return output_denorm
    
    def process_forecast_hour(self, 
                             gefs_path: str, 
                             forecast_hour: int,
                             output_dir: str,
                             save_plot: bool = True,
                             use_pressure_levels: bool = True) -> np.ndarray:
        """
        Process a single forecast hour
        
        Args:
            gefs_path: Path to GEFS data directory
            forecast_hour: Forecast hour to process
            output_dir: Directory to save outputs
            save_plot: Whether to save visualization
            use_pressure_levels: If False, use mean values for pressure level data
        
        Returns:
            Downscaled temperature array
        """
        print(f"\nProcessing forecast hour: {forecast_hour}")
        if not use_pressure_levels:
            print("  🔸 Running WITHOUT pressure level data (surface + static only)")
        
        # Load GEFS data - NOW PASSING use_pressure_levels!
        gefs_data = self.load_gefs_data(gefs_path, forecast_hour, use_pressure_levels)
        
        # Prepare input
        input_tensor = self.prepare_input(gefs_data, use_pressure_levels=use_pressure_levels)
        
        # Run inference
        downscaled = self.run_inference(input_tensor)
        
        print(f"Downscaled shape: {downscaled.shape}")
        print(f"Temperature range: {downscaled.min():.2f} - {downscaled.max():.2f} K")
        
        # Save as netCDF
        suffix = "" if use_pressure_levels else "_no_levels"
        output_file = os.path.join(output_dir, f"downscaled_t2m_f{forecast_hour:03d}{suffix}.nc")
        self.save_output(downscaled, gefs_data.get('valid_time'), output_file)
        
        # Create visualization
        if save_plot:
            plot_file = os.path.join(output_dir, f"downscaled_t2m_f{forecast_hour:03d}{suffix}.png")
            self.visualize_result(gefs_data['t2m'], downscaled, forecast_hour, plot_file)
        
        return downscaled
    
    def save_output(self, 
                   data: np.ndarray, 
                   valid_time: Optional[np.datetime64],
                   output_path: str):
        """Save downscaled output as netCDF with proper WRF grid metadata"""
        
        # Grid parameters from WRF (Lambert Conformal Conic)
        nx, ny = 543, 522
        dx, dy = 2000.0, 2000.0  # 2km resolution in meters
        
        # Create coordinate arrays in meters
        x = np.arange(nx) * dx
        y = np.arange(ny) * dy
        
        # Create dataset with proper dimensions
        ds = xr.Dataset(
            {
                't2m': (['y', 'x'], data, {
                    'long_name': '2 meter temperature',
                    'units': 'K',
                    'grid_mapping': 'Lambert_Conformal'
                }),
            },
            coords={
                'x': ('x', x, {
                    'long_name': 'x-coordinate in Cartesian system',
                    'units': 'm',
                    'standard_name': 'projection_x_coordinate'
                }),
                'y': ('y', y, {
                    'long_name': 'y-coordinate in Cartesian system', 
                    'units': 'm',
                    'standard_name': 'projection_y_coordinate'
                }),
            }
        )
        
        # Add lat/lon coordinates if available
        if self.lat_coords is not None and self.lon_coords is not None:
            ds['latitude'] = (['y', 'x'], self.lat_coords, {
                'long_name': 'latitude',
                'units': 'degrees_north',
                'standard_name': 'latitude'
            })
            ds['longitude'] = (['y', 'x'], self.lon_coords, {
                'long_name': 'longitude',
                'units': 'degrees_east',
                'standard_name': 'longitude'
            })

        # Add Lambert Conformal Conic projection information
        ds['Lambert_Conformal'] = xr.DataArray(
            data=np.int32(0),
            attrs={
                'grid_mapping_name': 'lambert_conformal_conic',
                'standard_parallel': -2.0,
                'longitude_of_central_meridian': 29.5,
                'latitude_of_projection_origin': -2.0,
                'earth_radius': 6371229.0,
                'false_easting': 543000.0,
                'false_northing': 522000.0,
                '_CoordinateTransformType': 'Projection',
                '_CoordinateAxisTypes': 'GeoX GeoY'
            }
        )
        
        # Add global attributes matching WRF grid
        ds.attrs.update({
            'Conventions': 'CF-1.7',
            'gridtype': 'projection',
            'gridsize': 283446,
            'xsize': 543,
            'ysize': 522,
            'xname': 'x',
            'xunits': 'm',
            'yname': 'y', 
            'yunits': 'm',
            'xfirst': 0,
            'xinc': 2000,
            'yfirst': 0,
            'yinc': 2000,
            'grid_mapping': 'Lambert_Conformal',
            'grid_mapping_name': 'lambert_conformal_conic',
            'standard_parallel': -2.0,
            'longitude_of_central_meridian': 29.5,
            'latitude_of_projection_origin': -2.0,
            'earth_radius': 6371229.0,
            'false_easting': 543000.0,
            'false_northing': 522000.0,
            'description': 'Downscaled 2m temperature from GEFS using ORBIT2 model',
            'source': 'ORBIT2 deep learning downscaling model',
            'model': 'ORBIT2',
            'history': f'Created on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
        })
        
        if valid_time is not None:
            ds.attrs['valid_time'] = str(valid_time)
            # Also add time coordinate if valid_time is available
            ds = ds.expand_dims({'time': [valid_time]})
        
        # Set encoding for compression
        encoding = {
            't2m': {
                'zlib': True,
                'complevel': 4,
                'dtype': 'float32',
                '_FillValue': -9999.0
            }
        }
        
        # Save with encoding
        ds.to_netcdf(output_path, encoding=encoding, format='NETCDF4')
        print(f"Saved output to: {output_path}")
    
    def visualize_result(self, 
                        input_coarse: np.ndarray,
                        output_fine: np.ndarray,
                        forecast_hour: int,
                        save_path: str):
        """Create visualization of downscaling result"""
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Input (GEFS)
        im1 = axes[0].imshow(input_coarse, cmap='RdBu_r', aspect='equal')
        axes[0].set_title(f'GEFS Input (f{forecast_hour:03d})')
        plt.colorbar(im1, ax=axes[0], label='Temperature (K)')
        
        # Output (Downscaled)
        im2 = axes[1].imshow(output_fine, cmap='RdBu_r', aspect='equal')
        axes[1].set_title(f'Downscaled Output')
        plt.colorbar(im2, ax=axes[1], label='Temperature (K)')
        
        # Difference
        # Since input and output are same resolution (GEFS was pre-resampled), show direct difference
        diff = output_fine - input_coarse
        im3 = axes[2].imshow(diff, cmap='RdBu_r', aspect='equal', vmin=-5, vmax=5)
        axes[2].set_title('Difference (Output - Input)')
        plt.colorbar(im3, ax=axes[2], label='Temperature Difference (K)')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved visualization to: {save_path}")
    
    def process_all_forecasts(self,
                             gefs_path: str,
                             output_dir: str,
                             forecast_hours: Optional[List[int]] = None,
                             save_plots: bool = True,
                             use_pressure_levels: bool = True):
        """
        Process all forecast hours
        
        Args:
            gefs_path: Path to GEFS data directory  
            output_dir: Directory to save outputs
            forecast_hours: List of forecast hours to process (if None, process all available)
            save_plots: Whether to save visualizations
            use_pressure_levels: If False, use mean values for all pressure level data
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Determine forecast hours to process
        if forecast_hours is None:
            # Auto-detect available forecast hours
            gefs_files = sorted(Path(gefs_path).glob("GEFS_f*.grib2.zarr"))
            forecast_hours = []
            for f in gefs_files:
                try:
                    fhour = int(f.name.split('_f')[1].split('.')[0])
                    forecast_hours.append(fhour)
                except:
                    continue
            print(f"Found {len(forecast_hours)} forecast hours")
        
        if not use_pressure_levels:
            print("\n🔸 Running ALL forecasts WITHOUT pressure level data")
        
        # Process each forecast hour
        results = {}
        for fhour in tqdm(forecast_hours, desc="Processing forecasts"):
            try:
                downscaled = self.process_forecast_hour(
                    gefs_path, 
                    fhour,
                    output_dir,
                    save_plot=save_plots,
                    use_pressure_levels=use_pressure_levels
                )
                results[fhour] = downscaled
            except Exception as e:
                print(f"Error processing forecast hour {fhour}: {e}")
                continue
        
        print(f"\nProcessed {len(results)} forecast hours successfully")
        return results


def main():
    """Main function for running inference"""
    
    parser = argparse.ArgumentParser(description='Run ORBIT2 downscaling inference')
    parser.add_argument('--model_checkpoint', type=str, required=True,
                       help='Path to model checkpoint (best.pt or latest.pt)')
    parser.add_argument('--normalizer', type=str, required=True,
                       help='Path to normalizer.pkl')
    parser.add_argument('--gefs_path', type=str, required=True,
                       help='Path to GEFS data directory')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Directory to save outputs')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to saved config (optional)')
    parser.add_argument('--forecast_hours', nargs='+', type=int, default=None,
                       help='Specific forecast hours to process (default: all)')
    parser.add_argument('--no_plots', action='store_true',
                       help='Disable visualization plots')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    parser.add_argument('--no_pressure_levels', action='store_true',
                       help='Run without pressure level data (use surface + static only)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("ORBIT2 Downscaling Inference Pipeline")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = InferencePipeline(
        model_checkpoint=args.model_checkpoint,
        normalizer_path=args.normalizer,
        config_path=args.config,
        device=args.device
    )
    
    # Process all forecasts
    pipeline.process_all_forecasts(
        gefs_path=args.gefs_path,
        output_dir=args.output_dir,
        forecast_hours=args.forecast_hours,
        save_plots=not args.no_plots,
        use_pressure_levels=not args.no_pressure_levels
    )
    
    print("\nInference complete!")


if __name__ == "__main__":
    main()
