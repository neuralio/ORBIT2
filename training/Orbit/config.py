import os
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
    
@dataclass
class DataConfig:
    # Data paths
    gfs_base_path: str = "./DATA/GEFS_LowRes"  # Update with your path
    wrf_base_path: str = "./DATA/WRF_HighRes"  # Update with your path
    static_predictors_path: str = "./DATA/Predictors"  # Update with your path

    # Date range for training
    start_date: datetime = datetime(2017, 1, 1)
    end_date: datetime = datetime(2020, 12, 31)
    val_start_date: datetime = datetime(2021, 1, 1)
    val_end_date: datetime = datetime(2021, 12, 31)
    
    # Forecast hours to use
    forecast_hours: List[int] = field(default_factory=lambda: [12, 15, 18, 21, 24, 27, 30, 33, 36])
    
    # Variables
    target_variable: str = "t2m"
    
    # NEW: Control whether to use dynamic predictors
    USE_DYNAMIC_PREDICTORS: bool = False  # Set to False to disable dynamic predictors
    
    # Dynamic predictors from WRF (only used if USE_DYNAMIC_PREDICTORS is True)
    dynamic_predictors: List[str] = field(default_factory=lambda: ["t", "r", "tcc"])
    
    pressure_levels: List[int] = field(default_factory=lambda: [2, 5, 7, 10, 20, 30, 50, 70, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300])
    
    # Static predictors
    static_predictors: List[str] = field(default_factory=lambda: [
        #"DEM_d03.grib2"
        #"Land_Cover.grib2", 
        #"SoilType_0-5cm_mean.grib2"
    ])
    
    # Data specifications
    grid_size: Tuple[int, int] = (2, 2)  # km
    input_shape: Tuple[int, int] = (522, 543)  # Adjust based on your domain
    
@dataclass
class ModelConfig:
    # Reslim architecture parameters
    embed_dim: int = 64
    num_heads: int = 4
    num_layers: int = 4
    mlp_ratio: float = 2.0
    patch_size: int = 8
    dropout: float = 0.1
    
    # TILES parameters
    tile_size: int = 256
    tile_overlap: int = 16
    
    # Adaptive compression
    use_adaptive_compression: bool = True
    compression_threshold: float = 0.1
    
    # Residual path
    residual_conv_channels: List[int] = field(default_factory=lambda: [16, 32, 64])
    
@dataclass
class TrainingConfig:
    # Training parameters
    batch_size: int = 4  # Adjust based on GPU memory
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    epochs: int = 250
    warmup_epochs: int = 5
    
    # Loss weights
    mse_weight: float = 1.0
    gradient_penalty_weight: float = 0.1  # For spatial consistency
    
    # Optimizer
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    
    # Mixed precision
    use_amp: bool = True
    
    # Checkpointing
    checkpoint_dir: str = "./RESULTS/ORBIT2/checkpoints"
    save_frequency: int = 1
    
    # Logging
    log_dir: str = "./RESULTS/ORBIT2/logs"
    log_frequency: int = 100

@dataclass
class Config:
    # Option to control resuming from checkpoint
    # Set to False if you want to start fresh training
    RESUME_FROM_CHECKPOINT = True

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    # Device
    device: str = "cuda"
    num_workers: int = 0
    
    # Reproducibility
    seed: int = 42
