import os
import torch
import numpy as np
import random
from datetime import datetime

from config import Config
from training import Trainer

def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    # Initialize configuration
    config = Config()
    
    # Set random seed
    set_seed(config.seed)
    
    # Print configuration
    print("Configuration:")
    print("=" * 50)
    print(f"Data path (GFS): {config.data.gfs_base_path}")
    print(f"Data path (WRF): {config.data.wrf_base_path}")
    print(f"Training period: {config.data.start_date} to {config.data.end_date}")
    print(f"Validation period: {config.data.val_start_date} to {config.data.val_end_date}")
    print(f"Model: Reslim with {config.model.num_layers} layers, {config.model.embed_dim} dim")
    print(f"TILES: {config.model.tile_size}x{config.model.tile_size} with {config.model.tile_overlap} overlap")
    print(f"Batch size: {config.training.batch_size}")
    print(f"Learning rate: {config.training.learning_rate}")
    print(f"Epochs: {config.training.epochs}")
    print(f"Resume from checkpoint: {config.RESUME_FROM_CHECKPOINT}")
    print("=" * 50)
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This code requires a GPU.")
    
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Update config paths (you need to set these to your actual paths)
    # config.data.gfs_base_path = "/your/actual/path/to/gfs"
    # config.data.wrf_base_path = "/your/actual/path/to/wrf"
    # config.data.static_predictors_path = "/your/actual/path/to/static"
    
    # Create trainer and start training
    trainer = Trainer(config, resume=config.RESUME_FROM_CHECKPOINT)
    trainer.train()
    
if __name__ == "__main__":
    main()
