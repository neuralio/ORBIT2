#!/bin/bash

# Navigate to project directory
cd ./training

# Activate env
conda init bash
source ~/.bashrc
conda activate hyperlocal

# --- Multi-GPU Training ---
echo "==============================================="
echo "Starting multi-GPU training"
echo "==============================================="

# Enhanced environment variables for debugging and stability
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=INFO                          # Enable detailed NCCL logging
export NCCL_TIMEOUT=7200                        # 2 hours timeout

# PyTorch distributed settings
export TORCH_DISTRIBUTED_DEBUG=DETAIL          # Enable detailed distributed logging
export CUDA_LAUNCH_BLOCKING=1                  # For debugging CUDA errors TOO SLOW FOR TRAINING

echo "==============================================="
echo "Starting training..."
echo "==============================================="

NUM_GPUS=4

echo "Parsed NUM_GPUS: $NUM_GPUS"

# Execute script
python Orbit/main.py

echo "==============================================="
echo "Training completed with exit code: $?"
echo "==============================================="


