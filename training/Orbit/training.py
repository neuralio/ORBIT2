import os
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
from datetime import datetime
import json
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import Config
from model_architecture import DownscalingModel
from data_preprocessing import create_dataloaders
from normalization_utils import Normalizer
from accelerate import Accelerator

class Trainer:
    def __init__(self, config: Config, resume: bool = True):
        # Initialize accelerator FIRST
        self.accelerator = Accelerator(mixed_precision='fp16' if config.training.use_amp else 'no')
    
        self.config = config
        self.device = self.accelerator.device  # Use accelerator device
        
        # Set viz_dir for all processes (but only create directories on main)
        self.viz_dir = os.path.join(self.config.training.log_dir, 'visualizations')
        
        # Initialize logging (only on main process)
        if self.accelerator.is_main_process:
            self.setup_logging()

        # Create model
        self.model = DownscalingModel(config)
        
        # Count parameters
        if self.accelerator.is_main_process:
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"Total parameters: {total_params:,}")
            print(f"Trainable parameters: {trainable_params:,}")
        
        # Create optimizer and scheduler
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.training.epochs,
            eta_min=1e-6
        )      

        # Check for existing checkpoint and normalizer
        latest_checkpoint = os.path.join(config.training.checkpoint_dir, 'latest.pt')
        normalizer_path = os.path.join(config.training.checkpoint_dir, 'normalizer.pkl')
        
        # Load or create normalizer BEFORE creating dataloaders
        if resume and os.path.exists(normalizer_path):
            # Load existing normalizer
            self.normalizer = Normalizer()
            self.normalizer.load(normalizer_path)
            if self.accelerator.is_main_process:
                print("Loaded existing normalizer")
        else:
            # Will be computed by the dataset
            self.normalizer = None
            
        # Create dataloaders with the normalizer
        self.train_loader, self.val_loader, computed_normalizer = create_dataloaders(config, self.normalizer)
        
        # If normalizer was computed by dataset, save it
        if self.normalizer is None:
            self.normalizer = computed_normalizer
            if self.accelerator.is_main_process:
                if resume:
                    print("\nNo normalizer found, computing new one.")
                self.normalizer.save(normalizer_path)
                print("Computed and saved new normalizer.")
        
        # IMPORTANT: Synchronize all processes before proceeding
        self.accelerator.wait_for_everyone()

        # Prepare everything with accelerator
        self.model, self.optimizer, self.scheduler, self.train_loader, self.val_loader = self.accelerator.prepare(
            self.model, 
            self.optimizer, 
            self.scheduler, 
            self.train_loader, 
            self.val_loader
        )

        # Initialize training state
        self.start_epoch = 1
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        
        # Resume from checkpoint if it exists
        if resume and os.path.exists(latest_checkpoint):
            if self.accelerator.is_main_process:
                print(f"\nFound existing checkpoint at {latest_checkpoint}")
            self.resume_from_checkpoint(latest_checkpoint)
        
        # Synchronize after loading checkpoint
        self.accelerator.wait_for_everyone()
                
    def setup_logging(self):
        """Setup logging directories"""
        os.makedirs(self.config.training.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.training.log_dir, exist_ok=True)
        
        # Create visualization directory
        os.makedirs(self.viz_dir, exist_ok=True)
        
        # Save configuration
        config_path = os.path.join(self.config.training.log_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(vars(self.config), f, indent=4, default=str)
        
    def train_epoch(self, epoch: int):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        all_predictions = []
        all_targets_original = []

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.config.training.epochs}", 
                disable=not self.accelerator.is_local_main_process)
        
        for batch_idx, batch in enumerate(pbar):
            inputs = batch['input']
            targets = batch['target']
            targets_original = batch['target_original']
            
            self.optimizer.zero_grad()

            # Forward pass with autocast
            with self.accelerator.autocast():
                outputs = self.model(inputs)
                # FIX: Use unwrap_model to access compute_loss
                loss, _ = self.accelerator.unwrap_model(self.model).compute_loss(outputs, targets)
                
            self.accelerator.backward(loss)
            self.optimizer.step()
            
            # Collect for metrics (every 10 batches to save memory)
            if batch_idx % 10 == 0:
                all_predictions.append(outputs.detach())
                all_targets_original.append(targets_original.detach())

            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix(loss=loss.item())
            
            # Create sample visualization every N batches (ONLY ON MAIN PROCESS)
            if batch_idx % self.config.training.log_frequency == 0 and batch_idx > 0:
                if self.accelerator.is_main_process:
                    self.visualize_predictions(inputs, 
                                               outputs, 
                                               targets, 
                                               targets_original, 
                                               epoch, 
                                               batch_idx)
        
        # Compute metrics on collected samples
        if all_predictions:
            pred_sample = torch.cat(all_predictions)
            target_orig_sample = torch.cat(all_targets_original)
            
            train_metrics = self.compute_metrics(pred_sample, target_orig_sample, 'train')
        else:
            train_metrics = {}
        
        return total_loss / num_batches, train_metrics
    
    def validate(self, epoch: int = None):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        all_predictions = []
        all_targets_original = []

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation",
                    disable=not self.accelerator.is_local_main_process)
            
            for batch_idx, batch in enumerate(pbar):
                inputs = batch['input']
                targets = batch['target']
                targets_original = batch['target_original']
                    
                with self.accelerator.autocast():
                    outputs = self.model(inputs)
                    # FIX: Use unwrap_model to access compute_loss
                    loss, _ = self.accelerator.unwrap_model(self.model).compute_loss(outputs, targets)
                
                # Collect all predictions for metrics
                all_predictions.append(outputs.detach())
                all_targets_original.append(targets_original.detach())
                
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix(loss=loss.item())
                
                # Visualize first validation batch (ONLY ON MAIN PROCESS)
                if batch_idx == 0 and epoch is not None:
                    if self.accelerator.is_main_process:  # ADD THIS CHECK
                        self.visualize_predictions(inputs, 
                                                   outputs, 
                                                   targets, 
                                                   targets_original, 
                                                   epoch, 
                                                   batch_idx, 
                                                   mode='val')

        # Compute metrics
        if all_predictions:
            pred_all = torch.cat(all_predictions)
            target_orig_all = torch.cat(all_targets_original)
            
            val_metrics = self.compute_metrics(pred_all, target_orig_all, 'val')
        else:
            val_metrics = {}

        avg_val_loss = total_loss / num_batches
        
        return avg_val_loss, val_metrics
    
    def compute_metrics(self, predictions, targets_original, mode='train'):
        """Compute weather-specific metrics"""
        
        # Denormalize predictions for metric computation
        pred_denorm = self.normalizer.inverse_transform(
            predictions.cpu().detach().numpy(), 'wrf_t2m'
        )
        target_denorm = targets_original.cpu().numpy()
        
        # Flatten for easier computation
        pred_flat = pred_denorm.flatten()
        target_flat = target_denorm.flatten()
        
        # Compute metrics and convert to Python types
        rmse = float(np.sqrt(np.mean((pred_flat - target_flat) ** 2)))
        mae = float(np.mean(np.abs(pred_flat - target_flat)))
        bias = float(np.mean(pred_flat - target_flat))
        
        # Correlation coefficient with NaN handling
        try:
            corr = np.corrcoef(pred_flat, target_flat)[0, 1]
            if np.isnan(corr):
                corr = 0.0
            else:
                corr = float(corr)
        except:
            corr = 0.0
        
        # Percentage within thresholds
        within_1K = float(np.mean(np.abs(pred_flat - target_flat) < 1.0) * 100)
        within_2K = float(np.mean(np.abs(pred_flat - target_flat) < 2.0) * 100)
        
        return {
            f'{mode}_rmse': rmse,
            f'{mode}_mae': mae, 
            f'{mode}_bias': bias,
            f'{mode}_correlation': corr,
            f'{mode}_within_1K': within_1K,
            f'{mode}_within_2K': within_2K
        }

    def visualize_predictions(self, inputs, outputs, targets, targets_original, epoch, batch_idx, mode='train'):
        """Create visualization of predictions vs targets"""
        # Denormalize outputs and targets for visualization
        output_denorm = self.normalizer.inverse_transform(
            outputs[0].cpu().detach().numpy(), 'wrf_t2m'
        )
        target_denorm = targets_original[0].cpu().numpy()  # Already in original scale
        
        # Get GFS input (denormalize)
        input_gfs = self.normalizer.inverse_transform(
            inputs[0, 0].cpu().numpy(), 'gfs_t2m'
        )
        
        # Create figure
        fig = plt.figure(figsize=(15, 10))
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # GFS Input
        ax1 = fig.add_subplot(gs[0, 0])
        im1 = ax1.imshow(np.fliplr(np.flip(input_gfs)), cmap='RdBu_r', aspect='equal')
        ax1.set_title('GEFS Input (50km)', fontsize=12)
        plt.colorbar(im1, ax=ax1, label='Temperature (K)')
        
        # WRF Target
        ax2 = fig.add_subplot(gs[0, 1])
        im2 = ax2.imshow(np.fliplr(np.flip(target_denorm)), cmap='RdBu_r', aspect='equal')
        ax2.set_title('WRF Target (2km)', fontsize=12)
        plt.colorbar(im2, ax=ax2, label='Temperature (K)')
        
        # Model Output
        ax3 = fig.add_subplot(gs[0, 2])
        im3 = ax3.imshow(np.fliplr(np.flip(output_denorm)), cmap='RdBu_r', aspect='equal')
        ax3.set_title('Model Output (2km)', fontsize=12)
        plt.colorbar(im3, ax=ax3, label='Temperature (K)')
        
        # Error map
        ax4 = fig.add_subplot(gs[1, 0])
        error = output_denorm - target_denorm
        im4 = ax4.imshow(np.fliplr(np.flip(error)), cmap='RdBu_r', aspect='equal', 
                         vmin=-5, vmax=5)
        ax4.set_title('Error (Output - Target)', fontsize=12)
        plt.colorbar(im4, ax=ax4, label='Temperature Error (K)')
        
        # Error histogram
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.hist(error.flatten(), bins=50, density=True, alpha=0.7, color='blue', edgecolor='black')
        ax5.set_xlabel('Error (K)')
        ax5.set_ylabel('Density')
        ax5.set_title(f'Error Distribution\nRMSE: {np.sqrt(np.mean(error**2)):.3f} K')
        ax5.grid(True, alpha=0.3)
        
        # Scatter plot
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.scatter(target_denorm.flatten()[::100], output_denorm.flatten()[::100], 
                   alpha=0.5, s=1, color='blue')
        min_val = min(target_denorm.min(), output_denorm.min())
        max_val = max(target_denorm.max(), output_denorm.max())
        ax6.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')
        ax6.set_xlabel('Target Temperature (K)')
        ax6.set_ylabel('Predicted Temperature (K)')
        ax6.set_title('Prediction vs Target')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        plt.suptitle(f'{mode.capitalize()} - Epoch {epoch}, Batch {batch_idx}', fontsize=14)
        
        # Save figure
        filename = f'{mode}_epoch{epoch:03d}_batch{batch_idx:04d}.png'
        filepath = os.path.join(self.viz_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_training_history(self, epoch):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Loss plot
        ax1.plot(self.train_losses, label='Train Loss', linewidth=2)
        ax1.plot(self.val_losses, label='Val Loss', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')
        
        # Learning rate plot
        ax2.plot(self.learning_rates, linewidth=2, color='green')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Learning Rate')
        ax2.set_title('Learning Rate Schedule')
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')
        
        plt.tight_layout()
        filepath = os.path.join(self.viz_dir, f'training_history_epoch{epoch:03d}.png')
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
    
    def resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from a checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Handle state dict - check if we need to add/remove 'module.' prefix
        state_dict = checkpoint['model_state_dict']
        
        # Get current model state dict keys
        model_state_dict = self.model.state_dict()
        model_keys = list(model_state_dict.keys())
        checkpoint_keys = list(state_dict.keys())
        
        # Check if there's a mismatch in module prefix
        model_has_module = model_keys[0].startswith('module.') if model_keys else False
        checkpoint_has_module = checkpoint_keys[0].startswith('module.') if checkpoint_keys else False
        
        # Fix the state dict if there's a mismatch
        if model_has_module and not checkpoint_has_module:
            # Add module prefix to checkpoint state dict
            if self.accelerator.is_main_process:
                print("Adding 'module.' prefix to checkpoint state dict (single-GPU -> multi-GPU)")
            new_state_dict = {}
            for k, v in state_dict.items():
                new_state_dict[f'module.{k}'] = v
            state_dict = new_state_dict
        elif not model_has_module and checkpoint_has_module:
            # Remove module prefix from checkpoint state dict
            if self.accelerator.is_main_process:
                print("Removing 'module.' prefix from checkpoint state dict (multi-GPU -> single-GPU)")
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    new_state_dict[k[7:]] = v  # Remove 'module.' prefix
                else:
                    new_state_dict[k] = v
            state_dict = new_state_dict
        
        # Load model state
        self.model.load_state_dict(state_dict)
        if self.accelerator.is_main_process:
            print(f"Loaded model state from epoch {checkpoint['epoch']}")
        
        # Load optimizer state
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.accelerator.is_main_process:
            print("Loaded optimizer state")
        
        # Load scheduler state
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if self.accelerator.is_main_process:
            print("Loaded scheduler state")
        
        # Load training history
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.learning_rates = checkpoint.get('learning_rates', [])
        if self.accelerator.is_main_process:
            print(f"Loaded training history: {len(self.train_losses)} epochs")
        
        # Set start epoch and best loss
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_val_loss = checkpoint.get('val_loss', float('inf'))

        if self.accelerator.is_main_process:        
            print(f"Resuming training from epoch {self.start_epoch}")
            print(f"Best validation loss so far: {self.best_val_loss:.4f}")
    
    def save_checkpoint(self, epoch: int, val_loss: float):
        """Save model checkpoint"""
        if self.accelerator.is_main_process:
            # Get the unwrapped model state dict (without 'module.' prefix if using DDP)
            model_to_save = self.accelerator.unwrap_model(self.model)
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),  # This will always save without 'module.' prefix
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'val_loss': val_loss,
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'learning_rates': self.learning_rates,
                'config': self.config
            }
                    
            # Save latest checkpoint
            path = os.path.join(self.config.training.checkpoint_dir, 'latest.pt')
            torch.save(checkpoint, path)
            
            # Save best checkpoint
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_path = os.path.join(self.config.training.checkpoint_dir, 'best.pt')
                torch.save(checkpoint, best_path)
                print(f"New best model saved with validation loss: {val_loss:.4f}")
            
            # Save periodic checkpoint
            # if epoch % self.config.training.save_frequency == 0:
            #     epoch_path = os.path.join(self.config.training.checkpoint_dir, f'epoch_{epoch}.pt')
            #     torch.save(checkpoint, epoch_path)
    
    def train(self):
        """Main training loop"""
        if self.accelerator.is_main_process:
            if self.start_epoch > 1:
                print(f"\nResuming training from epoch {self.start_epoch}...")
            else:
                print("\nStarting training...")
        
        for epoch in range(self.start_epoch, self.config.training.epochs + 1):
            # Train
            train_loss, train_metrics = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_metrics = self.validate(epoch)
            self.val_losses.append(val_loss)
            
            # Track learning rate
            self.learning_rates.append(self.optimizer.param_groups[0]['lr'])
            
            # Update scheduler
            self.scheduler.step()
            
            # Save checkpoint
            self.save_checkpoint(epoch, val_loss)
            
            # Plot training history
            if epoch % 5 == 0:  # Plot every 5 epochs
                if self.accelerator.is_main_process:
                    self.plot_training_history(epoch)
            
            # Print epoch summary
            if self.accelerator.is_main_process:
                print(f"Epoch {epoch}/{self.config.training.epochs}")
                print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
                print(f"  Train RMSE: {train_metrics.get('train_rmse', 0):.3f} | Val RMSE: {val_metrics.get('val_rmse', 0):.3f}")
                print(f"  Val Correlation: {val_metrics.get('val_correlation', 0):.3f}")
                print(f"  Val Within 1K: {val_metrics.get('val_within_1K', 0):.1f}%")
                print(f"  Val Within 2K: {val_metrics.get('val_within_2K', 0):.1f}%")
                print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
                # Save metrics to file
                metrics = {
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'learning_rate': self.optimizer.param_groups[0]['lr'],
                    **train_metrics, 
                    **val_metrics    
                }
                metrics_path = os.path.join(self.config.training.log_dir, f'metrics_epoch{epoch:03d}.json')
                with open(metrics_path, 'w') as f:
                    json.dump(metrics, f, indent=4)
            
        if self.accelerator.is_main_process:
            print("\nTraining completed!")
            # Final visualization
            self.plot_training_history(self.config.training.epochs)
