import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import math
from typing import Tuple, Optional, List

# [Keep all the existing classes unchanged: AdaptiveSpatialCompression, TILES, MultiHeadAttention, TransformerBlock, ResidualConvPath]
class AdaptiveSpatialCompression(nn.Module):
    """Adaptive spatial compression based on local feature density"""
    def __init__(self, threshold: float = 0.1):
        super().__init__()
        self.threshold = threshold
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compress spatial dimensions adaptively
        Returns compressed tensor and compression mask
        """
        B, C, H, W = x.shape
        
        # Compute local feature density using gradient magnitude
        grad_x = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        grad_y = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        
        # Pad gradients
        grad_x = F.pad(grad_x, (0, 1, 0, 0))
        grad_y = F.pad(grad_y, (0, 0, 0, 1))
        
        # Compute magnitude
        magnitude = torch.sqrt(grad_x**2 + grad_y**2).mean(dim=1, keepdim=True)
        
        # For now, return original (can implement quad-tree later)
        return x, magnitude

class TILES(nn.Module):
    """Tile-wise processing for handling large images"""
    def __init__(self, tile_size: int = 256, overlap: int = 32):
        super().__init__()
        self.tile_size = tile_size
        self.overlap = overlap
        
    def tile_image(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Split image into overlapping tiles"""
        B, C, H, W = x.shape
        tiles = []
        
        stride = self.tile_size - self.overlap
        
        for i in range(0, H - self.overlap, stride):
            for j in range(0, W - self.overlap, stride):
                tile = x[:, :, 
                        i:min(i + self.tile_size, H),
                        j:min(j + self.tile_size, W)]
                tiles.append(tile)
                
        return tiles
    
    def merge_tiles(self, tiles: List[torch.Tensor], original_shape: Tuple[int, ...]) -> torch.Tensor:
        """Merge tiles back to full image"""
        B, C, H, W = original_shape
        output = torch.zeros(original_shape, device=tiles[0].device)
        counts = torch.zeros((B, 1, H, W), device=tiles[0].device)
        
        stride = self.tile_size - self.overlap
        tile_idx = 0
        
        for i in range(0, H - self.overlap, stride):
            for j in range(0, W - self.overlap, stride):
                tile = tiles[tile_idx]
                h, w = tile.shape[2:]
                
                output[:, :, i:i+h, j:j+w] += tile
                counts[:, :, i:i+h, j:j+w] += 1
                
                tile_idx += 1
                
        # Average overlapping regions
        output = output / (counts + 1e-8)
        
        return output

class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        
        return x

class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x  

class ResidualConvPath(nn.Module):
    """Residual convolutional path for upsampling"""
    def __init__(self, in_channels: int, channels: List[int]):
        super().__init__()
        
        if not channels:
            self.conv_path = nn.Identity()
            self.final_conv = nn.Conv2d(in_channels, 1, 1)
            return
        
        layers = []
        prev_channels = in_channels
        
        for ch in channels:
            layers.extend([
                nn.Conv2d(prev_channels, ch, 3, padding=1),
                nn.BatchNorm2d(ch),
                nn.ReLU(),
            ])
            prev_channels = ch
            
        self.conv_path = nn.Sequential(*layers)
        self.final_conv = nn.Conv2d(prev_channels, 1, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_path(x)
        return self.final_conv(x)

class Reslim(nn.Module):
    """Residual Slim ViT for downscaling"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Calculate input channels based on predictors - UPDATED to handle USE_DYNAMIC_PREDICTORS
        self.in_channels = 1  # GFS t2m
        self.in_channels += len(config.data.static_predictors)  # Static predictors
        
        # Only count dynamic predictors if USE_DYNAMIC_PREDICTORS is True
        if config.data.USE_DYNAMIC_PREDICTORS:
            # Count channels for dynamic predictors
            for pred in config.data.dynamic_predictors:
                if pred in ['t', 'r']:  # Variables at pressure levels
                    self.in_channels += len(config.data.pressure_levels)
                else:  # Surface variables (like 'tcc')
                    self.in_channels += 1
            print(f"Model expecting {self.in_channels} input channels (with dynamic predictors)")
        else:
            print(f"Model expecting {self.in_channels} input channels (without dynamic predictors)")
        
        # Adaptive compression
        self.compression = AdaptiveSpatialCompression(config.model.compression_threshold)
        
        # TILES for sequence handling
        self.tiles = TILES(config.model.tile_size, config.model.tile_overlap)
        
        # Main ViT path
        self.patch_embed = nn.Conv2d(
            self.in_channels, 
            config.model.embed_dim,
            kernel_size=config.model.patch_size,
            stride=config.model.patch_size
        )
        
        # Ensure tile_size is divisible by patch_size
        if config.model.tile_size % config.model.patch_size != 0:
            raise ValueError(f"tile_size ({config.model.tile_size}) must be divisible by patch_size ({config.model.patch_size})")
        
        # Calculate patches per tile
        self.patches_per_tile_h = config.model.tile_size // config.model.patch_size
        self.patches_per_tile_w = config.model.tile_size // config.model.patch_size
        self.patches_per_tile = self.patches_per_tile_h * self.patches_per_tile_w
        
        # Positional embedding sized for tiles
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.patches_per_tile, config.model.embed_dim)
        )
        
        print(f"Patches per tile: {self.patches_per_tile_h}×{self.patches_per_tile_w} = {self.patches_per_tile}")
                
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                config.model.embed_dim,
                config.model.num_heads,
                config.model.mlp_ratio,
                config.model.dropout
            ) for _ in range(config.model.num_layers)
        ])
        
        self.norm = nn.LayerNorm(config.model.embed_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(config.model.embed_dim, config.model.embed_dim * 4),
            nn.GELU(),
            nn.Linear(config.model.embed_dim * 4, config.model.patch_size ** 2)
        )
        
        # Residual convolutional path
        self.residual_path = ResidualConvPath(
            self.in_channels,
            config.model.residual_conv_channels
        )
        
    def forward_vit(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ViT"""
        B, C, H, W = x.shape
        
        # Patch embedding
        x = self.patch_embed(x)
        h_patches, w_patches = x.shape[2], x.shape[3]
        x = rearrange(x, 'b c h w -> b (h w) c')
        
        # Add positional embedding - handle any number of patches
        n_patches = x.shape[1]
        if n_patches <= self.patches_per_tile:
            # Use subset of positional embedding
            pos_embed = self.pos_embed[:, :n_patches, :]
        else:
            # Interpolate positional embedding for larger patches
            pos_embed = F.interpolate(
                self.pos_embed.transpose(1, 2), 
                size=n_patches, 
                mode='linear', 
                align_corners=False
            ).transpose(1, 2)
        
        x = x + pos_embed
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
            
        x = self.norm(x)
        x = self.decoder(x)
        
        # Reshape back - use actual patch dimensions
        x = rearrange(x, 'b (h w) (p1 p2) -> b 1 (h p1) (w p2)', 
                    h=h_patches, w=w_patches, 
                    p1=self.config.model.patch_size, p2=self.config.model.patch_size)
        
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
       
        # Adaptive compression (optional)
        if self.config.model.use_adaptive_compression:
            x_compressed, density = self.compression(x)
        else:
            x_compressed = x
            
        # Residual path
        residual = self.residual_path(x_compressed)
        
        # Tile processing for main path
        tiles = self.tiles.tile_image(x_compressed)
        processed_tiles = []

        for tile in tiles:
            # Process each tile through ViT
            tile_out = self.forward_vit(tile)
            processed_tiles.append(tile_out)
            
        # Merge tiles
        main_out = self.tiles.merge_tiles(processed_tiles, (B, 1, H, W))
        
        # Combine main and residual paths
        output = main_out + residual
        
        return output.squeeze(1)  # Remove channel dimension for single output

class DownscalingModel(nn.Module):
    """Complete downscaling model with loss computation"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.reslim = Reslim(config)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reslim(x)
    
    def compute_loss(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """Compute loss with spatial consistency term"""
        # MSE loss
        mse_loss = F.mse_loss(pred, target)
        
        # Gradient penalty for spatial consistency
        pred_dx = torch.abs(pred[:, 1:, :] - pred[:, :-1, :])
        pred_dy = torch.abs(pred[:, :, 1:] - pred[:, :, :-1])
        target_dx = torch.abs(target[:, 1:, :] - target[:, :-1, :])
        target_dy = torch.abs(target[:, :, 1:] - target[:, :, :-1])
        
        grad_loss = F.mse_loss(pred_dx, target_dx) + F.mse_loss(pred_dy, target_dy)
        
        # Total loss
        total_loss = (self.config.training.mse_weight * mse_loss + 
                     self.config.training.gradient_penalty_weight * grad_loss)
        
        return total_loss, {
            'total_loss': total_loss.item(),
            'mse_loss': mse_loss.item(),
            'grad_loss': grad_loss.item()
        }
