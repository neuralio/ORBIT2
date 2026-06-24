import numpy as np
import pickle
import os
from typing import Dict, Tuple

class Normalizer:
    """Handle normalization of weather data"""
    
    def __init__(self):
        self.stats = {}
        
    def fit(self, data: np.ndarray, name: str) -> np.ndarray:
        """Compute normalization statistics and transform data"""
        mean = np.mean(data)
        std = np.std(data)
        
        # Store statistics
        self.stats[name] = {
            'mean': mean,
            'std': std,
            'min': np.min(data),
            'max': np.max(data)
        }
        
        # Normalize
        normalized = (data - mean) / (std + 1e-8)
        
        return normalized
    
    def transform(self, data: np.ndarray, name: str) -> np.ndarray:
        """Transform data using stored statistics"""
        if name not in self.stats:
            raise ValueError(f"No normalization statistics found for {name}")
            
        mean = self.stats[name]['mean']
        std = self.stats[name]['std']
        
        normalized = (data - mean) / (std + 1e-8)
        
        return normalized
    
    def inverse_transform(self, data: np.ndarray, name: str) -> np.ndarray:
        """Inverse transform normalized data back to original scale"""
        if name not in self.stats:
            raise ValueError(f"No normalization statistics found for {name}")
            
        mean = self.stats[name]['mean']
        std = self.stats[name]['std']
        
        original = (data * (std + 1e-8)) + mean
        
        return original
    
    def save(self, path: str):
        """Save normalization statistics"""
        with open(path, 'wb') as f:
            pickle.dump(self.stats, f)
        print(f"Saved normalization statistics to {path}")
        
    def load(self, path: str):
        """Load normalization statistics"""
        with open(path, 'rb') as f:
            self.stats = pickle.load(f)
        print(f"Loaded normalization statistics from {path}")
        
    def print_stats(self):
        """Print all normalization statistics"""
        print("\nNormalization Statistics:")
        print("-" * 50)
        for name, stats in self.stats.items():
            print(f"{name}:")
            print(f"  Mean: {stats['mean']:.3f}")
            print(f"  Std:  {stats['std']:.3f}")
            print(f"  Min:  {stats['min']:.3f}")
            print(f"  Max:  {stats['max']:.3f}")
