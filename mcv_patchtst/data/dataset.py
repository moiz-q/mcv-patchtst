"""PyTorch Dataset for time series forecasting with MCV-PatchTST."""

from typing import Tuple, List, Optional
import numpy as np
import torch
from torch.utils.data import Dataset


class TimeSeriesDataset(Dataset):
    """PyTorch dataset for time series forecasting.
    
    Creates sliding window samples from time series data for training
    MCV-PatchTST and other forecasting models.
    
    Attributes:
        data: Normalized time series data of shape (T, C)
        lookback: Number of historical steps (L)
        horizon: Number of future steps to predict (H)
        stride: Step size for sliding window
        n_samples: Total number of samples
    """
    
    def __init__(
        self,
        data: np.ndarray,
        lookback: int = 96,
        horizon: int = 24,
        stride: int = 1,
        patch_sizes: Optional[List[int]] = None
    ):
        """Initialize TimeSeriesDataset.
        
        Args:
            data: Normalized time series data of shape (T, C) where T is time steps
                  and C is number of channels/features
            lookback: Number of historical steps (L)
            horizon: Number of future steps to predict (H)
            stride: Step size for sliding window (default 1)
            patch_sizes: Optional list of patch sizes for validation
            
        Raises:
            ValueError: If data shape is invalid, lookback/horizon are non-positive,
                       or patch sizes are incompatible with lookback window
        """
        # Validate data shape
        if data.ndim != 2:
            raise ValueError(f"Data must be 2D array of shape (T, C), got shape {data.shape}")
        
        if data.shape[0] == 0:
            raise ValueError("Data cannot be empty (T=0)")
        
        if data.shape[1] == 0:
            raise ValueError("Data must have at least one channel (C=0)")
        
        # Validate lookback and horizon
        if lookback <= 0:
            raise ValueError(f"Lookback must be positive, got {lookback}")
        
        if horizon <= 0:
            raise ValueError(f"Horizon must be positive, got {horizon}")
        
        if stride <= 0:
            raise ValueError(f"Stride must be positive, got {stride}")
        
        # Validate patch size compatibility with lookback window
        if patch_sizes is not None:
            for patch_size in patch_sizes:
                if patch_size <= 0:
                    raise ValueError(f"Patch size must be positive, got {patch_size}")
                if patch_size > lookback:
                    raise ValueError(
                        f"Patch size {patch_size} is larger than lookback window {lookback}. "
                        f"Patch sizes must be <= lookback."
                    )
                if lookback % patch_size != 0:
                    # This is a warning case - patches may not evenly divide
                    # but we allow it as the model can handle partial patches
                    pass
        
        self.data = data
        self.lookback = lookback
        self.horizon = horizon
        self.stride = stride
        self.patch_sizes = patch_sizes
        
        # Calculate number of samples
        total_length = data.shape[0]
        min_required = lookback + horizon
        
        if total_length < min_required:
            raise ValueError(
                f"Data length {total_length} is too short for lookback={lookback} "
                f"and horizon={horizon}. Need at least {min_required} time steps."
            )
        
        # Number of valid starting positions
        self.n_samples = (total_length - min_required) // stride + 1
    
    def __len__(self) -> int:
        """Return number of samples.
        
        Returns:
            Number of sliding window samples available
        """
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (input, target) pair.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (input, target) tensors:
            - input: Shape (C, L) - channels first for model compatibility
            - target: Shape (C, H) - channels first for model compatibility
            
        Raises:
            IndexError: If idx is out of bounds
        """
        if idx < 0 or idx >= self.n_samples:
            raise IndexError(f"Index {idx} out of bounds for dataset with {self.n_samples} samples")
        
        # Calculate starting position
        start_idx = idx * self.stride
        
        # Extract input window: (L, C)
        input_data = self.data[start_idx:start_idx + self.lookback]
        
        # Extract target window: (H, C)
        target_start = start_idx + self.lookback
        target_data = self.data[target_start:target_start + self.horizon]
        
        # Transpose to (C, L) and (C, H) for model compatibility
        input_tensor = torch.tensor(input_data.T, dtype=torch.float32)
        target_tensor = torch.tensor(target_data.T, dtype=torch.float32)
        
        return input_tensor, target_tensor
    
    @property
    def n_channels(self) -> int:
        """Return number of channels/features."""
        return self.data.shape[1]
    
    @property
    def input_shape(self) -> Tuple[int, int]:
        """Return shape of input samples (C, L)."""
        return (self.n_channels, self.lookback)
    
    @property
    def target_shape(self) -> Tuple[int, int]:
        """Return shape of target samples (C, H)."""
        return (self.n_channels, self.horizon)
