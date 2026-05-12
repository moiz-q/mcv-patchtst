"""Prediction head module for MCV-PatchTST.

This module implements the prediction head that takes encoded representations
from the Transformer encoder and produces forecasts for the specified horizon.
It flattens patch representations and applies a linear projection to generate
predictions for all channels.
"""

import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    """Linear prediction head for forecasting.
    
    Takes encoded representations from the Transformer encoder, flattens the
    patch dimension, and applies a linear projection to produce forecasts
    for the specified horizon H.
    
    Args:
        d_model: Model dimension (default 128)
        n_patches: Number of patches from the encoder (default 6)
        horizon: Forecast horizon H - number of future steps to predict (default 24)
    """
    
    def __init__(
        self,
        d_model: int = 128,
        n_patches: int = 6,
        horizon: int = 24
    ):
        super().__init__()
        
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        
        # Input dimension after flattening: n_patches * d_model
        self.flatten_dim = n_patches * d_model
        
        # Linear projection from flattened representation to horizon
        self.projection = nn.Linear(self.flatten_dim, horizon)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through prediction head.
        
        Flattens patch representations and projects to forecast horizon.
        
        Args:
            x: Encoded representations of shape (batch, channels, n_patches, d_model)
            
        Returns:
            predictions: Forecasts of shape (batch, channels, horizon)
        """
        batch, channels, n_patches, d_model = x.shape
        
        # Flatten patch and model dimensions: (batch, channels, n_patches, d_model) -> (batch, channels, n_patches * d_model)
        x_flat = x.view(batch, channels, n_patches * d_model)
        
        # Apply linear projection to each channel independently
        # (batch, channels, n_patches * d_model) -> (batch, channels, horizon)
        predictions = self.projection(x_flat)
        
        return predictions
