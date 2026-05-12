"""Baseline models for comparison with MCV-PatchTST.

This module implements baseline models for benchmarking:
1. PersistenceBaseline: Predicts last observed value for all horizon steps
2. VanillaPatchTST: Standard PatchTST with single fixed patch size
3. LSTMBaseline: 2-layer LSTM with 128 hidden units

These baselines are used to evaluate the performance improvements
of MCV-PatchTST over established methods.
"""

import torch
import torch.nn as nn
from typing import Optional


class PersistenceBaseline:
    """Persistence baseline that predicts last observed value.
    
    This is the simplest baseline that repeats the last observed value
    for all horizon steps. It serves as a lower bound for forecasting
    performance.
    
    Note: This is not an nn.Module since it has no learnable parameters.
    """
    
    def predict(self, x: torch.Tensor, horizon: int) -> torch.Tensor:
        """Predict by repeating last observed value.
        
        Args:
            x: Input sequence of shape (batch, channels, lookback)
            horizon: Number of future steps to predict (H)
            
        Returns:
            predictions: Forecasts of shape (batch, channels, horizon)
                where each horizon step equals the last observed value
        """
        # Get last observed value for each channel
        # x shape: (batch, channels, lookback)
        last_value = x[:, :, -1:]  # (batch, channels, 1)
        
        # Repeat for all horizon steps
        predictions = last_value.expand(-1, -1, horizon)
        
        return predictions
    
    def __call__(self, x: torch.Tensor, horizon: int) -> torch.Tensor:
        """Make the class callable like a model."""
        return self.predict(x, horizon)


class VanillaPatchTST(nn.Module):
    """Standard PatchTST with single fixed patch size.
    
    Implements the original PatchTST architecture without the multi-scale,
    cross-variate, or global positional encoding enhancements of MCV-PatchTST.
    
    Args:
        n_channels: Number of input channels (C)
        lookback: Lookback window length (L)
        horizon: Forecast horizon (H)
        patch_size: Fixed patch size (default 16)
        d_model: Model dimension for embeddings
        n_heads: Number of attention heads
        n_layers: Number of encoder layers
        d_ff: Feed-forward dimension
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        n_channels: int,
        lookback: int = 96,
        horizon: int = 24,
        patch_size: int = 16,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 3,
        d_ff: int = 512,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.n_channels = n_channels
        self.lookback = lookback
        self.horizon = horizon
        self.patch_size = patch_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.dropout_rate = dropout
        
        # Calculate number of patches
        self.n_patches = lookback // patch_size
        
        # Patch embedding: linear projection from patch_size to d_model
        self.patch_embedding = nn.Linear(patch_size, d_model)
        
        # Learnable positional encoding for patches
        self.positional_encoding = nn.Parameter(
            torch.randn(1, 1, self.n_patches, d_model) * 0.02
        )
        
        # Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        
        # Stack of encoder layers
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Prediction head: flatten and project to horizon
        self.prediction_head = nn.Linear(self.n_patches * d_model, horizon)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through VanillaPatchTST.
        
        Args:
            x: Input sequence of shape (batch, channels, lookback)
            
        Returns:
            predictions: Forecasts of shape (batch, channels, horizon)
        """
        batch, channels, seq_len = x.shape
        
        # Truncate sequence to be divisible by patch_size
        truncated_len = self.n_patches * self.patch_size
        x_truncated = x[:, :, :truncated_len]
        
        # Create patches: (batch, channels, n_patches, patch_size)
        patches = x_truncated.view(batch, channels, self.n_patches, self.patch_size)
        
        # Embed patches: (batch, channels, n_patches, d_model)
        embedded = self.patch_embedding(patches)
        embedded = self.dropout(embedded)
        
        # Add positional encoding
        embedded = embedded + self.positional_encoding
        
        # Process each channel independently through encoder
        # Reshape for encoder: (batch * channels, n_patches, d_model)
        batch_channels = batch * channels
        encoder_input = embedded.view(batch_channels, self.n_patches, self.d_model)
        
        # Apply Transformer encoder
        encoded = self.encoder(encoder_input)
        
        # Reshape back: (batch, channels, n_patches, d_model)
        encoded = encoded.view(batch, channels, self.n_patches, self.d_model)
        
        # Flatten and project to horizon
        # (batch, channels, n_patches * d_model)
        flattened = encoded.view(batch, channels, -1)
        
        # (batch, channels, horizon)
        predictions = self.prediction_head(flattened)
        
        return predictions
    
    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LSTMBaseline(nn.Module):
    """2-layer LSTM baseline for time series forecasting.
    
    Implements a simple LSTM-based forecasting model with 2 layers
    and 128 hidden units as specified in the requirements.
    
    Args:
        n_channels: Number of input channels (C)
        hidden_size: LSTM hidden size (default 128)
        n_layers: Number of LSTM layers (default 2)
        horizon: Forecast horizon (H)
        dropout: Dropout rate between LSTM layers
    """
    
    def __init__(
        self,
        n_channels: int,
        hidden_size: int = 128,
        n_layers: int = 2,
        horizon: int = 24,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.n_channels = n_channels
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.horizon = horizon
        
        # LSTM processes all channels together
        self.lstm = nn.LSTM(
            input_size=n_channels,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0
        )
        
        # Prediction head: project from hidden_size to n_channels * horizon
        self.prediction_head = nn.Linear(hidden_size, n_channels * horizon)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through LSTM baseline.
        
        Args:
            x: Input sequence of shape (batch, channels, lookback)
            
        Returns:
            predictions: Forecasts of shape (batch, channels, horizon)
        """
        batch, channels, seq_len = x.shape
        
        # Transpose for LSTM: (batch, seq_len, channels)
        x_transposed = x.transpose(1, 2)
        
        # Pass through LSTM
        # lstm_out: (batch, seq_len, hidden_size)
        # h_n: (n_layers, batch, hidden_size)
        lstm_out, (h_n, c_n) = self.lstm(x_transposed)
        
        # Use last hidden state from final layer
        # h_n[-1]: (batch, hidden_size)
        last_hidden = h_n[-1]
        
        # Project to predictions
        # (batch, n_channels * horizon)
        output = self.prediction_head(last_hidden)
        
        # Reshape to (batch, channels, horizon)
        predictions = output.view(batch, channels, self.horizon)
        
        return predictions
    
    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
