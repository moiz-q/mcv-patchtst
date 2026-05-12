"""Channel-independent Transformer encoder module for MCV-PatchTST.

This module implements a channel-independent Transformer encoder that processes
each variable/channel separately through the encoder layers. This prevents
negative transfer between channels while still capturing temporal dependencies
within each channel.
"""

import torch
import torch.nn as nn
from typing import Optional


class ChannelIndependentEncoder(nn.Module):
    """Channel-independent Transformer encoder.
    
    Processes each channel independently through Transformer encoder layers,
    preventing negative transfer between different electrical measurements.
    Each channel goes through the same encoder architecture but maintains
    separate representations.
    
    Args:
        d_model: Model dimension for embeddings (default 128)
        n_heads: Number of attention heads (default 8)
        n_layers: Number of encoder layers (default 3)
        d_ff: Feed-forward dimension (default 512)
        dropout: Dropout rate after attention and feed-forward layers (default 0.1)
    """
    
    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 3,
        d_ff: int = 512,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.dropout = dropout
        
        # Ensure d_model is divisible by n_heads
        assert d_model % n_heads == 0, \
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        
        # Create Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-norm architecture for better training stability
        )
        
        # Stack encoder layers
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False
        )
        
        # Final layer normalization
        self.final_norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through channel-independent encoder.
        
        Processes each channel independently through the Transformer encoder.
        
        Args:
            x: Patch embeddings of shape (batch, channels, n_patches, d_model)
            
        Returns:
            output: Encoded representations (batch, channels, n_patches, d_model)
        """
        batch, channels, n_patches, d_model = x.shape
        
        # Process each channel independently
        # Reshape: (batch, channels, n_patches, d_model) -> (batch * channels, n_patches, d_model)
        x_reshaped = x.view(batch * channels, n_patches, d_model)
        
        # Pass through Transformer encoder
        # The encoder processes sequences of shape (batch * channels, n_patches, d_model)
        encoded = self.encoder(x_reshaped)
        
        # Apply final layer normalization
        encoded = self.final_norm(encoded)
        
        # Reshape back: (batch * channels, n_patches, d_model) -> (batch, channels, n_patches, d_model)
        output = encoded.view(batch, channels, n_patches, d_model)
        
        return output
