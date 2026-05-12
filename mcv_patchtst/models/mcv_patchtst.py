"""Complete MCV-PatchTST model for household short-term load forecasting.

This module implements the complete MCV-PatchTST (Multi-Scale Cross-Variate
Patch Transformer) architecture that integrates:
1. Multi-resolution patch decomposition
2. Lightweight cross-variate attention
3. Global temporal positional encoding
4. Channel-independent Transformer encoder
5. Linear prediction head

The model supports ablation flags for disabling individual components
to study their contributions to the overall performance.
"""

import torch
import torch.nn as nn
from typing import List, Optional, Dict, Any

from .multi_scale_patch import MultiScalePatchEmbedding
from .cross_variate_attention import CrossVariateAttention
from .positional_encoding import GlobalTemporalPositionalEncoding
from .encoder import ChannelIndependentEncoder
from .prediction_head import PredictionHead


class MCVPatchTST(nn.Module):
    """Complete MCV-PatchTST model for time series forecasting.
    
    Integrates multi-scale patching, cross-variate attention, global positional
    encoding, Transformer encoder, and prediction head into a complete
    forecasting model.
    
    Args:
        n_channels: Number of input channels (C)
        lookback: Lookback window length (L)
        horizon: Forecast horizon (H)
        d_model: Model dimension for embeddings
        patch_sizes: List of patch sizes for multi-scale patching
        n_heads: Number of attention heads in encoder
        n_layers: Number of encoder layers
        d_ff: Feed-forward dimension in encoder
        dropout: Dropout rate
        use_multi_scale: Enable multi-scale patching (ablation flag)
        use_cross_variate: Enable cross-variate attention (ablation flag)
        use_global_pos: Enable global positional encoding (ablation flag)
    """
    
    def __init__(
        self,
        n_channels: int,
        lookback: int = 96,
        horizon: int = 24,
        d_model: int = 128,
        patch_sizes: List[int] = None,
        n_heads: int = 8,
        n_layers: int = 3,
        d_ff: int = 512,
        dropout: float = 0.1,
        use_multi_scale: bool = True,
        use_cross_variate: bool = True,
        use_global_pos: bool = True
    ):
        super().__init__()

        if patch_sizes is None:
            patch_sizes = [8, 16, 24]
        
        # Store configuration
        self.n_channels = n_channels
        self.lookback = lookback
        self.horizon = horizon
        self.d_model = d_model
        self.patch_sizes = patch_sizes
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.dropout = dropout
        
        # Ablation flags
        self.use_multi_scale = use_multi_scale
        self.use_cross_variate = use_cross_variate
        self.use_global_pos = use_global_pos
        
        # Calculate number of patches based on multi-scale setting
        if use_multi_scale:
            # Multi-scale uses smallest patch size for alignment
            self.n_patches = lookback // min(patch_sizes)
            self.patch_embedding = MultiScalePatchEmbedding(
                input_dim=n_channels,
                d_model=d_model,
                patch_sizes=patch_sizes,
                max_seq_len=lookback
            )
        else:
            # Single-scale uses the middle patch size (16)
            single_patch_size = patch_sizes[len(patch_sizes) // 2] if len(patch_sizes) > 1 else patch_sizes[0]
            self.n_patches = lookback // single_patch_size
            self.single_patch_size = single_patch_size
            # Simple linear embedding for single-scale
            self.patch_embedding = nn.Linear(single_patch_size, d_model)
        
        # Cross-variate attention (optional)
        if use_cross_variate:
            self.cross_variate_attention = CrossVariateAttention(
                d_model=d_model,
                n_heads=2,  # Fixed at 2 heads per requirements
                dropout=dropout
            )
        else:
            self.cross_variate_attention = None
        
        # Global temporal positional encoding (optional)
        if use_global_pos:
            self.positional_encoding = GlobalTemporalPositionalEncoding(
                d_model=d_model,
                max_seq_len=lookback
            )
        else:
            self.positional_encoding = None
        
        # Channel-independent Transformer encoder
        self.encoder = ChannelIndependentEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout
        )
        
        # Prediction head
        self.prediction_head = PredictionHead(
            d_model=d_model,
            n_patches=self.n_patches,
            horizon=horizon
        )
    
    def _single_scale_patch(self, x: torch.Tensor) -> torch.Tensor:
        """Create patches using single fixed patch size (for ablation).
        
        Args:
            x: Input tensor of shape (batch, channels, seq_len)
            
        Returns:
            Patch embeddings of shape (batch, channels, n_patches, d_model)
        """
        batch, channels, seq_len = x.shape
        
        # Truncate sequence to be divisible by patch_size
        truncated_len = (seq_len // self.single_patch_size) * self.single_patch_size
        x_truncated = x[:, :, :truncated_len]
        
        # Reshape to create patches
        n_patches = truncated_len // self.single_patch_size
        patches = x_truncated.view(batch, channels, n_patches, self.single_patch_size)
        
        # Apply linear embedding
        embedded = self.patch_embedding(patches)
        
        return embedded
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through complete MCV-PatchTST model.
        
        Processes input through all components in order:
        1. Multi-scale patching (or single-scale if disabled)
        2. Cross-variate attention (if enabled)
        3. Global positional encoding (if enabled)
        4. Channel-independent Transformer encoder
        5. Prediction head
        
        Args:
            x: Input sequence of shape (batch, channels, lookback)
            
        Returns:
            predictions: Forecasts of shape (batch, channels, horizon)
        """
        # Step 1: Patch embedding
        if self.use_multi_scale:
            # Multi-scale patching with learned fusion
            embeddings, _ = self.patch_embedding(x)
        else:
            # Single-scale patching
            embeddings = self._single_scale_patch(x)
        # embeddings: (batch, channels, n_patches, d_model)
        
        # Step 2: Cross-variate attention (if enabled)
        if self.cross_variate_attention is not None:
            embeddings = self.cross_variate_attention(embeddings)
        
        # Step 3: Global positional encoding (if enabled)
        if self.positional_encoding is not None:
            embeddings = self.positional_encoding(embeddings, self.n_patches)
        
        # Step 4: Channel-independent Transformer encoder
        encoded = self.encoder(embeddings)
        # encoded: (batch, channels, n_patches, d_model)
        
        # Step 5: Prediction head
        predictions = self.prediction_head(encoded)
        # predictions: (batch, channels, horizon)
        
        return predictions
    
    def get_config(self) -> Dict[str, Any]:
        """Get model configuration as a dictionary.
        
        Returns:
            config: Dictionary containing all model hyperparameters
        """
        return {
            'n_channels': self.n_channels,
            'lookback': self.lookback,
            'horizon': self.horizon,
            'd_model': self.d_model,
            'patch_sizes': self.patch_sizes,
            'n_heads': self.n_heads,
            'n_layers': self.n_layers,
            'd_ff': self.d_ff,
            'dropout': self.dropout,
            'use_multi_scale': self.use_multi_scale,
            'use_cross_variate': self.use_cross_variate,
            'use_global_pos': self.use_global_pos
        }
    
    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'MCVPatchTST':
        """Create model from configuration dictionary.
        
        Args:
            config: Dictionary containing model hyperparameters
            
        Returns:
            model: MCVPatchTST instance
        """
        return cls(**config)
    
    def count_parameters(self) -> int:
        """Count total number of trainable parameters.
        
        Returns:
            Total number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_component_parameters(self) -> Dict[str, int]:
        """Get parameter count for each component.
        
        Returns:
            Dictionary mapping component names to parameter counts
        """
        counts = {}
        
        # Patch embedding
        if self.use_multi_scale:
            counts['multi_scale_patch'] = sum(
                p.numel() for p in self.patch_embedding.parameters() if p.requires_grad
            )
        else:
            counts['single_scale_patch'] = sum(
                p.numel() for p in self.patch_embedding.parameters() if p.requires_grad
            )
        
        # Cross-variate attention
        if self.cross_variate_attention is not None:
            counts['cross_variate_attention'] = sum(
                p.numel() for p in self.cross_variate_attention.parameters() if p.requires_grad
            )
        
        # Positional encoding
        if self.positional_encoding is not None:
            counts['positional_encoding'] = sum(
                p.numel() for p in self.positional_encoding.parameters() if p.requires_grad
            )
        
        # Encoder
        counts['encoder'] = sum(
            p.numel() for p in self.encoder.parameters() if p.requires_grad
        )
        
        # Prediction head
        counts['prediction_head'] = sum(
            p.numel() for p in self.prediction_head.parameters() if p.requires_grad
        )
        
        counts['total'] = self.count_parameters()
        
        return counts
