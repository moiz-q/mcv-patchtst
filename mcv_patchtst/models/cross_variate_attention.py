"""Cross-variate attention module for MCV-PatchTST.

This module implements lightweight cross-variate attention that captures
dependencies between different input channels (electrical measurements)
at each patch position. It uses exactly 2 attention heads to limit
parameter count while still capturing inter-variable relationships.
"""

import torch
import torch.nn as nn
from typing import Optional


class CrossVariateAttention(nn.Module):
    """Lightweight cross-variate attention at patch level.
    
    Applies multi-head attention across channels at each patch position,
    capturing dependencies between different electrical measurements.
    Uses exactly 2 attention heads to limit parameter count.
    
    The attention is applied only once before the main Transformer encoder,
    not at every layer, making it a lightweight addition to the architecture.
    
    Args:
        d_model: Model dimension for embeddings
        n_heads: Number of attention heads (fixed at 2 per requirements)
        dropout: Dropout rate for attention weights
    """
    
    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.dropout = dropout
        
        # Ensure d_model is divisible by n_heads
        assert d_model % n_heads == 0, \
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        
        self.head_dim = d_model // n_heads
        
        # Multi-head attention for cross-variate interaction
        # Query, Key, Value projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)
        
        # Dropout for attention weights
        self.attn_dropout = nn.Dropout(dropout)
        
        # Layer normalization and residual connection
        self.layer_norm = nn.LayerNorm(d_model)
        self.residual_dropout = nn.Dropout(dropout)
        
        # Scaling factor for attention scores
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through cross-variate attention.
        
        Applies multi-head attention across channels at each patch position.
        
        Args:
            x: Patch embeddings of shape (batch, channels, n_patches, d_model)
            
        Returns:
            output: Cross-variate enhanced embeddings (batch, channels, n_patches, d_model)
        """
        batch, channels, n_patches, d_model = x.shape
        
        # Store residual for skip connection
        residual = x
        
        # Reshape to apply attention across channels at each patch position
        # We want to attend across channels, so we treat each (batch, patch) as a sequence
        # Reshape: (batch, channels, n_patches, d_model) -> (batch * n_patches, channels, d_model)
        x_reshaped = x.permute(0, 2, 1, 3).contiguous()  # (batch, n_patches, channels, d_model)
        x_reshaped = x_reshaped.view(batch * n_patches, channels, d_model)
        
        # Compute Q, K, V projections
        q = self.q_proj(x_reshaped)  # (batch * n_patches, channels, d_model)
        k = self.k_proj(x_reshaped)
        v = self.v_proj(x_reshaped)
        
        # Reshape for multi-head attention
        # (batch * n_patches, channels, d_model) -> (batch * n_patches, channels, n_heads, head_dim)
        q = q.view(batch * n_patches, channels, self.n_heads, self.head_dim)
        k = k.view(batch * n_patches, channels, self.n_heads, self.head_dim)
        v = v.view(batch * n_patches, channels, self.n_heads, self.head_dim)
        
        # Transpose for attention: (batch * n_patches, n_heads, channels, head_dim)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        
        # Compute attention scores
        # (batch * n_patches, n_heads, channels, head_dim) @ (batch * n_patches, n_heads, head_dim, channels)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # attn_scores: (batch * n_patches, n_heads, channels, channels)
        
        # Apply softmax to get attention weights
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        # (batch * n_patches, n_heads, channels, channels) @ (batch * n_patches, n_heads, channels, head_dim)
        attn_output = torch.matmul(attn_weights, v)
        # attn_output: (batch * n_patches, n_heads, channels, head_dim)
        
        # Reshape back: (batch * n_patches, n_heads, channels, head_dim) -> (batch * n_patches, channels, d_model)
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous()
        attn_output = attn_output.view(batch * n_patches, channels, d_model)
        
        # Output projection
        output = self.out_proj(attn_output)
        
        # Reshape back to original format: (batch * n_patches, channels, d_model) -> (batch, channels, n_patches, d_model)
        output = output.view(batch, n_patches, channels, d_model)
        output = output.permute(0, 2, 1, 3).contiguous()
        # output: (batch, channels, n_patches, d_model)
        
        # Apply residual connection and layer normalization
        output = self.residual_dropout(output)
        output = self.layer_norm(residual + output)
        
        return output
