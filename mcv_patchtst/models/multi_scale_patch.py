"""Multi-scale patch embedding module for MCV-PatchTST.

This module implements multi-resolution patch decomposition with learned fusion,
processing input at K different patch scales simultaneously and fusing them
using a gating network with softmax normalization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class MultiScalePatchEmbedding(nn.Module):
    """Multi-resolution patch decomposition with learned fusion.
    
    Processes input at K different patch scales simultaneously, applies
    scale-specific linear embedding layers, aligns patch counts using
    adaptive average pooling, and fuses representations using a learned
    gating network.
    
    Args:
        input_dim: Number of input channels (C)
        d_model: Model dimension for embeddings
        patch_sizes: List of K patch sizes (default [8, 16, 24])
        max_seq_len: Maximum input sequence length (L)
    """
    
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        patch_sizes: List[int] = None,
        max_seq_len: int = 96
    ):
        super().__init__()
        
        if patch_sizes is None:
            patch_sizes = [8, 16, 24]
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.patch_sizes = patch_sizes
        self.max_seq_len = max_seq_len
        self.n_scales = len(patch_sizes)
        
        # Calculate number of patches for each scale
        # Using the smallest patch size to determine the aligned patch count
        self.n_patches = max_seq_len // min(patch_sizes)
        
        # Scale-specific linear embedding layers
        # Each layer projects patches of size patch_size to d_model
        self.embedding_layers = nn.ModuleList([
            nn.Linear(patch_size, d_model)
            for patch_size in patch_sizes
        ])

        # Gating network for learned fusion weights
        # Takes global average pooled input and outputs K weights
        self.gating_network = nn.Sequential(
            nn.Linear(max_seq_len, d_model),
            nn.ReLU(),
            nn.Linear(d_model, self.n_scales)
        )
    
    def _create_patches(
        self, 
        x: torch.Tensor, 
        patch_size: int
    ) -> torch.Tensor:
        """Create non-overlapping patches from input sequence.
        
        Args:
            x: Input tensor of shape (batch, channels, seq_len)
            patch_size: Size of each patch
            
        Returns:
            Patches of shape (batch, channels, n_patches, patch_size)
        """
        batch, channels, seq_len = x.shape
        
        # Truncate sequence to be divisible by patch_size
        truncated_len = (seq_len // patch_size) * patch_size
        x_truncated = x[:, :, :truncated_len]
        
        # Reshape to create patches
        n_patches = truncated_len // patch_size
        patches = x_truncated.view(batch, channels, n_patches, patch_size)
        
        return patches
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through multi-scale patch embedding.
        
        Args:
            x: Input tensor of shape (batch, channels, seq_len)
            
        Returns:
            embeddings: Fused patch embeddings (batch, channels, n_patches, d_model)
            weights: Scale fusion weights (batch, n_scales)
        """
        batch, channels, seq_len = x.shape
        
        # Compute gating weights from input
        # Global average pool across channels, then pass through gating network
        x_pooled = x.mean(dim=1)  # (batch, seq_len)
        gate_logits = self.gating_network(x_pooled)  # (batch, n_scales)
        weights = F.softmax(gate_logits, dim=-1)  # (batch, n_scales)
        
        # Process each scale
        scale_embeddings = []
        for i, (patch_size, embed_layer) in enumerate(
            zip(self.patch_sizes, self.embedding_layers)
        ):
            # Create patches for this scale
            patches = self._create_patches(x, patch_size)
            # patches: (batch, channels, n_patches_scale, patch_size)
            
            # Apply scale-specific embedding
            embedded = embed_layer(patches)
            # embedded: (batch, channels, n_patches_scale, d_model)
            
            # Align patch counts using adaptive average pooling
            # Reshape for pooling: (batch * channels, d_model, n_patches_scale)
            n_patches_scale = embedded.shape[2]
            embedded_reshaped = embedded.view(
                batch * channels, n_patches_scale, self.d_model
            ).permute(0, 2, 1)
            
            # Pool to aligned patch count
            aligned = F.adaptive_avg_pool1d(
                embedded_reshaped, self.n_patches
            )
            # aligned: (batch * channels, d_model, n_patches)
            
            # Reshape back
            aligned = aligned.permute(0, 2, 1).view(
                batch, channels, self.n_patches, self.d_model
            )
            
            scale_embeddings.append(aligned)
        
        # Stack scale embeddings: (n_scales, batch, channels, n_patches, d_model)
        stacked = torch.stack(scale_embeddings, dim=0)
        
        # Apply weighted fusion
        # Expand weights for broadcasting: (n_scales, batch, 1, 1, 1)
        weights_expanded = weights.t().unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        # Weighted sum across scales
        fused = (stacked * weights_expanded).sum(dim=0)
        # fused: (batch, channels, n_patches, d_model)
        
        return fused, weights
