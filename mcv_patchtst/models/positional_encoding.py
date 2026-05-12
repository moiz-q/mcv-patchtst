"""Global temporal positional encoding module for MCV-PatchTST.

This module implements learnable global temporal positional encoding that
restores absolute time position awareness lost during patching. It creates
a learnable embedding matrix for the full lookback window and uses linear
interpolation to map global positions to patch positions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalTemporalPositionalEncoding(nn.Module):
    """Learnable global temporal positional encoding.
    
    Creates a learnable embedding matrix of shape (L, d) for the full lookback
    window and uses linear interpolation to map from L positions to N patch
    positions. This restores absolute time position information that is lost
    when the input sequence is divided into patches.
    
    Args:
        d_model: Model dimension for embeddings
        max_seq_len: Maximum input sequence length (L), the full lookback window
    """
    
    def __init__(
        self,
        d_model: int = 128,
        max_seq_len: int = 96
    ):
        super().__init__()
        
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Learnable embedding matrix of shape (L, d)
        # Each position in the lookback window has a learnable embedding
        self.position_embeddings = nn.Parameter(
            torch.randn(max_seq_len, d_model) * 0.02
        )
    
    def _interpolate_positions(self, n_patches: int) -> torch.Tensor:
        """Interpolate positional embeddings from L to N positions.
        
        Uses linear interpolation to map the learnable embeddings from
        the full sequence length L to the number of patches N.
        
        Args:
            n_patches: Target number of patch positions (N)
            
        Returns:
            Interpolated positional embeddings of shape (N, d_model)
        """
        # position_embeddings: (L, d_model)
        # We need to interpolate to (N, d_model)
        
        # Reshape for interpolation: (1, d_model, L)
        pos_emb = self.position_embeddings.t().unsqueeze(0)
        
        # Use linear interpolation to resize from L to N
        # F.interpolate expects (batch, channels, length)
        interpolated = F.interpolate(
            pos_emb,
            size=n_patches,
            mode='linear',
            align_corners=True
        )
        
        # Reshape back: (1, d_model, N) -> (N, d_model)
        interpolated = interpolated.squeeze(0).t()
        
        return interpolated
    
    def forward(self, x: torch.Tensor, n_patches: int) -> torch.Tensor:
        """Add interpolated positional encodings to patch embeddings.
        
        Args:
            x: Patch embeddings of shape (batch, channels, n_patches, d_model)
            n_patches: Number of patches after multi-scale fusion
            
        Returns:
            output: Embeddings with positional encoding added,
                    shape (batch, channels, n_patches, d_model)
        """
        # Get interpolated positional embeddings
        pos_encoding = self._interpolate_positions(n_patches)
        # pos_encoding: (n_patches, d_model)
        
        # Add positional encoding to all channels
        # Broadcast: (n_patches, d_model) -> (1, 1, n_patches, d_model)
        pos_encoding = pos_encoding.unsqueeze(0).unsqueeze(0)
        
        # Add to input embeddings
        output = x + pos_encoding
        
        return output
