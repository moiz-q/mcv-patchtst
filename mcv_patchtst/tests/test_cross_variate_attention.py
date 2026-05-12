"""Property-based tests for MCV-PatchTST CrossVariateAttention."""

import torch
import numpy as np
import pytest
from hypothesis import given, strategies as st, settings

from mcv_patchtst.models.cross_variate_attention import CrossVariateAttention


class TestCrossVariateShapePreservation:
    """Tests for cross-variate shape preservation - Property 8."""
    
    @given(
        batch_size=st.integers(1, 8),
        n_channels=st.integers(2, 7),  # At least 2 channels for cross-variate attention
        n_patches=st.integers(4, 16),
        d_model=st.sampled_from([64, 128, 256])
    )
    @settings(max_examples=100)
    def test_cross_variate_shape_preservation(
        self, 
        batch_size: int, 
        n_channels: int, 
        n_patches: int,
        d_model: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 8: Cross-Variate Shape Preservation**
        
        *For any* input of shape (batch, C, N, d), the cross-variate attention
        module should produce output of the same shape (batch, C, N, d).
        
        **Validates: Requirements 4.1, 4.4**
        """
        # Create model with 2 attention heads (per requirements)
        model = CrossVariateAttention(
            d_model=d_model,
            n_heads=2,
            dropout=0.1
        )
        model.eval()
        
        # Create random input: (batch, channels, n_patches, d_model)
        x = torch.randn(batch_size, n_channels, n_patches, d_model)
        
        # Forward pass
        with torch.no_grad():
            output = model(x)
        
        # Property: output shape should match input shape exactly
        expected_shape = (batch_size, n_channels, n_patches, d_model)
        
        assert output.shape == expected_shape, \
            f"Output shape should be {expected_shape}, got {output.shape}"
        
        # Additional check: output should not contain NaN or Inf
        assert not torch.isnan(output).any(), "Output should not contain NaN"
        assert not torch.isinf(output).any(), "Output should not contain Inf"
    
    @given(
        batch_size=st.integers(1, 4),
        n_channels=st.integers(2, 7),
        n_patches=st.integers(4, 12),
        d_model=st.sampled_from([64, 128])
    )
    @settings(max_examples=100)
    def test_cross_variate_attention_uses_two_heads(
        self, 
        batch_size: int, 
        n_channels: int, 
        n_patches: int,
        d_model: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 8: Cross-Variate Shape Preservation**
        
        Verify that the cross-variate attention module uses exactly 2 attention
        heads as specified in Requirements 4.2.
        
        **Validates: Requirements 4.2**
        """
        # Create model with 2 attention heads
        model = CrossVariateAttention(
            d_model=d_model,
            n_heads=2,
            dropout=0.1
        )
        
        # Verify the model has exactly 2 heads
        assert model.n_heads == 2, \
            f"Model should have exactly 2 attention heads, got {model.n_heads}"
        
        # Verify head dimension is correct
        expected_head_dim = d_model // 2
        assert model.head_dim == expected_head_dim, \
            f"Head dimension should be {expected_head_dim}, got {model.head_dim}"
        
        # Create random input and verify forward pass works
        x = torch.randn(batch_size, n_channels, n_patches, d_model)
        model.eval()
        
        with torch.no_grad():
            output = model(x)
        
        # Shape should be preserved
        assert output.shape == x.shape, \
            f"Output shape {output.shape} should match input shape {x.shape}"
