"""Property-based tests for MCV-PatchTST GlobalTemporalPositionalEncoding."""

import torch
import numpy as np
import pytest
from hypothesis import given, strategies as st, settings, assume

from mcv_patchtst.models.positional_encoding import GlobalTemporalPositionalEncoding


class TestPositionalEncodingInterpolation:
    """Tests for positional encoding interpolation - Property 9."""
    
    @given(
        batch_size=st.integers(1, 8),
        n_channels=st.integers(1, 7),
        max_seq_len=st.sampled_from([48, 72, 96, 120, 144]),
        n_patches=st.integers(4, 24),
        d_model=st.sampled_from([64, 128, 256])
    )
    @settings(max_examples=100)
    def test_positional_encoding_interpolation(
        self, 
        batch_size: int, 
        n_channels: int, 
        max_seq_len: int,
        n_patches: int,
        d_model: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 9: Positional Encoding Interpolation**
        
        *For any* sequence length L and target patch count N, the global positional
        encoding should interpolate from L positions to exactly N positions.
        
        **Validates: Requirements 5.2**
        """
        # Ensure n_patches is less than or equal to max_seq_len
        assume(n_patches <= max_seq_len)
        
        # Create model
        model = GlobalTemporalPositionalEncoding(
            d_model=d_model,
            max_seq_len=max_seq_len
        )
        model.eval()
        
        # Create random input embeddings (simulating output from multi-scale patching)
        x = torch.randn(batch_size, n_channels, n_patches, d_model)
        
        # Forward pass
        with torch.no_grad():
            output = model(x, n_patches)
        
        # Property 1: Output shape should match input shape
        assert output.shape == x.shape, \
            f"Output shape {output.shape} should match input shape {x.shape}"
        
        # Property 2: Output should be input + positional encoding
        # The positional encoding should be the same across all batches and channels
        # Check that the difference between output and input is consistent across batch/channels
        diff = output - x  # (batch, channels, n_patches, d_model)
        
        # The positional encoding is broadcast, so diff should be the same for all batch/channel
        # Check first batch, first channel vs all others
        reference_diff = diff[0, 0]  # (n_patches, d_model)
        
        for b in range(batch_size):
            for c in range(n_channels):
                np.testing.assert_allclose(
                    diff[b, c].numpy(),
                    reference_diff.numpy(),
                    rtol=1e-5,
                    atol=1e-6,
                    err_msg=f"Positional encoding should be consistent across batch {b}, channel {c}"
                )
        
        # Property 3: Output should not contain NaN or Inf
        assert not torch.isnan(output).any(), "Output should not contain NaN"
        assert not torch.isinf(output).any(), "Output should not contain Inf"
    
    @given(
        max_seq_len=st.sampled_from([48, 72, 96, 120, 144]),
        n_patches=st.integers(4, 24),
        d_model=st.sampled_from([64, 128, 256])
    )
    @settings(max_examples=100)
    def test_interpolation_produces_n_positions(
        self, 
        max_seq_len: int,
        n_patches: int,
        d_model: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 9: Positional Encoding Interpolation**
        
        *For any* sequence length L and target patch count N, the interpolated
        positional encoding should have exactly N positions.
        
        **Validates: Requirements 5.2**
        """
        # Ensure n_patches is less than or equal to max_seq_len
        assume(n_patches <= max_seq_len)
        
        # Create model
        model = GlobalTemporalPositionalEncoding(
            d_model=d_model,
            max_seq_len=max_seq_len
        )
        model.eval()
        
        # Directly test the interpolation method
        with torch.no_grad():
            interpolated = model._interpolate_positions(n_patches)
        
        # Property: Interpolated positions should have shape (n_patches, d_model)
        expected_shape = (n_patches, d_model)
        assert interpolated.shape == expected_shape, \
            f"Interpolated shape {interpolated.shape} should be {expected_shape}"
        
        # Property: Interpolated values should not contain NaN or Inf
        assert not torch.isnan(interpolated).any(), "Interpolated should not contain NaN"
        assert not torch.isinf(interpolated).any(), "Interpolated should not contain Inf"
