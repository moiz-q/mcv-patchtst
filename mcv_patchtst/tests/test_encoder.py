"""Property-based tests for MCV-PatchTST ChannelIndependentEncoder."""

import torch
import numpy as np
import pytest
from hypothesis import given, strategies as st, settings

from mcv_patchtst.models.encoder import ChannelIndependentEncoder


class TestChannelIndependence:
    """Tests for channel independence - Property 10."""
    
    @given(
        batch_size=st.integers(1, 4),
        n_channels=st.integers(2, 7),
        n_patches=st.integers(4, 12),
        d_model=st.sampled_from([64, 128]),
        modified_channel=st.integers(0, 6)  # Will be clamped to valid range
    )
    @settings(max_examples=100)
    def test_channel_independence(
        self, 
        batch_size: int, 
        n_channels: int, 
        n_patches: int,
        d_model: int,
        modified_channel: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 10: Channel Independence**
        
        *For any* input where only one channel is modified, the Transformer encoder
        output for other channels should remain unchanged (within floating-point tolerance).
        
        **Validates: Requirements 6.1**
        """
        # Ensure modified_channel is within valid range
        modified_channel = modified_channel % n_channels
        
        # Create model
        model = ChannelIndependentEncoder(
            d_model=d_model,
            n_heads=8,
            n_layers=3,
            d_ff=d_model * 4,
            dropout=0.0  # Disable dropout for deterministic testing
        )
        model.eval()
        
        # Create random input: (batch, channels, n_patches, d_model)
        x_original = torch.randn(batch_size, n_channels, n_patches, d_model)
        
        # Create modified input where only one channel is different
        x_modified = x_original.clone()
        x_modified[:, modified_channel, :, :] = torch.randn(batch_size, n_patches, d_model)
        
        # Forward pass for both inputs
        with torch.no_grad():
            output_original = model(x_original)
            output_modified = model(x_modified)
        
        # Property: outputs for unmodified channels should be identical
        for channel_idx in range(n_channels):
            if channel_idx != modified_channel:
                # Check that unmodified channels produce identical outputs
                original_channel_output = output_original[:, channel_idx, :, :]
                modified_channel_output = output_modified[:, channel_idx, :, :]
                
                assert torch.allclose(
                    original_channel_output, 
                    modified_channel_output, 
                    atol=1e-5
                ), (
                    f"Channel {channel_idx} output should be unchanged when only "
                    f"channel {modified_channel} is modified. "
                    f"Max diff: {(original_channel_output - modified_channel_output).abs().max()}"
                )
        
        # The modified channel should have different output
        original_modified_output = output_original[:, modified_channel, :, :]
        new_modified_output = output_modified[:, modified_channel, :, :]
        
        # They should be different (not identical)
        assert not torch.allclose(
            original_modified_output, 
            new_modified_output, 
            atol=1e-5
        ), "Modified channel output should be different"


class TestEncoderOutputShape:
    """Tests for encoder output shape consistency."""
    
    @given(
        batch_size=st.integers(1, 8),
        n_channels=st.integers(1, 7),
        n_patches=st.integers(4, 16),
        d_model=st.sampled_from([64, 128, 256])
    )
    @settings(max_examples=100)
    def test_encoder_output_shape(
        self, 
        batch_size: int, 
        n_channels: int, 
        n_patches: int,
        d_model: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 10: Channel Independence**
        
        Verify that the encoder preserves input shape.
        
        **Validates: Requirements 6.1, 6.2, 6.3**
        """
        # Create model
        model = ChannelIndependentEncoder(
            d_model=d_model,
            n_heads=8,
            n_layers=3,
            d_ff=d_model * 4,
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


class TestEncoderConfiguration:
    """Tests for encoder configuration options."""
    
    @given(
        n_layers=st.integers(1, 6),
        n_heads=st.sampled_from([2, 4, 8]),
        d_model=st.sampled_from([64, 128, 256])
    )
    @settings(max_examples=50)
    def test_encoder_configurable_layers(
        self, 
        n_layers: int, 
        n_heads: int,
        d_model: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 10: Channel Independence**
        
        Verify that the encoder supports configurable number of layers, heads, and d_ff.
        
        **Validates: Requirements 6.2**
        """
        d_ff = d_model * 4
        
        # Create model with specified configuration
        model = ChannelIndependentEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=0.1
        )
        
        # Verify configuration
        assert model.n_layers == n_layers, \
            f"Model should have {n_layers} layers, got {model.n_layers}"
        assert model.n_heads == n_heads, \
            f"Model should have {n_heads} heads, got {model.n_heads}"
        assert model.d_ff == d_ff, \
            f"Model should have d_ff={d_ff}, got {model.d_ff}"
        
        # Verify forward pass works
        model.eval()
        x = torch.randn(2, 3, 8, d_model)
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == x.shape, \
            f"Output shape {output.shape} should match input shape {x.shape}"
