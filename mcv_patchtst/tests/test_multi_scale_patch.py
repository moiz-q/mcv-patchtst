"""Property-based tests for MCV-PatchTST MultiScalePatchEmbedding."""

import torch
import numpy as np
import pytest
from hypothesis import given, strategies as st, settings, assume

from mcv_patchtst.models.multi_scale_patch import MultiScalePatchEmbedding


class TestMultiScaleWeightNormalization:
    """Tests for multi-scale weight normalization - Property 6."""
    
    @given(
        batch_size=st.integers(1, 8),
        n_channels=st.integers(1, 7),
        seq_len=st.sampled_from([48, 72, 96, 120, 144]),
        d_model=st.sampled_from([64, 128, 256])
    )
    @settings(max_examples=100)
    def test_multi_scale_weight_normalization(
        self, 
        batch_size: int, 
        n_channels: int, 
        seq_len: int,
        d_model: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 6: Multi-Scale Weight Normalization**
        
        *For any* input to the multi-scale patching module, the learned fusion
        weights should sum to 1.0 (within floating-point tolerance).
        
        **Validates: Requirements 3.5**
        """
        # Create model with default patch sizes [8, 16, 24]
        model = MultiScalePatchEmbedding(
            input_dim=n_channels,
            d_model=d_model,
            patch_sizes=[8, 16, 24],
            max_seq_len=seq_len
        )
        model.eval()
        
        # Create random input
        x = torch.randn(batch_size, n_channels, seq_len)
        
        # Forward pass
        with torch.no_grad():
            _, weights = model(x)
        
        # Property: weights should sum to 1.0 for each sample in batch
        weight_sums = weights.sum(dim=-1)
        
        # Check that all weight sums are approximately 1.0
        np.testing.assert_allclose(
            weight_sums.numpy(),
            np.ones(batch_size),
            rtol=1e-5,
            atol=1e-6,
            err_msg="Fusion weights should sum to 1.0 (softmax normalization)"
        )
        
        # Additional check: all weights should be non-negative
        assert torch.all(weights >= 0), "All weights should be non-negative"
        
        # Additional check: weights shape should be (batch, n_scales)
        assert weights.shape == (batch_size, 3), \
            f"Weights shape should be ({batch_size}, 3), got {weights.shape}"


class TestMultiScaleOutputShape:
    """Tests for multi-scale output shape - Property 7."""
    
    @given(
        batch_size=st.integers(1, 8),
        n_channels=st.integers(1, 7),
        seq_len=st.sampled_from([48, 72, 96, 120, 144]),
        d_model=st.sampled_from([64, 128, 256])
    )
    @settings(max_examples=100)
    def test_multi_scale_output_shape(
        self, 
        batch_size: int, 
        n_channels: int, 
        seq_len: int,
        d_model: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 7: Multi-Scale Output Shape**
        
        *For any* input of shape (batch, C, L), the multi-scale patching module
        should produce output of shape (batch, C, N, d) where N is the aligned
        patch count and d is the model dimension.
        
        **Validates: Requirements 3.1, 3.2, 3.3**
        """
        patch_sizes = [8, 16, 24]
        
        # Create model
        model = MultiScalePatchEmbedding(
            input_dim=n_channels,
            d_model=d_model,
            patch_sizes=patch_sizes,
            max_seq_len=seq_len
        )
        model.eval()
        
        # Create random input
        x = torch.randn(batch_size, n_channels, seq_len)
        
        # Forward pass
        with torch.no_grad():
            embeddings, weights = model(x)
        
        # Calculate expected number of patches (based on smallest patch size)
        expected_n_patches = seq_len // min(patch_sizes)
        
        # Property: output shape should be (batch, channels, n_patches, d_model)
        expected_shape = (batch_size, n_channels, expected_n_patches, d_model)
        
        assert embeddings.shape == expected_shape, \
            f"Output shape should be {expected_shape}, got {embeddings.shape}"
        
        # Additional check: output should not contain NaN or Inf
        assert not torch.isnan(embeddings).any(), "Output should not contain NaN"
        assert not torch.isinf(embeddings).any(), "Output should not contain Inf"
