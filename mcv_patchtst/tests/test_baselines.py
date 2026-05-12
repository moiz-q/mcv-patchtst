"""Property-based tests for MCV-PatchTST baseline models."""

import numpy as np
import torch
import pytest
from hypothesis import given, strategies as st, settings, assume
from hypothesis.extra.numpy import arrays

from mcv_patchtst.models.baselines import (
    PersistenceBaseline,
    VanillaPatchTST,
    LSTMBaseline
)


class TestPersistenceBaselineCorrectness:
    """Tests for persistence baseline correctness - Property 14."""
    
    @given(
        batch_size=st.integers(1, 16),
        n_channels=st.integers(1, 7),
        lookback=st.integers(10, 96),
        horizon=st.integers(1, 48)
    )
    @settings(max_examples=100)
    def test_persistence_baseline_correctness(
        self,
        batch_size: int,
        n_channels: int,
        lookback: int,
        horizon: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 14: Persistence Baseline Correctness**
        
        *For any* input sequence, the persistence baseline should output the last
        observed value repeated for all horizon steps.
        
        **Validates: Requirements 11.1**
        """
        # Create random input data
        x = torch.randn(batch_size, n_channels, lookback)
        
        # Get predictions from persistence baseline
        baseline = PersistenceBaseline()
        predictions = baseline.predict(x, horizon)
        
        # Property 1: Output shape should be (batch, channels, horizon)
        assert predictions.shape == (batch_size, n_channels, horizon), \
            f"Expected shape {(batch_size, n_channels, horizon)}, got {predictions.shape}"
        
        # Property 2: Each prediction step should equal the last observed value
        last_values = x[:, :, -1]  # (batch, channels)
        
        for h in range(horizon):
            predicted_at_h = predictions[:, :, h]  # (batch, channels)
            torch.testing.assert_close(
                predicted_at_h, last_values,
                msg=f"Prediction at horizon {h} should equal last observed value"
            )
    
    @given(
        batch_size=st.integers(1, 8),
        n_channels=st.integers(1, 5),
        lookback=st.integers(10, 50),
        horizon=st.integers(1, 24)
    )
    @settings(max_examples=100)
    def test_persistence_baseline_callable(
        self,
        batch_size: int,
        n_channels: int,
        lookback: int,
        horizon: int
    ):
        """
        Test that PersistenceBaseline is callable and produces same results.
        
        **Validates: Requirements 11.1**
        """
        x = torch.randn(batch_size, n_channels, lookback)
        
        baseline = PersistenceBaseline()
        
        # Both predict() and __call__() should give same results
        predictions_predict = baseline.predict(x, horizon)
        predictions_call = baseline(x, horizon)
        
        torch.testing.assert_close(
            predictions_predict, predictions_call,
            msg="predict() and __call__() should produce identical results"
        )


class TestVanillaPatchTSTShape:
    """Tests for VanillaPatchTST output shape."""
    
    @given(
        batch_size=st.integers(1, 8),
        n_channels=st.integers(1, 7),
        lookback=st.sampled_from([48, 64, 96, 128]),  # Must be divisible by patch_size
        horizon=st.integers(1, 48),
        patch_size=st.sampled_from([8, 16, 24])
    )
    @settings(max_examples=50)
    def test_vanilla_patchtst_output_shape(
        self,
        batch_size: int,
        n_channels: int,
        lookback: int,
        horizon: int,
        patch_size: int
    ):
        """
        Test that VanillaPatchTST produces correct output shape.
        
        **Validates: Requirements 11.2**
        """
        # Ensure lookback is divisible by patch_size
        assume(lookback % patch_size == 0)
        assume(lookback // patch_size >= 1)
        
        # Create model
        model = VanillaPatchTST(
            n_channels=n_channels,
            lookback=lookback,
            horizon=horizon,
            patch_size=patch_size,
            d_model=64,  # Smaller for faster tests
            n_heads=4,
            n_layers=2,
            d_ff=128
        )
        model.eval()
        
        # Create input
        x = torch.randn(batch_size, n_channels, lookback)
        
        # Forward pass
        with torch.no_grad():
            predictions = model(x)
        
        # Property: Output shape should be (batch, channels, horizon)
        assert predictions.shape == (batch_size, n_channels, horizon), \
            f"Expected shape {(batch_size, n_channels, horizon)}, got {predictions.shape}"


class TestLSTMBaselineShape:
    """Tests for LSTMBaseline output shape."""
    
    @given(
        batch_size=st.integers(1, 8),
        n_channels=st.integers(1, 7),
        lookback=st.integers(10, 96),
        horizon=st.integers(1, 48)
    )
    @settings(max_examples=50)
    def test_lstm_baseline_output_shape(
        self,
        batch_size: int,
        n_channels: int,
        lookback: int,
        horizon: int
    ):
        """
        Test that LSTMBaseline produces correct output shape.
        
        **Validates: Requirements 11.3**
        """
        # Create model
        model = LSTMBaseline(
            n_channels=n_channels,
            hidden_size=64,  # Smaller for faster tests
            n_layers=2,
            horizon=horizon
        )
        model.eval()
        
        # Create input
        x = torch.randn(batch_size, n_channels, lookback)
        
        # Forward pass
        with torch.no_grad():
            predictions = model(x)
        
        # Property: Output shape should be (batch, channels, horizon)
        assert predictions.shape == (batch_size, n_channels, horizon), \
            f"Expected shape {(batch_size, n_channels, horizon)}, got {predictions.shape}"


class TestBaselineParameterCounts:
    """Tests for baseline model parameter counting."""
    
    def test_persistence_has_no_parameters(self):
        """PersistenceBaseline should have no learnable parameters."""
        baseline = PersistenceBaseline()
        # PersistenceBaseline is not an nn.Module, so no parameters
        assert not hasattr(baseline, 'parameters'), \
            "PersistenceBaseline should not have parameters attribute"
    
    def test_vanilla_patchtst_has_parameters(self):
        """VanillaPatchTST should have learnable parameters."""
        model = VanillaPatchTST(
            n_channels=7,
            lookback=96,
            horizon=24,
            patch_size=16
        )
        param_count = model.count_parameters()
        assert param_count > 0, "VanillaPatchTST should have learnable parameters"
    
    def test_lstm_baseline_has_parameters(self):
        """LSTMBaseline should have learnable parameters."""
        model = LSTMBaseline(
            n_channels=7,
            hidden_size=128,
            n_layers=2,
            horizon=24
        )
        param_count = model.count_parameters()
        assert param_count > 0, "LSTMBaseline should have learnable parameters"
