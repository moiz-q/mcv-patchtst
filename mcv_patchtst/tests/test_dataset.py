"""Property-based tests for MCV-PatchTST TimeSeriesDataset."""

import numpy as np
import torch
import pytest
from hypothesis import given, strategies as st, settings, assume
from hypothesis.extra.numpy import arrays

from mcv_patchtst.data.dataset import TimeSeriesDataset


class TestDatasetShapeConsistency:
    """Tests for dataset shape consistency - Property 5."""
    
    @given(
        lookback=st.integers(8, 96),
        horizon=st.integers(1, 48),
        n_channels=st.integers(1, 10),
        n_timesteps=st.integers(200, 500),
        stride=st.integers(1, 5)
    )
    @settings(max_examples=100)
    def test_dataset_shape_consistency(
        self,
        lookback: int,
        horizon: int,
        n_channels: int,
        n_timesteps: int,
        stride: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 5: Dataset Shape Consistency**
        
        *For any* lookback window L, forecast horizon H, and number of channels C,
        all samples from the dataset should have input shape (C, L) and target
        shape (C, H).
        
        **Validates: Requirements 2.1, 2.4**
        """
        # Ensure we have enough timesteps for at least one sample
        min_required = lookback + horizon
        assume(n_timesteps >= min_required)
        
        # Generate random time series data of shape (T, C)
        data = np.random.randn(n_timesteps, n_channels).astype(np.float32)
        
        # Create dataset
        dataset = TimeSeriesDataset(
            data=data,
            lookback=lookback,
            horizon=horizon,
            stride=stride
        )
        
        # Property: dataset should have at least one sample
        assert len(dataset) > 0, "Dataset should have at least one sample"
        
        # Property: all samples should have consistent shapes
        expected_input_shape = (n_channels, lookback)
        expected_target_shape = (n_channels, horizon)
        
        # Check a subset of samples (first, middle, last)
        indices_to_check = [0, len(dataset) // 2, len(dataset) - 1]
        indices_to_check = list(set(indices_to_check))  # Remove duplicates
        
        for idx in indices_to_check:
            input_tensor, target_tensor = dataset[idx]
            
            # Check input shape
            assert input_tensor.shape == expected_input_shape, \
                f"Sample {idx}: input shape {input_tensor.shape} != expected {expected_input_shape}"
            
            # Check target shape
            assert target_tensor.shape == expected_target_shape, \
                f"Sample {idx}: target shape {target_tensor.shape} != expected {expected_target_shape}"
            
            # Check tensor types
            assert input_tensor.dtype == torch.float32, \
                f"Sample {idx}: input dtype should be float32"
            assert target_tensor.dtype == torch.float32, \
                f"Sample {idx}: target dtype should be float32"
    
    @given(
        lookback=st.integers(8, 48),
        horizon=st.integers(1, 24),
        n_channels=st.integers(1, 7),
        n_timesteps=st.integers(100, 300)
    )
    @settings(max_examples=100)
    def test_all_samples_shape_consistency(
        self,
        lookback: int,
        horizon: int,
        n_channels: int,
        n_timesteps: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 5: Dataset Shape Consistency (exhaustive)**
        
        *For any* dataset configuration, ALL samples should have the correct shapes.
        This is a more exhaustive check that iterates through all samples.
        
        **Validates: Requirements 2.1, 2.4**
        """
        # Ensure we have enough timesteps
        min_required = lookback + horizon
        assume(n_timesteps >= min_required)
        
        # Generate random time series data
        data = np.random.randn(n_timesteps, n_channels).astype(np.float32)
        
        # Create dataset with stride=1 for maximum samples
        dataset = TimeSeriesDataset(
            data=data,
            lookback=lookback,
            horizon=horizon,
            stride=1
        )
        
        expected_input_shape = (n_channels, lookback)
        expected_target_shape = (n_channels, horizon)
        
        # Check ALL samples
        for idx in range(len(dataset)):
            input_tensor, target_tensor = dataset[idx]
            
            assert input_tensor.shape == expected_input_shape, \
                f"Sample {idx}: input shape mismatch"
            assert target_tensor.shape == expected_target_shape, \
                f"Sample {idx}: target shape mismatch"


class TestDatasetValidation:
    """Tests for dataset validation and edge cases."""
    
    def test_invalid_data_shape_1d(self):
        """Test that 1D data raises ValueError."""
        data = np.random.randn(100)
        with pytest.raises(ValueError, match="must be 2D"):
            TimeSeriesDataset(data=data, lookback=10, horizon=5)
    
    def test_invalid_data_shape_3d(self):
        """Test that 3D data raises ValueError."""
        data = np.random.randn(100, 5, 3)
        with pytest.raises(ValueError, match="must be 2D"):
            TimeSeriesDataset(data=data, lookback=10, horizon=5)
    
    def test_empty_data(self):
        """Test that empty data raises ValueError."""
        data = np.random.randn(0, 5)
        with pytest.raises(ValueError, match="cannot be empty"):
            TimeSeriesDataset(data=data, lookback=10, horizon=5)
    
    def test_zero_channels(self):
        """Test that zero channels raises ValueError."""
        data = np.random.randn(100, 0)
        with pytest.raises(ValueError, match="at least one channel"):
            TimeSeriesDataset(data=data, lookback=10, horizon=5)
    
    def test_invalid_lookback(self):
        """Test that non-positive lookback raises ValueError."""
        data = np.random.randn(100, 5)
        with pytest.raises(ValueError, match="Lookback must be positive"):
            TimeSeriesDataset(data=data, lookback=0, horizon=5)
        with pytest.raises(ValueError, match="Lookback must be positive"):
            TimeSeriesDataset(data=data, lookback=-1, horizon=5)
    
    def test_invalid_horizon(self):
        """Test that non-positive horizon raises ValueError."""
        data = np.random.randn(100, 5)
        with pytest.raises(ValueError, match="Horizon must be positive"):
            TimeSeriesDataset(data=data, lookback=10, horizon=0)
        with pytest.raises(ValueError, match="Horizon must be positive"):
            TimeSeriesDataset(data=data, lookback=10, horizon=-1)
    
    def test_invalid_stride(self):
        """Test that non-positive stride raises ValueError."""
        data = np.random.randn(100, 5)
        with pytest.raises(ValueError, match="Stride must be positive"):
            TimeSeriesDataset(data=data, lookback=10, horizon=5, stride=0)
    
    def test_data_too_short(self):
        """Test that data shorter than lookback+horizon raises ValueError."""
        data = np.random.randn(20, 5)
        with pytest.raises(ValueError, match="too short"):
            TimeSeriesDataset(data=data, lookback=15, horizon=10)
    
    def test_patch_size_larger_than_lookback(self):
        """Test that patch size larger than lookback raises ValueError."""
        data = np.random.randn(100, 5)
        with pytest.raises(ValueError, match="larger than lookback"):
            TimeSeriesDataset(
                data=data,
                lookback=16,
                horizon=5,
                patch_sizes=[8, 16, 24]  # 24 > 16
            )
    
    def test_index_out_of_bounds(self):
        """Test that out-of-bounds index raises IndexError."""
        data = np.random.randn(100, 5)
        dataset = TimeSeriesDataset(data=data, lookback=10, horizon=5)
        
        with pytest.raises(IndexError):
            _ = dataset[len(dataset)]
        
        with pytest.raises(IndexError):
            _ = dataset[-1]


class TestDatasetProperties:
    """Tests for dataset property accessors."""
    
    def test_n_channels_property(self):
        """Test n_channels property returns correct value."""
        data = np.random.randn(100, 7)
        dataset = TimeSeriesDataset(data=data, lookback=10, horizon=5)
        assert dataset.n_channels == 7
    
    def test_input_shape_property(self):
        """Test input_shape property returns correct value."""
        data = np.random.randn(100, 7)
        dataset = TimeSeriesDataset(data=data, lookback=24, horizon=12)
        assert dataset.input_shape == (7, 24)
    
    def test_target_shape_property(self):
        """Test target_shape property returns correct value."""
        data = np.random.randn(100, 7)
        dataset = TimeSeriesDataset(data=data, lookback=24, horizon=12)
        assert dataset.target_shape == (7, 12)
    
    def test_len_calculation(self):
        """Test that __len__ returns correct number of samples."""
        data = np.random.randn(100, 5)
        
        # With stride=1: (100 - 10 - 5) // 1 + 1 = 86
        dataset = TimeSeriesDataset(data=data, lookback=10, horizon=5, stride=1)
        assert len(dataset) == 86
        
        # With stride=2: (100 - 10 - 5) // 2 + 1 = 43
        dataset = TimeSeriesDataset(data=data, lookback=10, horizon=5, stride=2)
        assert len(dataset) == 43
