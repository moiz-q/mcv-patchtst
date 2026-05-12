"""Property-based tests for MCV-PatchTST DataPreprocessor."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, strategies as st, settings, assume
from hypothesis.extra.numpy import arrays

from mcv_patchtst.data.preprocessor import DataPreprocessor


class TestNormalizationRoundTrip:
    """Tests for normalization round-trip - Property 1."""
    
    @given(
        data=arrays(
            dtype=np.float64,
            shape=st.tuples(st.integers(10, 100), st.integers(1, 7)),
            elements=st.floats(-1000, 1000, allow_nan=False, allow_infinity=False)
        )
    )
    @settings(max_examples=100)
    def test_normalization_round_trip(self, data: np.ndarray):
        """
        **Feature: mcv-patchtst-forecasting, Property 1: Normalization Round-Trip**
        
        *For any* valid time series data, normalizing and then denormalizing using
        the stored statistics should produce values approximately equal to the
        original data (within floating-point tolerance).
        
        **Validates: Requirements 1.4, 7.3**
        """
        # Skip if any column has zero variance (constant values)
        stds = np.std(data, axis=0)
        assume(np.all(stds > 1e-10))
        
        # Create DataFrame from data
        columns = [f'col_{i}' for i in range(data.shape[1])]
        df = pd.DataFrame(data, columns=columns)
        
        # Apply normalization
        preprocessor = DataPreprocessor()
        normalized_df, stats = preprocessor.normalize(df)
        
        # Apply denormalization
        normalized_array = normalized_df.values
        denormalized = preprocessor.denormalize(normalized_array, stats)
        
        # Property: denormalized data should be approximately equal to original
        np.testing.assert_allclose(
            denormalized, data, rtol=1e-5, atol=1e-10,
            err_msg="Denormalized data should match original data"
        )


class TestMissingValueElimination:
    """Tests for missing value elimination - Property 2."""
    
    @given(
        data=arrays(
            dtype=np.float64,
            shape=st.tuples(st.integers(10, 100), st.integers(1, 7)),
            elements=st.floats(-100, 100, allow_nan=False, allow_infinity=False)
        ),
        nan_fraction=st.floats(0.01, 0.3)
    )
    @settings(max_examples=100)
    def test_missing_value_elimination(self, data: np.ndarray, nan_fraction: float):
        """
        **Feature: mcv-patchtst-forecasting, Property 2: Missing Value Elimination**
        
        *For any* dataset with missing values (NaN), after preprocessing via linear
        interpolation, the output should contain zero NaN values.
        
        **Validates: Requirements 1.2**
        """
        # Create DataFrame from data
        columns = [f'col_{i}' for i in range(data.shape[1])]
        df = pd.DataFrame(data.copy(), columns=columns)
        
        # Introduce NaN values at random positions
        n_nans = max(1, int(data.size * nan_fraction))
        rng = np.random.default_rng(42)
        nan_indices = rng.choice(data.size, size=n_nans, replace=False)
        flat_data = df.values.flatten()
        flat_data[nan_indices] = np.nan
        df = pd.DataFrame(
            flat_data.reshape(data.shape),
            columns=columns
        )
        
        # Verify we have NaN values before processing
        assert df.isna().sum().sum() > 0, "Test setup: should have NaN values"
        
        # Apply missing value handler
        preprocessor = DataPreprocessor()
        result = preprocessor.handle_missing_values(df)
        
        # Property: output should have zero missing values
        assert result.isna().sum().sum() == 0, \
            "Output DataFrame should contain no missing values after interpolation"


class TestOutlierBounds:
    """Tests for outlier bounds - Property 3."""
    
    @given(
        data=arrays(
            dtype=np.float64,
            shape=st.tuples(st.integers(50, 200), st.integers(1, 7)),
            elements=st.floats(-100, 100, allow_nan=False, allow_infinity=False)
        )
    )
    @settings(max_examples=100)
    def test_outlier_bounds(self, data: np.ndarray):
        """
        **Feature: mcv-patchtst-forecasting, Property 3: Outlier Bounds**
        
        *For any* preprocessed dataset, all values should be within 3 standard
        deviations of the ORIGINAL mean (no outliers remain after clipping).
        
        **Validates: Requirements 1.3**
        """
        # Skip if any column has zero variance
        stds = np.std(data, axis=0)
        assume(np.all(stds > 1e-10))
        
        # Create DataFrame from data
        columns = [f'col_{i}' for i in range(data.shape[1])]
        df = pd.DataFrame(data, columns=columns)
        
        # Compute bounds from ORIGINAL data before clipping
        original_bounds = {}
        for col in columns:
            mean = df[col].mean()
            std = df[col].std()
            original_bounds[col] = {
                'lower': mean - 3.0 * std,
                'upper': mean + 3.0 * std
            }
        
        # Apply outlier removal
        preprocessor = DataPreprocessor()
        result = preprocessor.remove_outliers(df, n_std=3.0)
        
        # Property: all values should be within 3 std of ORIGINAL mean
        for col in result.columns:
            col_data = result[col].values
            lower_bound = original_bounds[col]['lower']
            upper_bound = original_bounds[col]['upper']
            
            # Allow small tolerance for floating point
            assert np.all(col_data >= lower_bound - 1e-10), \
                f"Column {col} has values below lower bound"
            assert np.all(col_data <= upper_bound + 1e-10), \
                f"Column {col} has values above upper bound"


class TestChronologicalSplitRatios:
    """Tests for chronological split ratios - Property 4."""
    
    @given(
        n_samples=st.integers(100, 1000)
    )
    @settings(max_examples=100)
    def test_chronological_split_ratios(self, n_samples: int):
        """
        **Feature: mcv-patchtst-forecasting, Property 4: Chronological Split Ratios**
        
        *For any* dataset split into train/val/test, the sizes should match
        60%/20%/20% ratios (within rounding tolerance), and the data should
        remain chronologically ordered.
        
        **Validates: Requirements 1.6**
        """
        # Create DataFrame with sequential timestamps
        dates = pd.date_range('2020-01-01', periods=n_samples, freq='h')
        data = np.random.randn(n_samples, 3)
        df = pd.DataFrame(data, index=dates, columns=['col_0', 'col_1', 'col_2'])
        
        # Apply split
        preprocessor = DataPreprocessor()
        train_df, val_df, test_df = preprocessor.split_data(df)
        
        # Property 1: sizes should match 60/20/20 ratios (within rounding)
        expected_train = int(n_samples * 0.6)
        expected_val = int(n_samples * 0.8) - expected_train
        expected_test = n_samples - expected_train - expected_val
        
        # Allow for rounding differences of 1
        assert abs(len(train_df) - expected_train) <= 1, \
            f"Train size {len(train_df)} should be ~{expected_train}"
        assert abs(len(val_df) - expected_val) <= 1, \
            f"Val size {len(val_df)} should be ~{expected_val}"
        assert abs(len(test_df) - expected_test) <= 1, \
            f"Test size {len(test_df)} should be ~{expected_test}"
        
        # Property 2: total should equal original
        assert len(train_df) + len(val_df) + len(test_df) == n_samples, \
            "Total split size should equal original size"
        
        # Property 3: chronological ordering preserved
        if len(train_df) > 0 and len(val_df) > 0:
            assert train_df.index[-1] < val_df.index[0], \
                "Last train timestamp should be < first val timestamp"
        
        if len(val_df) > 0 and len(test_df) > 0:
            assert val_df.index[-1] < test_df.index[0], \
                "Last val timestamp should be < first test timestamp"
