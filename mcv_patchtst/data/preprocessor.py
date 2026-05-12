"""Data preprocessing module for UCI household power consumption dataset."""

import os
from typing import Dict, Tuple, Optional
import pandas as pd
import numpy as np

# Local cache path for UCI dataset
CACHE_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'data_cache')
CACHE_FILE = os.path.join(CACHE_DIR, 'uci_household_power.pkl')


class DataPreprocessor:
    """Handles UCI dataset loading and preprocessing."""
    
    def __init__(self, data_path: Optional[str] = None, resolution: str = 'hourly'):
        """
        Args:
            data_path: Path to UCI dataset file (optional, uses cache if available)
            resolution: One of 'minutely', 'hourly', 'daily', 'weekly'
        """
        self.data_path = data_path
        valid_resolutions = ['minutely', 'hourly', 'daily', 'weekly']
        if resolution not in valid_resolutions:
            raise ValueError(f"Invalid resolution '{resolution}'. Must be one of {valid_resolutions}")
        self.resolution = resolution
        self.norm_stats: Dict = {}
    
    def load_data(self) -> pd.DataFrame:
        """Load raw UCI dataset with all columns.
        
        Loads from local cache if available, otherwise fetches from UCI repository.
        
        Returns:
            DataFrame with datetime index and all power consumption columns:
            - Global_active_power
            - Global_reactive_power
            - Voltage
            - Global_intensity
            - Sub_metering_1
            - Sub_metering_2
            - Sub_metering_3
        """
        # Try to load from cache first
        if os.path.exists(CACHE_FILE):
            df = pd.read_pickle(CACHE_FILE)
            return df
        
        # Try to load from provided data_path
        if self.data_path and os.path.exists(self.data_path):
            df = pd.read_csv(
                self.data_path,
                sep=';',
                na_values=['?'],
                low_memory=False
            )
            
            # Parse datetime from Date and Time columns
            if 'Date' in df.columns and 'Time' in df.columns:
                df['datetime'] = pd.to_datetime(
                    df['Date'] + ' ' + df['Time'],
                    format='%d/%m/%Y %H:%M:%S'
                )
                df = df.drop(columns=['Date', 'Time'])
                df = df.set_index('datetime')
            
            # Convert numeric columns to float
            numeric_cols = [
                'Global_active_power', 'Global_reactive_power', 'Voltage',
                'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3'
            ]
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            return df
        
        # Fetch from UCI repository
        try:
            from ucimlrepo import fetch_ucirepo
            dataset = fetch_ucirepo(id=235)
            df = dataset.data.features.copy()
            
            # Parse datetime from Date and Time columns if present
            if 'Date' in df.columns and 'Time' in df.columns:
                df['datetime'] = pd.to_datetime(
                    df['Date'] + ' ' + df['Time'],
                    format='%d/%m/%Y %H:%M:%S'
                )
                df = df.drop(columns=['Date', 'Time'])
                df = df.set_index('datetime')
            
            # Convert numeric columns to float
            numeric_cols = [
                'Global_active_power', 'Global_reactive_power', 'Voltage',
                'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3'
            ]
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Save to cache
            os.makedirs(CACHE_DIR, exist_ok=True)
            df.to_pickle(CACHE_FILE)
            
            return df
        except ImportError:
            raise ImportError(
                "ucimlrepo package not installed. Install with: pip install ucimlrepo"
            )
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply linear interpolation for missing values.
        
        Args:
            df: Input DataFrame with potential missing values (NaN)
            
        Returns:
            DataFrame with no missing values, interpolated linearly
        """
        # Apply linear interpolation
        result = df.interpolate(method='linear', limit_direction='both')
        
        # Handle any remaining NaN at boundaries with forward/backward fill
        result = result.ffill().bfill()
        
        return result
    
    def remove_outliers(self, df: pd.DataFrame, n_std: float = 3.0) -> pd.DataFrame:
        """Remove/clip outliers beyond n standard deviations.
        
        Args:
            df: Input DataFrame
            n_std: Number of standard deviations for outlier threshold (default 3.0)
            
        Returns:
            DataFrame with outliers clipped to bounds
        """
        result = df.copy()
        
        for col in result.columns:
            mean = result[col].mean()
            std = result[col].std()
            
            if std > 0:  # Avoid issues with constant columns
                lower_bound = mean - n_std * std
                upper_bound = mean + n_std * std
                result[col] = result[col].clip(lower=lower_bound, upper=upper_bound)
        
        return result
    
    def aggregate_resolution(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate to specified temporal resolution using mean aggregation.
        
        Args:
            df: Input DataFrame with datetime index
            
        Returns:
            DataFrame resampled to the specified resolution
        """
        if self.resolution == 'minutely':
            return df  # No aggregation needed
        
        resample_map = {
            'hourly': 'h',
            'daily': 'D',
            'weekly': 'W'
        }
        
        rule = resample_map.get(self.resolution)
        if rule:
            return df.resample(rule).mean()
        
        return df
    
    def normalize(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Apply z-score normalization, return normalized data and stats.
        
        Args:
            df: Input DataFrame to normalize
            
        Returns:
            Tuple of (normalized DataFrame, stats dict with mean/std per column)
        """
        stats = {}
        result = df.copy()
        
        for col in result.columns:
            mean = result[col].mean()
            std = result[col].std()
            
            # Avoid division by zero for constant columns
            if std == 0:
                std = 1.0
            
            stats[col] = {'mean': float(mean), 'std': float(std)}
            result[col] = (result[col] - mean) / std
        
        self.norm_stats = stats
        return result, stats
    
    def denormalize(self, data: np.ndarray, stats: Dict) -> np.ndarray:
        """Denormalize data using stored statistics.
        
        Args:
            data: Normalized array of shape (N, num_features) or (N,)
            stats: Dictionary with normalization statistics per column
            
        Returns:
            Denormalized array
        """
        if data.ndim == 1:
            # Single column - use first stat
            col_stats = list(stats.values())[0]
            return data * col_stats['std'] + col_stats['mean']
        
        result = data.copy()
        col_names = list(stats.keys())
        
        for i, col in enumerate(col_names):
            if i < result.shape[1]:
                result[:, i] = result[:, i] * stats[col]['std'] + stats[col]['mean']
        
        return result
    
    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Chronological split: 60% train, 20% val, 20% test.
        
        Args:
            df: Input DataFrame to split
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        n = len(df)
        train_end = int(n * 0.6)
        val_end = int(n * 0.8)
        
        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]
        
        return train_df, val_df, test_df
    
    def preprocess(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        """Run full preprocessing pipeline.
        
        Returns:
            Tuple of (train_df, val_df, test_df, norm_stats)
        """
        # Load data
        df = self.load_data()
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Remove outliers
        df = self.remove_outliers(df)
        
        # Aggregate to resolution
        df = self.aggregate_resolution(df)
        
        # Normalize
        df, stats = self.normalize(df)
        
        # Split
        train_df, val_df, test_df = self.split_data(df)
        
        return train_df, val_df, test_df, stats
