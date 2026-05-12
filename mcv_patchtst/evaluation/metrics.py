"""Evaluation metrics for MCV-PatchTST forecasting models.

This module provides the Evaluator class for computing forecasting metrics
(MAE, RMSE, MAPE, R²) with support for denormalization.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple
import torch.nn as nn


class Evaluator:
    """Model evaluation with standard metrics.
    
    Evaluates forecasting models using MAE, RMSE, MAPE, and R² metrics.
    Supports denormalization of predictions and targets before metric computation.
    
    Attributes:
        model: Trained PyTorch model
        test_loader: DataLoader for test data
        norm_stats: Normalization statistics for denormalization
        device: Device to run evaluation on
    """
    
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        norm_stats: Optional[Dict] = None,
        device: Optional[torch.device] = None
    ):
        """Initialize the Evaluator.
        
        Args:
            model: Trained model to evaluate
            test_loader: DataLoader containing test data
            norm_stats: Dictionary with 'mean' and 'std' arrays for denormalization.
                       If None, no denormalization is applied.
            device: Device to run evaluation on. If None, uses CUDA if available.
        """
        self.model = model
        self.test_loader = test_loader
        self.norm_stats = norm_stats
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
    
    def denormalize(self, data: np.ndarray) -> np.ndarray:
        """Denormalize data using stored statistics.
        
        Args:
            data: Normalized data array of shape (..., C) or (batch, C, H)
            
        Returns:
            Denormalized data array
        """
        if self.norm_stats is None:
            return data
        
        mean = np.array(self.norm_stats['mean'])
        std = np.array(self.norm_stats['std'])
        
        # Handle different input shapes
        # Data shape: (batch, C, H) -> need to broadcast mean/std correctly
        if data.ndim == 3:
            # Reshape mean/std to (1, C, 1) for broadcasting
            mean = mean.reshape(1, -1, 1)
            std = std.reshape(1, -1, 1)
        elif data.ndim == 2:
            # Shape (batch, C) or (C, H)
            mean = mean.reshape(1, -1)
            std = std.reshape(1, -1)
        
        return data * std + mean
    
    def evaluate(self, denormalize: bool = True, target_only: bool = False) -> Dict[str, float]:
        """Compute all metrics on test set.
        
        Runs the model on all test data, optionally denormalizes predictions
        and targets, then computes MAE, RMSE, MAPE, and R² metrics.
        
        Args:
            denormalize: If True, denormalize predictions and targets before
                        computing metrics. If False, compute metrics on normalized
                        data (matching official PatchTST paper methodology).
            target_only: If True, compute metrics only on the first channel
                        (Global_active_power), matching standard forecasting
                        evaluation practice.
        
        Returns:
            Dictionary with keys 'mae', 'rmse', 'mse', 'mape', 'r2' containing
            the computed metric values.
        """
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in self.test_loader:
                batch_x = batch_x.to(self.device)
                predictions = self.model(batch_x)
                
                # Move to CPU and convert to numpy
                preds_np = predictions.cpu().numpy()
                targets_np = batch_y.numpy()
                
                all_preds.append(preds_np)
                all_targets.append(targets_np)
        
        # Concatenate all batches
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        
        # Denormalize if requested and statistics are provided
        if denormalize:
            all_preds = self.denormalize(all_preds)
            all_targets = self.denormalize(all_targets)
        
        # Extract only target channel (first channel = Global_active_power) if requested
        if target_only:
            # Shape is (batch, C, H) -> extract channel 0
            all_preds = all_preds[:, 0, :]  # (batch, H)
            all_targets = all_targets[:, 0, :]  # (batch, H)
        
        # Flatten for metric computation
        preds_flat = all_preds.flatten()
        targets_flat = all_targets.flatten()
        
        return {
            'mae': self.compute_mae(preds_flat, targets_flat),
            'mse': self.compute_mse(preds_flat, targets_flat),
            'rmse': self.compute_rmse(preds_flat, targets_flat),
            'mape': self.compute_mape(preds_flat, targets_flat),
            'r2': self.compute_r2(preds_flat, targets_flat)
        }
    
    @staticmethod
    def compute_mse(pred: np.ndarray, target: np.ndarray) -> float:
        """Compute Mean Squared Error.
        
        MSE = mean((pred - target)^2)
        
        Args:
            pred: Predicted values array
            target: Ground truth values array
            
        Returns:
            Mean squared error value
        """
        return float(np.mean((pred - target) ** 2))
    
    @staticmethod
    def compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
        """Compute Mean Absolute Error.
        
        MAE = mean(|pred - target|)
        
        Args:
            pred: Predicted values array
            target: Ground truth values array
            
        Returns:
            Mean absolute error value
        """
        return float(np.mean(np.abs(pred - target)))
    
    @staticmethod
    def compute_rmse(pred: np.ndarray, target: np.ndarray) -> float:
        """Compute Root Mean Squared Error.
        
        RMSE = sqrt(mean((pred - target)^2))
        
        Args:
            pred: Predicted values array
            target: Ground truth values array
            
        Returns:
            Root mean squared error value
        """
        return float(np.sqrt(np.mean((pred - target) ** 2)))
    
    @staticmethod
    def compute_mape(pred: np.ndarray, target: np.ndarray, epsilon: float = 0.01) -> float:
        """Compute Mean Absolute Percentage Error.
        
        MAPE = mean(|pred - target| / |target|) * 100 for targets above threshold
        
        Args:
            pred: Predicted values array
            target: Ground truth values array
            epsilon: Minimum absolute value threshold for targets to include.
                    Default is 0.01 to avoid division by near-zero values.
            
        Returns:
            Mean absolute percentage error value (as percentage)
            
        Note:
            Only computes over target values with |target| > epsilon to avoid
            division by near-zero values causing numerical instability.
            Returns 0.0 if no target values meet the threshold.
        """
        # Filter out near-zero values in target to avoid division instability
        # Use a reasonable threshold (0.01) to exclude values that would cause
        # extremely large percentage errors
        mask = np.abs(target) > epsilon
        if not np.any(mask):
            return 0.0
        return float(np.mean(np.abs((pred[mask] - target[mask]) / target[mask])) * 100)
    
    @staticmethod
    def compute_r2(pred: np.ndarray, target: np.ndarray) -> float:
        """Compute Coefficient of Determination (R²).
        
        R² = 1 - SS_res / SS_tot
        where SS_res = sum((target - pred)^2)
              SS_tot = sum((target - mean(target))^2)
        
        Args:
            pred: Predicted values array
            target: Ground truth values array
            
        Returns:
            R-squared coefficient value
            
        Note:
            Returns 1.0 if both SS_res and SS_tot are zero (perfect prediction
            of constant values). Returns 0.0 if SS_tot is zero but SS_res is not.
        """
        ss_res = np.sum((target - pred) ** 2)
        ss_tot = np.sum((target - np.mean(target)) ** 2)
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return float(1 - ss_res / ss_tot)
