#!/usr/bin/env python
"""Main training script for MCV-PatchTST model.

This script provides the entry point for training MCV-PatchTST models
on the UCI household power consumption dataset.

Usage:
    python -m mcv_patchtst.train --config configs/hourly.yaml
    python -m mcv_patchtst.train --config configs/hourly.yaml --resume checkpoints/checkpoint.pt

**Validates: Requirements 9.1, 9.2, 9.3, 9.4, 9.5**
"""

import os
import sys
import json
import argparse
import logging
import random
from datetime import datetime
from typing import Dict, Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from mcv_patchtst.data.preprocessor import DataPreprocessor
from mcv_patchtst.data.dataset import TimeSeriesDataset
from mcv_patchtst.models.mcv_patchtst import MCVPatchTST
from mcv_patchtst.training.trainer import Trainer
from mcv_patchtst.training.config import TrainingConfig
from mcv_patchtst.training.config_loader import (
    load_config, save_config, save_config_with_checkpoint, FullConfig
)
from mcv_patchtst.evaluation.metrics import Evaluator


def setup_logging(log_dir: str, experiment_name: str) -> logging.Logger:
    """Set up logging to file and console.
    
    Args:
        log_dir: Directory for log files
        experiment_name: Name of the experiment for log file naming
        
    Returns:
        Configured logger instance
    """
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{experiment_name}_{timestamp}.log")
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging to {log_file}")
    
    return logger


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_data(config: FullConfig, logger: logging.Logger) -> tuple:
    """Load and preprocess data according to configuration.
    
    Args:
        config: Full configuration object
        logger: Logger instance
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader, norm_stats, n_channels)
    """
    logger.info(f"Loading data from {config.data.path}")
    logger.info(f"Resolution: {config.data.resolution}")
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(
        data_path=config.data.path,
        resolution=config.data.resolution
    )
    
    # Run preprocessing pipeline
    train_df, val_df, test_df, norm_stats = preprocessor.preprocess()
    
    logger.info(f"Train samples: {len(train_df)}")
    logger.info(f"Validation samples: {len(val_df)}")
    logger.info(f"Test samples: {len(test_df)}")
    
    # Convert to numpy arrays
    train_data = train_df.values
    val_data = val_df.values
    test_data = test_df.values
    
    n_channels = train_data.shape[1]
    logger.info(f"Number of channels: {n_channels}")
    
    # Create datasets
    train_dataset = TimeSeriesDataset(
        data=train_data,
        lookback=config.data.lookback,
        horizon=config.data.horizon,
        stride=1,
        patch_sizes=config.model.patch_sizes
    )
    
    val_dataset = TimeSeriesDataset(
        data=val_data,
        lookback=config.data.lookback,
        horizon=config.data.horizon,
        stride=1,
        patch_sizes=config.model.patch_sizes
    )
    
    test_dataset = TimeSeriesDataset(
        data=test_data,
        lookback=config.data.lookback,
        horizon=config.data.horizon,
        stride=1,
        patch_sizes=config.model.patch_sizes
    )
    
    logger.info(f"Train dataset size: {len(train_dataset)}")
    logger.info(f"Validation dataset size: {len(val_dataset)}")
    logger.info(f"Test dataset size: {len(test_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    
    return train_loader, val_loader, test_loader, norm_stats, n_channels


def create_model(config: FullConfig, n_channels: int, logger: logging.Logger) -> MCVPatchTST:
    """Create MCV-PatchTST model from configuration.
    
    Args:
        config: Full configuration object
        n_channels: Number of input channels
        logger: Logger instance
        
    Returns:
        Initialized MCVPatchTST model
    """
    model = MCVPatchTST(
        n_channels=n_channels,
        lookback=config.data.lookback,
        horizon=config.data.horizon,
        d_model=config.model.d_model,
        patch_sizes=config.model.patch_sizes,
        n_heads=config.model.n_heads,
        n_layers=config.model.n_layers,
        d_ff=config.model.d_ff,
        dropout=config.model.dropout,
        use_multi_scale=config.model.use_multi_scale,
        use_cross_variate=config.model.use_cross_variate,
        use_global_pos=config.model.use_global_pos
    )
    
    # Log model info
    total_params = model.count_parameters()
    logger.info(f"Model created with {total_params:,} trainable parameters")
    
    component_params = model.get_component_parameters()
    for component, count in component_params.items():
        if component != 'total':
            logger.info(f"  {component}: {count:,} parameters")
    
    return model


def save_results(
    results: Dict[str, Any],
    checkpoint_dir: str,
    filename: str = "results.json"
) -> str:
    """Save training results to JSON file.
    
    Args:
        results: Dictionary containing training results
        checkpoint_dir: Directory to save results
        filename: Name of results file
        
    Returns:
        Path to saved results file
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    results_path = os.path.join(checkpoint_dir, filename)
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    return results_path


def save_normalization_stats(
    norm_stats: Dict,
    checkpoint_dir: str,
    filename: str = "normalization_stats.json"
) -> str:
    """Save normalization statistics for inference.
    
    Args:
        norm_stats: Dictionary with normalization statistics
        checkpoint_dir: Directory to save stats
        filename: Name of stats file
        
    Returns:
        Path to saved stats file
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    stats_path = os.path.join(checkpoint_dir, filename)
    
    with open(stats_path, 'w') as f:
        json.dump(norm_stats, f, indent=2)
    
    return stats_path


def train(
    config: FullConfig,
    resume_path: Optional[str] = None,
    logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """Run complete training pipeline.
    
    Args:
        config: Full configuration object
        resume_path: Optional path to checkpoint for resuming training
        logger: Optional logger instance
        
    Returns:
        Dictionary containing training history and evaluation metrics
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    # Set random seed for reproducibility
    set_seed(config.experiment.seed)
    logger.info(f"Random seed set to {config.experiment.seed}")
    
    # Determine device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load data
    train_loader, val_loader, test_loader, norm_stats, n_channels = load_data(config, logger)
    
    # Create model
    model = create_model(config, n_channels, logger)
    
    # Create training config
    training_config = TrainingConfig(
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        batch_size=config.training.batch_size,
        max_epochs=config.training.max_epochs,
        patience=config.training.patience,
        scheduler=config.training.scheduler,
        checkpoint_dir=config.experiment.checkpoint_dir
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        device=device
    )
    
    # Resume from checkpoint if specified
    if resume_path and os.path.exists(resume_path):
        logger.info(f"Resuming training from {resume_path}")
        trainer.load_checkpoint(resume_path)
    
    # Save configuration with checkpoint
    save_config_with_checkpoint(config, config.experiment.checkpoint_dir)
    logger.info(f"Configuration saved to {config.experiment.checkpoint_dir}")
    
    # Save normalization statistics
    # Convert norm_stats to format expected by Evaluator
    norm_stats_for_eval = {
        'mean': [norm_stats[col]['mean'] for col in norm_stats],
        'std': [norm_stats[col]['std'] for col in norm_stats]
    }
    save_normalization_stats(norm_stats, config.experiment.checkpoint_dir)
    logger.info("Normalization statistics saved")
    
    # Run training
    logger.info("Starting training...")
    history = trainer.train()
    
    logger.info(f"Training completed!")
    logger.info(f"Best validation loss: {history['best_val_loss']:.6f} at epoch {history['best_epoch'] + 1}")
    
    # Load best model for evaluation
    best_model_path = os.path.join(config.experiment.checkpoint_dir, 'best_model.pt')
    if os.path.exists(best_model_path):
        logger.info(f"Loading best model from {best_model_path}")
        trainer.load_checkpoint(best_model_path)
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        norm_stats=norm_stats_for_eval,
        device=device
    )
    
    test_metrics = evaluator.evaluate()
    
    logger.info("Test set metrics:")
    logger.info(f"  MAE:  {test_metrics['mae']:.4f}")
    logger.info(f"  RMSE: {test_metrics['rmse']:.4f}")
    logger.info(f"  MAPE: {test_metrics['mape']:.2f}%")
    logger.info(f"  R²:   {test_metrics['r2']:.4f}")
    
    # Compile results
    results = {
        'experiment_name': config.experiment.name,
        'config': config.to_dict(),
        'training_history': history,
        'test_metrics': test_metrics,
        'model_parameters': model.count_parameters(),
        'component_parameters': model.get_component_parameters()
    }
    
    # Save results
    results_path = save_results(results, config.experiment.checkpoint_dir)
    logger.info(f"Results saved to {results_path}")
    
    # Save training history separately for easy plotting
    history_path = os.path.join(config.experiment.checkpoint_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training history saved to {history_path}")
    
    return results


def main():
    """Main entry point for training script."""
    parser = argparse.ArgumentParser(
        description='Train MCV-PatchTST model for household load forecasting'
    )
    parser.add_argument(
        '--config', '-c',
        type=str,
        required=True,
        help='Path to YAML configuration file'
    )
    parser.add_argument(
        '--resume', '-r',
        type=str,
        default=None,
        help='Path to checkpoint for resuming training'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Override random seed from config'
    )
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default=None,
        help='Override checkpoint directory from config'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.seed is not None:
        config.experiment.seed = args.seed
    
    if args.checkpoint_dir is not None:
        config.experiment.checkpoint_dir = args.checkpoint_dir
    
    # Set up logging
    log_dir = os.path.join(config.experiment.checkpoint_dir, 'logs')
    logger = setup_logging(log_dir, config.experiment.name)
    
    logger.info(f"Configuration loaded from {args.config}")
    logger.info(f"Experiment: {config.experiment.name}")
    
    # Run training
    try:
        results = train(config, resume_path=args.resume, logger=logger)
        logger.info("Training completed successfully!")
        return 0
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        return 1
    except Exception as e:
        logger.exception(f"Training failed with error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())
