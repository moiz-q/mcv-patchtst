#!/usr/bin/env python
"""Evaluation script for MCV-PatchTST and baseline models.

This script provides comprehensive evaluation capabilities for trained models
on the UCI household power consumption dataset.

Features:
- Load trained model checkpoints
- Evaluate on test data with denormalization
- Compute MAE, RMSE, MAPE, R² metrics
- Compare multiple models side-by-side
- Support for all baseline models (Persistence, VanillaPatchTST, LSTM)

Usage:
    # Evaluate a single model
    python -m mcv_patchtst.evaluate --checkpoint checkpoints/best_model.pt --config configs/hourly.yaml
    
    # Compare multiple models
    python -m mcv_patchtst.evaluate --compare --config configs/hourly.yaml \
        --checkpoints checkpoints/mcv_patchtst/best_model.pt checkpoints/vanilla/best_model.pt
    
    # Evaluate with baselines
    python -m mcv_patchtst.evaluate --checkpoint checkpoints/best_model.pt --config configs/hourly.yaml \
        --include-baselines

**Validates: Requirements 10.1, 10.2, 10.3, 10.4, 11.4**
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from mcv_patchtst.data.preprocessor import DataPreprocessor
from mcv_patchtst.data.dataset import TimeSeriesDataset
from mcv_patchtst.models.mcv_patchtst import MCVPatchTST
from mcv_patchtst.models.baselines import PersistenceBaseline, VanillaPatchTST, LSTMBaseline
from mcv_patchtst.training.config_loader import load_config, FullConfig
from mcv_patchtst.evaluation.metrics import Evaluator


def setup_logging(verbose: bool = False) -> logging.Logger:
    """Set up logging to console.
    
    Args:
        verbose: Enable verbose logging
        
    Returns:
        Configured logger instance
    """
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    return logging.getLogger(__name__)


def load_test_data(
    config: FullConfig,
    logger: logging.Logger
) -> Tuple[DataLoader, Dict, int]:
    """Load and preprocess test data.
    
    Args:
        config: Full configuration object
        logger: Logger instance
        
    Returns:
        Tuple of (test_loader, norm_stats_for_eval, n_channels)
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
    
    logger.info(f"Test samples: {len(test_df)}")
    
    # Convert to numpy array
    test_data = test_df.values
    n_channels = test_data.shape[1]
    logger.info(f"Number of channels: {n_channels}")
    
    # Create test dataset
    test_dataset = TimeSeriesDataset(
        data=test_data,
        lookback=config.data.lookback,
        horizon=config.data.horizon,
        stride=1,
        patch_sizes=config.model.patch_sizes
    )
    
    logger.info(f"Test dataset size: {len(test_dataset)}")
    
    # Create test loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    
    # Convert norm_stats to format expected by Evaluator
    norm_stats_for_eval = {
        'mean': [norm_stats[col]['mean'] for col in norm_stats],
        'std': [norm_stats[col]['std'] for col in norm_stats]
    }
    
    return test_loader, norm_stats_for_eval, n_channels



def load_model_checkpoint(
    checkpoint_path: str,
    config: FullConfig,
    n_channels: int,
    device: torch.device,
    logger: logging.Logger
) -> MCVPatchTST:
    """Load MCV-PatchTST model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        config: Full configuration object
        n_channels: Number of input channels
        device: Device to load model on
        logger: Logger instance
        
    Returns:
        Loaded MCVPatchTST model
    """
    logger.info(f"Loading model from {checkpoint_path}")
    
    # Create model with config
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
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        # Assume checkpoint is the state dict itself
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    logger.info(f"Model loaded with {model.count_parameters():,} parameters")
    
    return model


def create_baseline_models(
    config: FullConfig,
    n_channels: int,
    device: torch.device,
    logger: logging.Logger,
    baseline_dir: Optional[str] = None
) -> Dict[str, Any]:
    """Create baseline models for comparison.
    
    Args:
        config: Full configuration object
        n_channels: Number of input channels
        device: Device to create models on
        logger: Logger instance
        baseline_dir: Optional directory with trained baseline checkpoints
        
    Returns:
        Dictionary mapping model names to model instances
    """
    baselines = {}
    
    # Persistence baseline (no parameters)
    baselines['Persistence'] = PersistenceBaseline()
    logger.info("Created Persistence baseline")
    
    # Vanilla PatchTST
    vanilla = VanillaPatchTST(
        n_channels=n_channels,
        lookback=config.data.lookback,
        horizon=config.data.horizon,
        patch_size=16,  # Fixed patch size for vanilla
        d_model=config.model.d_model,
        n_heads=config.model.n_heads,
        n_layers=config.model.n_layers,
        d_ff=config.model.d_ff,
        dropout=config.model.dropout
    )
    
    # Try to load trained weights
    if baseline_dir:
        vanilla_ckpt = os.path.join(baseline_dir, 'vanilla_patchtst.pt')
        if os.path.exists(vanilla_ckpt):
            ckpt = torch.load(vanilla_ckpt, map_location=device)
            if 'model_state_dict' in ckpt:
                vanilla.load_state_dict(ckpt['model_state_dict'])
            else:
                vanilla.load_state_dict(ckpt)
            logger.info(f"Loaded trained VanillaPatchTST from {vanilla_ckpt}")
        else:
            logger.warning(f"No trained VanillaPatchTST found at {vanilla_ckpt}, using random weights")
    
    vanilla.to(device)
    vanilla.eval()
    baselines['VanillaPatchTST'] = vanilla
    logger.info(f"Created VanillaPatchTST with {vanilla.count_parameters():,} parameters")
    
    # LSTM baseline
    lstm = LSTMBaseline(
        n_channels=n_channels,
        hidden_size=128,
        n_layers=2,
        horizon=config.data.horizon,
        dropout=config.model.dropout
    )
    
    # Try to load trained weights
    if baseline_dir:
        lstm_ckpt = os.path.join(baseline_dir, 'lstm.pt')
        if os.path.exists(lstm_ckpt):
            ckpt = torch.load(lstm_ckpt, map_location=device)
            if 'model_state_dict' in ckpt:
                lstm.load_state_dict(ckpt['model_state_dict'])
            else:
                lstm.load_state_dict(ckpt)
            logger.info(f"Loaded trained LSTM from {lstm_ckpt}")
        else:
            logger.warning(f"No trained LSTM found at {lstm_ckpt}, using random weights")
    
    lstm.to(device)
    lstm.eval()
    baselines['LSTM'] = lstm
    logger.info(f"Created LSTM baseline with {lstm.count_parameters():,} parameters")
    
    return baselines


def evaluate_model(
    model: Any,
    test_loader: DataLoader,
    norm_stats: Dict,
    device: torch.device,
    model_name: str,
    horizon: int,
    logger: logging.Logger,
    denormalize: bool = True,
    target_only: bool = False
) -> Dict[str, float]:
    """Evaluate a single model on test data.
    
    Args:
        model: Model to evaluate (MCVPatchTST, baseline, or PersistenceBaseline)
        test_loader: DataLoader for test data
        norm_stats: Normalization statistics for denormalization
        device: Device to run evaluation on
        model_name: Name of the model for logging
        horizon: Forecast horizon (needed for PersistenceBaseline)
        logger: Logger instance
        denormalize: If True, compute metrics on denormalized data. If False,
                    compute on normalized data (matching official PatchTST paper).
        target_only: If True, compute metrics only on first channel (Global_active_power).
        
    Returns:
        Dictionary with evaluation metrics
    """
    logger.info(f"Evaluating {model_name}...")
    
    # Handle PersistenceBaseline separately (not an nn.Module)
    if isinstance(model, PersistenceBaseline):
        return evaluate_persistence_baseline(
            model, test_loader, norm_stats, horizon, logger, denormalize, target_only
        )
    
    # Use Evaluator for nn.Module models
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        norm_stats=norm_stats,
        device=device
    )
    
    metrics = evaluator.evaluate(denormalize=denormalize, target_only=target_only)
    
    return metrics


def evaluate_persistence_baseline(
    model: PersistenceBaseline,
    test_loader: DataLoader,
    norm_stats: Dict,
    horizon: int,
    logger: logging.Logger,
    denormalize: bool = True,
    target_only: bool = False
) -> Dict[str, float]:
    """Evaluate persistence baseline on test data.
    
    Args:
        model: PersistenceBaseline instance
        test_loader: DataLoader for test data
        norm_stats: Normalization statistics for denormalization
        horizon: Forecast horizon
        logger: Logger instance
        denormalize: If True, compute metrics on denormalized data.
        
    Returns:
        Dictionary with evaluation metrics
    """
    all_preds = []
    all_targets = []
    
    for batch_x, batch_y in test_loader:
        predictions = model.predict(batch_x, horizon)
        
        preds_np = predictions.numpy()
        targets_np = batch_y.numpy()
        
        all_preds.append(preds_np)
        all_targets.append(targets_np)
    
    # Concatenate all batches
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Denormalize only if requested
    if denormalize:
        mean = np.array(norm_stats['mean'])
        std = np.array(norm_stats['std'])
        
        # Reshape for broadcasting: (1, C, 1)
        mean = mean.reshape(1, -1, 1)
        std = std.reshape(1, -1, 1)
        
        all_preds = all_preds * std + mean
        all_targets = all_targets * std + mean
    
    # Flatten for metric computation
    preds_flat = all_preds.flatten()
    targets_flat = all_targets.flatten()
    
    return {
        'mae': Evaluator.compute_mae(preds_flat, targets_flat),
        'mse': Evaluator.compute_mse(preds_flat, targets_flat),
        'rmse': Evaluator.compute_rmse(preds_flat, targets_flat),
        'mape': Evaluator.compute_mape(preds_flat, targets_flat),
        'r2': Evaluator.compute_r2(preds_flat, targets_flat)
    }


def print_metrics(metrics: Dict[str, float], model_name: str, normalized: bool = False) -> None:
    """Print evaluation metrics in a formatted way.
    
    Args:
        metrics: Dictionary with metric values
        model_name: Name of the model
        normalized: Whether metrics are on normalized data
    """
    suffix = " (normalized)" if normalized else ""
    print(f"\n{'='*50}")
    print(f"Model: {model_name}{suffix}")
    print(f"{'='*50}")
    print(f"  MAE:  {metrics['mae']:.4f}")
    print(f"  MSE:  {metrics['mse']:.4f}")
    print(f"  RMSE: {metrics['rmse']:.4f}")
    if not normalized:
        print(f"  MAPE: {metrics['mape']:.2f}%")
    print(f"  R²:   {metrics['r2']:.4f}")


def print_comparison_table(results: Dict[str, Dict[str, float]], normalized: bool = False) -> None:
    """Print comparison table of all models.
    
    Args:
        results: Dictionary mapping model names to their metrics
        normalized: Whether metrics are on normalized data
    """
    suffix = " (Normalized - Official PatchTST Style)" if normalized else ""
    print("\n" + "="*90)
    print(f"MODEL COMPARISON{suffix}")
    print("="*90)
    
    # Header - include MSE for normalized metrics (official PatchTST uses MSE+MAE)
    if normalized:
        header = f"{'Model':<25} {'MSE':>12} {'MAE':>12} {'RMSE':>12} {'R²':>12}"
    else:
        header = f"{'Model':<25} {'MAE':>10} {'RMSE':>10} {'MAPE (%)':>10} {'R²':>10}"
    print(header)
    print("-"*90)
    
    # Sort by MAE (lower is better)
    sorted_models = sorted(results.items(), key=lambda x: x[1]['mae'])
    
    for model_name, metrics in sorted_models:
        if normalized:
            row = f"{model_name:<25} {metrics['mse']:>12.6f} {metrics['mae']:>12.6f} {metrics['rmse']:>12.6f} {metrics['r2']:>12.4f}"
        else:
            row = f"{model_name:<25} {metrics['mae']:>10.4f} {metrics['rmse']:>10.4f} {metrics['mape']:>10.2f} {metrics['r2']:>10.4f}"
        print(row)
    
    print("="*90)
    
    # Print best model
    best_model = sorted_models[0][0]
    print(f"\nBest model by MAE: {best_model}")


def save_evaluation_results(
    results: Dict[str, Dict[str, float]],
    output_path: str,
    config: FullConfig
) -> None:
    """Save evaluation results to JSON file.
    
    Args:
        results: Dictionary mapping model names to their metrics
        config: Configuration used for evaluation
        output_path: Path to save results
    """
    output = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'resolution': config.data.resolution,
            'lookback': config.data.lookback,
            'horizon': config.data.horizon
        },
        'results': results
    }
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


def evaluate_single_model(
    checkpoint_path: str,
    config: FullConfig,
    include_baselines: bool = False,
    output_path: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
    baseline_dir: Optional[str] = None,
    normalized: bool = False
) -> Dict[str, Dict[str, float]]:
    """Evaluate a single trained model and optionally compare with baselines.
    
    Args:
        checkpoint_path: Path to model checkpoint
        config: Full configuration object
        include_baselines: Whether to include baseline comparisons
        output_path: Optional path to save results
        logger: Optional logger instance
        baseline_dir: Directory with trained baseline checkpoints
        normalized: If True, compute metrics on normalized data (official PatchTST style)
        
    Returns:
        Dictionary mapping model names to their metrics
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    # Determine device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    if normalized:
        logger.info("Computing metrics on NORMALIZED data (official PatchTST paper style)")
    
    # Load test data
    test_loader, norm_stats, n_channels = load_test_data(config, logger)
    
    results = {}
    
    # Evaluate main model
    model = load_model_checkpoint(checkpoint_path, config, n_channels, device, logger)
    metrics = evaluate_model(
        model, test_loader, norm_stats, device, 
        "MCV-PatchTST", config.data.horizon, logger,
        denormalize=not normalized
    )
    results['MCV-PatchTST'] = metrics
    print_metrics(metrics, "MCV-PatchTST", normalized)
    
    # Evaluate baselines if requested
    if include_baselines:
        baselines = create_baseline_models(config, n_channels, device, logger, baseline_dir)
        
        for name, baseline_model in baselines.items():
            baseline_metrics = evaluate_model(
                baseline_model, test_loader, norm_stats, device,
                name, config.data.horizon, logger,
                denormalize=not normalized
            )
            results[name] = baseline_metrics
            print_metrics(baseline_metrics, name, normalized)
    
    # Print comparison table if multiple models
    if len(results) > 1:
        print_comparison_table(results, normalized)
    
    # Save results if output path specified
    if output_path:
        save_evaluation_results(results, output_path, config)
    
    return results


def compare_models(
    checkpoint_paths: List[str],
    model_names: List[str],
    config: FullConfig,
    include_baselines: bool = False,
    output_path: Optional[str] = None,
    logger: Optional[logging.Logger] = None
) -> Dict[str, Dict[str, float]]:
    """Compare multiple trained models.
    
    Args:
        checkpoint_paths: List of paths to model checkpoints
        model_names: List of names for each model
        config: Full configuration object
        include_baselines: Whether to include baseline comparisons
        output_path: Optional path to save results
        logger: Optional logger instance
        
    Returns:
        Dictionary mapping model names to their metrics
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    if len(checkpoint_paths) != len(model_names):
        raise ValueError("Number of checkpoints must match number of model names")
    
    # Determine device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load test data
    test_loader, norm_stats, n_channels = load_test_data(config, logger)
    
    results = {}
    
    # Evaluate each model
    for checkpoint_path, model_name in zip(checkpoint_paths, model_names):
        model = load_model_checkpoint(checkpoint_path, config, n_channels, device, logger)
        metrics = evaluate_model(
            model, test_loader, norm_stats, device,
            model_name, config.data.horizon, logger
        )
        results[model_name] = metrics
        print_metrics(metrics, model_name)
    
    # Evaluate baselines if requested
    if include_baselines:
        baselines = create_baseline_models(config, n_channels, device, logger)
        
        for name, baseline_model in baselines.items():
            baseline_metrics = evaluate_model(
                baseline_model, test_loader, norm_stats, device,
                name, config.data.horizon, logger
            )
            results[name] = baseline_metrics
            print_metrics(baseline_metrics, name)
    
    # Print comparison table
    print_comparison_table(results)
    
    # Save results if output path specified
    if output_path:
        save_evaluation_results(results, output_path, config)
    
    return results



def main():
    """Main entry point for evaluation script."""
    parser = argparse.ArgumentParser(
        description='Evaluate MCV-PatchTST and baseline models for household load forecasting'
    )
    
    # Required arguments
    parser.add_argument(
        '--config', '-c',
        type=str,
        required=True,
        help='Path to YAML configuration file'
    )
    
    # Model checkpoint arguments
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to single model checkpoint for evaluation'
    )
    
    parser.add_argument(
        '--checkpoints',
        type=str,
        nargs='+',
        default=None,
        help='Paths to multiple model checkpoints for comparison'
    )
    
    parser.add_argument(
        '--model-names',
        type=str,
        nargs='+',
        default=None,
        help='Names for models when comparing multiple checkpoints'
    )
    
    # Comparison options
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Enable comparison mode for multiple models'
    )
    
    parser.add_argument(
        '--include-baselines',
        action='store_true',
        help='Include baseline models (Persistence, VanillaPatchTST, LSTM) in comparison'
    )
    
    parser.add_argument(
        '--baseline-dir',
        type=str,
        default='checkpoints/baselines_hourly',
        help='Directory containing trained baseline checkpoints (default: checkpoints/baselines_hourly)'
    )
    
    parser.add_argument(
        '--normalized',
        action='store_true',
        help='Compute metrics on normalized data (official PatchTST paper style with MSE+MAE)'
    )
    
    # Output options
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Path to save evaluation results (JSON)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Set up logging
    logger = setup_logging(args.verbose)
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Configuration loaded from {args.config}")
    
    try:
        if args.compare and args.checkpoints:
            # Comparison mode with multiple checkpoints
            model_names = args.model_names
            if model_names is None:
                # Generate default names
                model_names = [f"Model_{i+1}" for i in range(len(args.checkpoints))]
            
            results = compare_models(
                checkpoint_paths=args.checkpoints,
                model_names=model_names,
                config=config,
                include_baselines=args.include_baselines,
                output_path=args.output,
                logger=logger
            )
        elif args.checkpoint:
            # Single model evaluation
            results = evaluate_single_model(
                checkpoint_path=args.checkpoint,
                config=config,
                include_baselines=args.include_baselines,
                output_path=args.output,
                logger=logger,
                baseline_dir=args.baseline_dir,
                normalized=args.normalized
            )
        else:
            # No checkpoint specified - just evaluate baselines
            if args.include_baselines:
                logger.info("No checkpoint specified, evaluating baselines only")
                
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                test_loader, norm_stats, n_channels = load_test_data(config, logger)
                
                baselines = create_baseline_models(config, n_channels, device, logger, args.baseline_dir)
                results = {}
                
                for name, baseline_model in baselines.items():
                    metrics = evaluate_model(
                        baseline_model, test_loader, norm_stats, device,
                        name, config.data.horizon, logger
                    )
                    results[name] = metrics
                    print_metrics(metrics, name)
                
                print_comparison_table(results)
                
                if args.output:
                    save_evaluation_results(results, args.output, config)
            else:
                parser.error("Either --checkpoint or --checkpoints (with --compare) is required, "
                           "or use --include-baselines to evaluate baselines only")
        
        logger.info("Evaluation completed successfully!")
        return 0
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Evaluation failed with error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())
