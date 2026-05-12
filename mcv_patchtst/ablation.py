#!/usr/bin/env python
"""Ablation study script for MCV-PatchTST model.

This script runs experiments with different component combinations to validate
the contribution of each MCV-PatchTST component:
- Multi-scale patching
- Cross-variate attention
- Global temporal positional encoding

Usage:
    python -m mcv_patchtst.ablation --config configs/hourly.yaml
    python -m mcv_patchtst.ablation --config configs/hourly.yaml --output ablation_results.json
    python -m mcv_patchtst.ablation --config configs/hourly.yaml --variants full no_multi_scale no_cross_variate

**Validates: Requirements 12.1, 12.2, 12.3**
"""

import os
import sys
import json
import argparse
import logging
import random
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from mcv_patchtst.data.preprocessor import DataPreprocessor
from mcv_patchtst.data.dataset import TimeSeriesDataset
from mcv_patchtst.models.mcv_patchtst import MCVPatchTST
from mcv_patchtst.training.trainer import Trainer
from mcv_patchtst.training.config import TrainingConfig
from mcv_patchtst.training.config_loader import load_config, FullConfig
from mcv_patchtst.evaluation.metrics import Evaluator


@dataclass
class AblationVariant:
    """Configuration for an ablation variant.
    
    Attributes:
        name: Human-readable name for the variant
        use_multi_scale: Whether to use multi-scale patching
        use_cross_variate: Whether to use cross-variate attention
        use_global_pos: Whether to use global positional encoding
    """
    name: str
    use_multi_scale: bool
    use_cross_variate: bool
    use_global_pos: bool
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


# Define all ablation variants
ABLATION_VARIANTS = {
    'full': AblationVariant(
        name='Full MCV-PatchTST',
        use_multi_scale=True,
        use_cross_variate=True,
        use_global_pos=True
    ),
    'no_multi_scale': AblationVariant(
        name='No Multi-Scale',
        use_multi_scale=False,
        use_cross_variate=True,
        use_global_pos=True
    ),
    'no_cross_variate': AblationVariant(
        name='No Cross-Variate',
        use_multi_scale=True,
        use_cross_variate=False,
        use_global_pos=True
    ),
    'no_global_pos': AblationVariant(
        name='No Global Positional',
        use_multi_scale=True,
        use_cross_variate=True,
        use_global_pos=False
    ),
    'only_multi_scale': AblationVariant(
        name='Only Multi-Scale',
        use_multi_scale=True,
        use_cross_variate=False,
        use_global_pos=False
    ),
    'only_cross_variate': AblationVariant(
        name='Only Cross-Variate',
        use_multi_scale=False,
        use_cross_variate=True,
        use_global_pos=False
    ),
    'only_global_pos': AblationVariant(
        name='Only Global Positional',
        use_multi_scale=False,
        use_cross_variate=False,
        use_global_pos=True
    ),
    'baseline': AblationVariant(
        name='Baseline (No Enhancements)',
        use_multi_scale=False,
        use_cross_variate=False,
        use_global_pos=False
    ),
}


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


def load_data(config: FullConfig, logger: logging.Logger) -> Tuple[DataLoader, DataLoader, DataLoader, Dict, int]:
    """Load and preprocess data according to configuration.
    
    Args:
        config: Full configuration object
        logger: Logger instance
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader, norm_stats_for_eval, n_channels)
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
    
    # Convert norm_stats to format expected by Evaluator
    norm_stats_for_eval = {
        'mean': [norm_stats[col]['mean'] for col in norm_stats],
        'std': [norm_stats[col]['std'] for col in norm_stats]
    }
    
    return train_loader, val_loader, test_loader, norm_stats_for_eval, n_channels


def create_model(
    config: FullConfig,
    n_channels: int,
    variant: AblationVariant,
    logger: logging.Logger
) -> MCVPatchTST:
    """Create MCV-PatchTST model with ablation configuration.
    
    Args:
        config: Full configuration object
        n_channels: Number of input channels
        variant: Ablation variant configuration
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
        use_multi_scale=variant.use_multi_scale,
        use_cross_variate=variant.use_cross_variate,
        use_global_pos=variant.use_global_pos
    )
    
    # Log model info
    total_params = model.count_parameters()
    logger.info(f"Model '{variant.name}' created with {total_params:,} trainable parameters")
    logger.info(f"  use_multi_scale: {variant.use_multi_scale}")
    logger.info(f"  use_cross_variate: {variant.use_cross_variate}")
    logger.info(f"  use_global_pos: {variant.use_global_pos}")
    
    component_params = model.get_component_parameters()
    for component, count in component_params.items():
        if component != 'total':
            logger.info(f"  {component}: {count:,} parameters")
    
    return model


def train_variant(
    config: FullConfig,
    variant: AblationVariant,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    norm_stats: Dict,
    n_channels: int,
    device: torch.device,
    logger: logging.Logger
) -> Dict[str, Any]:
    """Train and evaluate a single ablation variant.
    
    Args:
        config: Full configuration object
        variant: Ablation variant configuration
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        norm_stats: Normalization statistics for evaluation
        n_channels: Number of input channels
        device: Device to train on
        logger: Logger instance
        
    Returns:
        Dictionary containing training history, test metrics, and parameter counts
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Training variant: {variant.name}")
    logger.info(f"{'='*60}")
    
    # Create model
    model = create_model(config, n_channels, variant, logger)
    
    # Create variant-specific checkpoint directory
    variant_checkpoint_dir = os.path.join(
        config.experiment.checkpoint_dir,
        'ablation',
        variant.name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    )
    os.makedirs(variant_checkpoint_dir, exist_ok=True)
    
    # Create training config
    training_config = TrainingConfig(
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        batch_size=config.training.batch_size,
        max_epochs=config.training.max_epochs,
        patience=config.training.patience,
        scheduler=config.training.scheduler,
        checkpoint_dir=variant_checkpoint_dir
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        device=device
    )
    
    # Run training
    logger.info("Starting training...")
    history = trainer.train()
    
    logger.info(f"Training completed!")
    logger.info(f"Best validation loss: {history['best_val_loss']:.6f} at epoch {history['best_epoch'] + 1}")
    
    # Load best model for evaluation
    best_model_path = os.path.join(variant_checkpoint_dir, 'best_model.pt')
    if os.path.exists(best_model_path):
        logger.info(f"Loading best model from {best_model_path}")
        trainer.load_checkpoint(best_model_path)
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        norm_stats=norm_stats,
        device=device
    )
    
    test_metrics = evaluator.evaluate()
    
    logger.info("Test set metrics:")
    logger.info(f"  MAE:  {test_metrics['mae']:.4f}")
    logger.info(f"  RMSE: {test_metrics['rmse']:.4f}")
    logger.info(f"  MAPE: {test_metrics['mape']:.2f}%")
    logger.info(f"  R²:   {test_metrics['r2']:.4f}")
    
    # Compile results
    result = {
        'variant': variant.to_dict(),
        'training_history': history,
        'test_metrics': test_metrics,
        'total_parameters': model.count_parameters(),
        'component_parameters': model.get_component_parameters(),
        'checkpoint_dir': variant_checkpoint_dir
    }
    
    return result


def run_ablation_study(
    config: FullConfig,
    variants: List[str],
    logger: logging.Logger
) -> Dict[str, Any]:
    """Run complete ablation study with specified variants.
    
    Args:
        config: Full configuration object
        variants: List of variant keys to run
        logger: Logger instance
        
    Returns:
        Dictionary containing all ablation results
    """
    # Set random seed for reproducibility
    set_seed(config.experiment.seed)
    logger.info(f"Random seed set to {config.experiment.seed}")
    
    # Determine device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load data once for all variants
    train_loader, val_loader, test_loader, norm_stats, n_channels = load_data(config, logger)
    
    # Run each variant
    results = {}
    for variant_key in variants:
        if variant_key not in ABLATION_VARIANTS:
            logger.warning(f"Unknown variant '{variant_key}', skipping...")
            continue
        
        variant = ABLATION_VARIANTS[variant_key]
        
        # Reset seed before each variant for fair comparison
        set_seed(config.experiment.seed)
        
        result = train_variant(
            config=config,
            variant=variant,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            norm_stats=norm_stats,
            n_channels=n_channels,
            device=device,
            logger=logger
        )
        
        results[variant_key] = result
    
    return results


def print_ablation_summary(results: Dict[str, Any]) -> None:
    """Print summary table of ablation results.
    
    Args:
        results: Dictionary mapping variant keys to their results
    """
    print("\n" + "="*100)
    print("ABLATION STUDY RESULTS")
    print("="*100)
    
    # Header
    header = (
        f"{'Variant':<30} "
        f"{'Multi-Scale':>12} "
        f"{'Cross-Var':>10} "
        f"{'Global-Pos':>11} "
        f"{'Params':>10} "
        f"{'MAE':>8} "
        f"{'RMSE':>8} "
        f"{'R²':>8}"
    )
    print(header)
    print("-"*100)
    
    # Sort by MAE (lower is better)
    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1]['test_metrics']['mae']
    )
    
    for variant_key, result in sorted_results:
        variant = result['variant']
        metrics = result['test_metrics']
        params = result['total_parameters']
        
        row = (
            f"{variant['name']:<30} "
            f"{'Yes' if variant['use_multi_scale'] else 'No':>12} "
            f"{'Yes' if variant['use_cross_variate'] else 'No':>10} "
            f"{'Yes' if variant['use_global_pos'] else 'No':>11} "
            f"{params:>10,} "
            f"{metrics['mae']:>8.4f} "
            f"{metrics['rmse']:>8.4f} "
            f"{metrics['r2']:>8.4f}"
        )
        print(row)
    
    print("="*100)
    
    # Print best variant
    best_variant_key, best_result = sorted_results[0]
    print(f"\nBest variant by MAE: {best_result['variant']['name']}")
    
    # Print component contribution analysis
    print("\n" + "-"*60)
    print("COMPONENT CONTRIBUTION ANALYSIS")
    print("-"*60)
    
    # Find full model and baseline results
    full_result = results.get('full')
    baseline_result = results.get('baseline')
    
    if full_result and baseline_result:
        full_mae = full_result['test_metrics']['mae']
        baseline_mae = baseline_result['test_metrics']['mae']
        total_improvement = baseline_mae - full_mae
        
        print(f"Full model MAE: {full_mae:.4f}")
        print(f"Baseline MAE: {baseline_mae:.4f}")
        print(f"Total improvement: {total_improvement:.4f} ({100*total_improvement/baseline_mae:.1f}%)")
        
        # Individual component contributions
        print("\nIndividual component contributions (MAE reduction from baseline):")
        
        for variant_key in ['no_multi_scale', 'no_cross_variate', 'no_global_pos']:
            if variant_key in results:
                variant_mae = results[variant_key]['test_metrics']['mae']
                # Contribution = how much worse it gets when we remove this component
                contribution = variant_mae - full_mae
                print(f"  {ABLATION_VARIANTS[variant_key].name}: +{contribution:.4f} MAE when removed")


def save_ablation_results(
    results: Dict[str, Any],
    output_path: str,
    config: FullConfig
) -> None:
    """Save ablation results to JSON file.
    
    Args:
        results: Dictionary containing all ablation results
        output_path: Path to save results
        config: Configuration used for the study
    """
    output = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'resolution': config.data.resolution,
            'lookback': config.data.lookback,
            'horizon': config.data.horizon,
            'd_model': config.model.d_model,
            'n_layers': config.model.n_layers,
            'n_heads': config.model.n_heads,
            'patch_sizes': config.model.patch_sizes,
            'max_epochs': config.training.max_epochs,
            'patience': config.training.patience,
            'seed': config.experiment.seed
        },
        'results': {}
    }
    
    # Convert results to serializable format
    for variant_key, result in results.items():
        output['results'][variant_key] = {
            'variant': result['variant'],
            'test_metrics': result['test_metrics'],
            'total_parameters': result['total_parameters'],
            'component_parameters': result['component_parameters'],
            'best_val_loss': result['training_history']['best_val_loss'],
            'best_epoch': result['training_history']['best_epoch'],
            'total_epochs': len(result['training_history']['train_loss'])
        }
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


def main():
    """Main entry point for ablation study script."""
    parser = argparse.ArgumentParser(
        description='Run ablation study for MCV-PatchTST model'
    )
    parser.add_argument(
        '--config', '-c',
        type=str,
        default=None,
        help='Path to YAML configuration file (required unless --list-variants is used)'
    )
    parser.add_argument(
        '--variants', '-v',
        type=str,
        nargs='+',
        default=['full', 'no_multi_scale', 'no_cross_variate', 'no_global_pos', 'baseline'],
        choices=list(ABLATION_VARIANTS.keys()),
        help='Ablation variants to run (default: full, no_multi_scale, no_cross_variate, no_global_pos, baseline)'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Path to save ablation results (JSON)'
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
    parser.add_argument(
        '--list-variants',
        action='store_true',
        help='List all available ablation variants and exit'
    )
    
    args = parser.parse_args()
    
    # List variants if requested
    if args.list_variants:
        print("\nAvailable ablation variants:")
        print("-"*60)
        for key, variant in ABLATION_VARIANTS.items():
            print(f"  {key:<20} - {variant.name}")
            print(f"    Multi-Scale: {variant.use_multi_scale}, "
                  f"Cross-Variate: {variant.use_cross_variate}, "
                  f"Global-Pos: {variant.use_global_pos}")
        return 0
    
    # Check that config is provided for actual ablation study
    if args.config is None:
        parser.error("--config/-c is required unless --list-variants is used")
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.seed is not None:
        config.experiment.seed = args.seed
    
    if args.checkpoint_dir is not None:
        config.experiment.checkpoint_dir = args.checkpoint_dir
    
    # Set up logging
    log_dir = os.path.join(config.experiment.checkpoint_dir, 'ablation', 'logs')
    logger = setup_logging(log_dir, 'ablation_study')
    
    logger.info(f"Configuration loaded from {args.config}")
    logger.info(f"Experiment: {config.experiment.name}")
    logger.info(f"Running variants: {args.variants}")
    
    # Run ablation study
    try:
        results = run_ablation_study(config, args.variants, logger)
        
        # Print summary
        print_ablation_summary(results)
        
        # Save results
        if args.output:
            save_ablation_results(results, args.output, config)
        else:
            # Default output path
            default_output = os.path.join(
                config.experiment.checkpoint_dir,
                'ablation',
                'ablation_results.json'
            )
            save_ablation_results(results, default_output, config)
        
        logger.info("Ablation study completed successfully!")
        return 0
        
    except KeyboardInterrupt:
        logger.info("Ablation study interrupted by user")
        return 1
    except Exception as e:
        logger.exception(f"Ablation study failed with error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())
