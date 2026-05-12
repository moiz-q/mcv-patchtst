#!/usr/bin/env python
"""Train baseline models (VanillaPatchTST, LSTM) for fair comparison.

Usage:
    python -m mcv_patchtst.train_baselines --config mcv_patchtst/configs/hourly.yaml
"""

import os
import sys
import argparse
import logging
import json
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from mcv_patchtst.data.preprocessor import DataPreprocessor
from mcv_patchtst.data.dataset import TimeSeriesDataset
from mcv_patchtst.models.baselines import VanillaPatchTST, LSTMBaseline
from mcv_patchtst.training.config_loader import load_config
from mcv_patchtst.evaluation.metrics import Evaluator


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    return logging.getLogger(__name__)


def train_model(model, train_loader, val_loader, config, device, model_name, logger):
    """Train a model with early stopping."""
    model.to(device)
    
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.training.max_epochs)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None
    
    for epoch in range(config.training.max_epochs):
        # Training
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                output = model(batch_x)
                loss = criterion(output, batch_y)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        scheduler.step()
        
        logger.info(f"{model_name} Epoch {epoch+1}/{config.training.max_epochs} - "
                   f"Train: {train_loss:.4f} - Val: {val_loss:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= config.training.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best weights
    if best_state:
        model.load_state_dict(best_state)
    
    return model, best_val_loss


def main():
    parser = argparse.ArgumentParser(description='Train baseline models')
    parser.add_argument('--config', '-c', type=str, required=True)
    parser.add_argument('--output-dir', type=str, default=None)
    args = parser.parse_args()
    
    logger = setup_logging()
    config = load_config(args.config)
    
    # Auto-detect output directory from resolution if not specified
    if args.output_dir is None:
        args.output_dir = f'checkpoints/baselines_{config.data.resolution}'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load data
    preprocessor = DataPreprocessor(
        data_path=config.data.path,
        resolution=config.data.resolution
    )
    train_df, val_df, test_df, norm_stats = preprocessor.preprocess()
    
    n_channels = train_df.shape[1]
    logger.info(f"Channels: {n_channels}, Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Create datasets
    train_dataset = TimeSeriesDataset(train_df.values, config.data.lookback, config.data.horizon, 1, config.model.patch_sizes)
    val_dataset = TimeSeriesDataset(val_df.values, config.data.lookback, config.data.horizon, 1, config.model.patch_sizes)
    test_dataset = TimeSeriesDataset(test_df.values, config.data.lookback, config.data.horizon, 1, config.model.patch_sizes)
    
    train_loader = DataLoader(train_dataset, batch_size=config.training.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.training.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config.training.batch_size, shuffle=False, num_workers=0)
    
    norm_stats_eval = {
        'mean': [norm_stats[col]['mean'] for col in norm_stats],
        'std': [norm_stats[col]['std'] for col in norm_stats]
    }
    
    os.makedirs(args.output_dir, exist_ok=True)
    results = {}
    
    # Train VanillaPatchTST
    logger.info("=" * 50)
    logger.info("Training VanillaPatchTST...")
    logger.info("=" * 50)
    
    vanilla = VanillaPatchTST(
        n_channels=n_channels,
        lookback=config.data.lookback,
        horizon=config.data.horizon,
        patch_size=16,
        d_model=config.model.d_model,
        n_heads=config.model.n_heads,
        n_layers=config.model.n_layers,
        d_ff=config.model.d_ff,
        dropout=config.model.dropout
    )
    logger.info(f"VanillaPatchTST parameters: {vanilla.count_parameters():,}")
    
    vanilla, _ = train_model(vanilla, train_loader, val_loader, config, device, "VanillaPatchTST", logger)
    
    # Evaluate
    evaluator = Evaluator(vanilla, test_loader, norm_stats_eval, device)
    metrics = evaluator.evaluate()
    results['VanillaPatchTST'] = metrics
    logger.info(f"VanillaPatchTST - MAE: {metrics['mae']:.4f}, RMSE: {metrics['rmse']:.4f}, MAPE: {metrics['mape']:.2f}%, R²: {metrics['r2']:.4f}")
    
    # Save checkpoint
    torch.save({'model_state_dict': vanilla.state_dict()}, os.path.join(args.output_dir, 'vanilla_patchtst.pt'))
    
    # Train LSTM
    logger.info("=" * 50)
    logger.info("Training LSTM...")
    logger.info("=" * 50)
    
    lstm = LSTMBaseline(
        n_channels=n_channels,
        hidden_size=128,
        n_layers=2,
        horizon=config.data.horizon,
        dropout=config.model.dropout
    )
    logger.info(f"LSTM parameters: {lstm.count_parameters():,}")
    
    lstm, _ = train_model(lstm, train_loader, val_loader, config, device, "LSTM", logger)
    
    # Evaluate
    evaluator = Evaluator(lstm, test_loader, norm_stats_eval, device)
    metrics = evaluator.evaluate()
    results['LSTM'] = metrics
    logger.info(f"LSTM - MAE: {metrics['mae']:.4f}, RMSE: {metrics['rmse']:.4f}, MAPE: {metrics['mape']:.2f}%, R²: {metrics['r2']:.4f}")
    
    # Save checkpoint
    torch.save({'model_state_dict': lstm.state_dict()}, os.path.join(args.output_dir, 'lstm.pt'))
    
    # Save results
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump({'timestamp': datetime.now().isoformat(), 'results': results}, f, indent=2)
    
    # Print comparison
    print("\n" + "=" * 70)
    print("TRAINED BASELINE RESULTS")
    print("=" * 70)
    print(f"{'Model':<20} {'MAE':>10} {'RMSE':>10} {'MAPE (%)':>12} {'R²':>10}")
    print("-" * 70)
    for name, m in results.items():
        print(f"{name:<20} {m['mae']:>10.4f} {m['rmse']:>10.4f} {m['mape']:>12.2f} {m['r2']:>10.4f}")
    print("=" * 70)
    
    logger.info(f"Checkpoints saved to {args.output_dir}")


if __name__ == '__main__':
    main()
