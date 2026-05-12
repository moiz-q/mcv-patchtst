#!/usr/bin/env python
"""Train all MCV-PatchTST and baseline models for all temporal resolutions.

This script trains:
- MCV-PatchTST for each resolution (minutely, hourly, daily, weekly)
- VanillaPatchTST baseline for each resolution
- LSTM baseline for each resolution

Usage:
    python mcv_patchtst/train_all_models.py
"""

import os
import sys
import logging
import subprocess
from pathlib import Path


def setup_logging():
    """Set up logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def run_command(cmd: list, logger: logging.Logger) -> bool:
    """Run a shell command and return success status.
    
    Args:
        cmd: Command as list of strings
        logger: Logger instance
        
    Returns:
        True if successful, False otherwise
    """
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        logger.error(f"Command failed with return code {e.returncode}")
        return False
    except Exception as e:
        logger.error(f"Error running command: {e}")
        return False


def train_resolution(resolution: str, logger: logging.Logger) -> bool:
    """Train all models for a specific resolution.
    
    Args:
        resolution: One of 'minutely', 'hourly', 'daily', 'weekly'
        logger: Logger instance
        
    Returns:
        True if successful, False otherwise
    """
    config_path = f"mcv_patchtst/configs/{resolution}.yaml"
    
    if not os.path.exists(config_path):
        logger.error(f"Config file not found: {config_path}")
        return False
    
    logger.info(f"\n{'='*80}")
    logger.info(f"Training models for {resolution.upper()} resolution")
    logger.info(f"{'='*80}\n")
    
    # Train MCV-PatchTST
    logger.info(f"Training MCV-PatchTST for {resolution}...")
    cmd = [sys.executable, '-m', 'mcv_patchtst.train', '--config', config_path]
    if not run_command(cmd, logger):
        logger.error(f"✗ MCV-PatchTST training failed for {resolution}")
        return False
    logger.info(f"✓ MCV-PatchTST training completed for {resolution}\n")
    
    # Train baselines
    logger.info(f"Training baselines for {resolution}...")
    cmd = [sys.executable, '-m', 'mcv_patchtst.train_baselines', '--config', config_path]
    if not run_command(cmd, logger):
        logger.error(f"✗ Baseline training failed for {resolution}")
        return False
    logger.info(f"✓ Baseline training completed for {resolution}\n")
    
    return True


def main():
    """Main entry point."""
    logger = setup_logging()
    
    # Check GPU availability
    try:
        import torch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {device}")
        
        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"CUDA Version: {torch.version.cuda}\n")
    except ImportError:
        logger.warning("PyTorch not found, continuing anyway...\n")
    
    # Resolutions to train
    resolutions = ['minutely', 'hourly', 'daily', 'weekly']
    
    logger.info(f"Training schedule:")
    logger.info(f"  Resolutions: {', '.join(resolutions)}")
    logger.info(f"  Models: MCV-PatchTST, VanillaPatchTST, LSTM")
    logger.info(f"  Total: {len(resolutions) * 3} model trainings\n")
    
    results = {}
    for resolution in resolutions:
        success = train_resolution(resolution, logger)
        results[resolution] = success
    
    # Print summary
    logger.info(f"\n{'='*80}")
    logger.info("TRAINING SUMMARY")
    logger.info(f"{'='*80}")
    
    for resolution, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        logger.info(f"{resolution.upper():12} {status}")
    
    all_success = all(results.values())
    logger.info(f"{'='*80}")
    
    if all_success:
        logger.info("\n✓ All models trained successfully!")
        logger.info("\nCheckpoints saved to:")
        logger.info("  - checkpoints/mcv_patchtst_<resolution>/best_model.pt")
        logger.info("  - checkpoints/baselines_<resolution>/vanilla_patchtst.pt")
        logger.info("  - checkpoints/baselines_<resolution>/lstm.pt")
        logger.info("\nYou can now start the frontend and backend:")
        logger.info("  Backend: uvicorn backend.main:app --reload")
        logger.info("  Frontend: cd frontend && npm run dev")
        return 0
    else:
        logger.error("\n✗ Some models failed to train. Check logs above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
