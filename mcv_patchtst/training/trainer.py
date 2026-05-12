"""Trainer class for MCV-PatchTST model training.

This module implements the training loop with early stopping, checkpointing,
and logging for the MCV-PatchTST forecasting model.

**Validates: Requirements 9.1, 9.2, 9.3, 9.4, 9.5**
"""

import os
import sys
import time
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

from mcv_patchtst.training.config import TrainingConfig

logger = logging.getLogger(__name__)


@dataclass
class TrainingHistory:
    """Container for training history metrics."""
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    epoch_times: List[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float('inf')
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class EarlyStopping:
    """Early stopping handler to stop training when validation loss stops improving.
    
    **Validates: Requirements 9.4**
    """
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        """Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.should_stop = False
        self.best_epoch = 0
    
    def __call__(self, val_loss: float, epoch: int) -> bool:
        """Check if training should stop.
        
        Args:
            val_loss: Current validation loss
            epoch: Current epoch number
            
        Returns:
            True if training should stop, False otherwise
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
            return False
    
    def reset(self):
        """Reset early stopping state."""
        self.counter = 0
        self.best_loss = float('inf')
        self.should_stop = False
        self.best_epoch = 0


class Trainer:
    """Training loop with early stopping, checkpointing, and logging.
    
    Implements the complete training pipeline for MCV-PatchTST model including:
    - MSE loss as training objective
    - AdamW optimizer with cosine annealing learning rate schedule
    - Gradient clipping for training stability
    - Early stopping based on validation performance
    - Checkpoint saving on best validation loss
    
    **Validates: Requirements 9.1, 9.2, 9.3, 9.4, 9.5**
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        device: Optional[torch.device] = None,
    ):
        """Initialize trainer.
        
        Args:
            model: PyTorch model to train
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            config: Training configuration
            device: Device to use for training (defaults to CUDA if available)
        """
        self.device = device if device is not None else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.model = model.to(self.device)
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Loss function: MSE loss (Requirement 9.1)
        self.loss_fn = nn.MSELoss()
        
        # Optimizer: AdamW with weight decay (Requirement 9.2)
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        
        # Learning rate scheduler: Cosine annealing (Requirement 9.3)
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.max_epochs,
            eta_min=config.min_lr,
        )
        
        # Early stopping (Requirement 9.4)
        self.early_stopping = EarlyStopping(patience=config.patience)
        
        # Training history
        self.history = TrainingHistory()
        
        # Current epoch
        self.current_epoch = 0
        
        # Create checkpoint directory
        os.makedirs(config.checkpoint_dir, exist_ok=True)

    
    def train_epoch(self) -> float:
        """Train for one epoch.
        
        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        # Create progress bar
        if HAS_TQDM:
            pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}", 
                       leave=False, file=sys.stdout)
        else:
            pbar = self.train_loader
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.loss_fn(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip
                )
            
            # Update weights
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Update progress bar
            if HAS_TQDM:
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
    
    def validate(self) -> float:
        """Validate the model on validation set.
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / max(num_batches, 1)

    
    def train(self, num_epochs: Optional[int] = None) -> Dict[str, Any]:
        """Run complete training loop.
        
        Args:
            num_epochs: Number of epochs to train (defaults to config.max_epochs)
            
        Returns:
            Training history dictionary
        """
        if num_epochs is None:
            num_epochs = self.config.max_epochs
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            # Train for one epoch
            train_loss = self.train_epoch()
            
            # Validate
            val_loss = self.validate()
            
            # Update learning rate
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Record history
            epoch_time = time.time() - epoch_start
            self.history.train_loss.append(train_loss)
            self.history.val_loss.append(val_loss)
            self.history.learning_rates.append(current_lr)
            self.history.epoch_times.append(epoch_time)
            
            # Check for best model and save checkpoint (Requirement 9.5)
            if val_loss < self.history.best_val_loss:
                self.history.best_val_loss = val_loss
                self.history.best_epoch = epoch
                # Save best model
                self.save_checkpoint(
                    os.path.join(self.config.checkpoint_dir, 'best_model.pt')
                )
            
            # Periodic checkpoint
            if (epoch + 1) % self.config.checkpoint_interval == 0:
                self.save_checkpoint(
                    os.path.join(self.config.checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pt')
                )
            
            # Log epoch results
            logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {train_loss:.4f} - "
                f"Val Loss: {val_loss:.4f} - "
                f"LR: {current_lr:.2e} - "
                f"Time: {epoch_time:.1f}s"
            )
            
            # Early stopping check (Requirement 9.4)
            if self.early_stopping(val_loss, epoch):
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        return self.history.to_dict()

    
    def save_checkpoint(self, path: str) -> None:
        """Save training checkpoint.
        
        Saves model weights, optimizer state, scheduler state, and training metrics.
        
        **Validates: Requirements 9.5**
        
        Args:
            path: Path to save checkpoint file
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history.to_dict(),
            'early_stopping': {
                'counter': self.early_stopping.counter,
                'best_loss': self.early_stopping.best_loss,
                'best_epoch': self.early_stopping.best_epoch,
            },
            'config': self.config.to_dict(),
        }
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint.
        
        Restores model weights, optimizer state, scheduler state, and training metrics.
        
        Args:
            path: Path to checkpoint file
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        # Restore model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Restore optimizer state
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Restore scheduler state
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Restore epoch
        self.current_epoch = checkpoint['epoch'] + 1  # Start from next epoch
        
        # Restore history
        history_dict = checkpoint['history']
        self.history = TrainingHistory(
            train_loss=history_dict.get('train_loss', []),
            val_loss=history_dict.get('val_loss', []),
            learning_rates=history_dict.get('learning_rates', []),
            epoch_times=history_dict.get('epoch_times', []),
            best_epoch=history_dict.get('best_epoch', 0),
            best_val_loss=history_dict.get('best_val_loss', float('inf')),
        )
        
        # Restore early stopping state
        es_state = checkpoint.get('early_stopping', {})
        self.early_stopping.counter = es_state.get('counter', 0)
        self.early_stopping.best_loss = es_state.get('best_loss', float('inf'))
        self.early_stopping.best_epoch = es_state.get('best_epoch', 0)
    
    def get_current_lr(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]['lr']
