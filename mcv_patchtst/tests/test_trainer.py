"""Property-based tests for MCV-PatchTST training module.

**Feature: mcv-patchtst-forecasting, Property 13: Early Stopping Behavior**
**Validates: Requirements 9.4**
"""

import pytest
from hypothesis import given, settings, strategies as st

from mcv_patchtst.training.trainer import EarlyStopping


class TestEarlyStoppingBehavior:
    """Tests for early stopping behavior.
    
    **Feature: mcv-patchtst-forecasting, Property 13: Early Stopping Behavior**
    **Validates: Requirements 9.4**
    """
    
    @given(
        patience=st.integers(min_value=2, max_value=20),
        num_non_improving=st.integers(min_value=1, max_value=50),
    )
    @settings(max_examples=100)
    def test_early_stopping_triggers_after_patience(self, patience: int, num_non_improving: int):
        """Property 13: For any training run where validation loss does not improve
        for `patience` consecutive epochs, training SHALL stop before reaching max_epochs.
        
        **Feature: mcv-patchtst-forecasting, Property 13: Early Stopping Behavior**
        **Validates: Requirements 9.4**
        """
        early_stopping = EarlyStopping(patience=patience)
        
        # First, set a baseline with an improving loss
        early_stopping(val_loss=1.0, epoch=0)
        
        # Now simulate non-improving epochs
        stopped = False
        stop_epoch = None
        
        for epoch in range(1, num_non_improving + 1):
            # Loss stays the same (no improvement)
            if early_stopping(val_loss=1.0, epoch=epoch):
                stopped = True
                stop_epoch = epoch
                break
        
        # If we had enough non-improving epochs, should have stopped
        if num_non_improving >= patience:
            assert stopped, f"Should have stopped after {patience} non-improving epochs"
            assert stop_epoch == patience, f"Should stop at epoch {patience}, stopped at {stop_epoch}"
        else:
            # If not enough non-improving epochs, should not have stopped
            assert not stopped, f"Should not stop with only {num_non_improving} non-improving epochs (patience={patience})"

    
    @given(
        patience=st.integers(min_value=3, max_value=15),
        improvement_interval=st.integers(min_value=1, max_value=5),
        total_epochs=st.integers(min_value=10, max_value=100),
    )
    @settings(max_examples=100)
    def test_early_stopping_resets_on_improvement(
        self, patience: int, improvement_interval: int, total_epochs: int
    ):
        """Property 13: Early stopping counter resets when validation loss improves.
        
        **Feature: mcv-patchtst-forecasting, Property 13: Early Stopping Behavior**
        **Validates: Requirements 9.4**
        """
        early_stopping = EarlyStopping(patience=patience)
        
        # Simulate training with periodic improvements
        current_loss = 1.0
        stopped = False
        
        for epoch in range(total_epochs):
            # Improve loss periodically
            if epoch > 0 and epoch % improvement_interval == 0:
                current_loss -= 0.01
            
            if early_stopping(val_loss=current_loss, epoch=epoch):
                stopped = True
                break
        
        # If improvement_interval < patience, should never stop
        if improvement_interval < patience:
            assert not stopped, \
                f"Should not stop when improving every {improvement_interval} epochs (patience={patience})"
    
    @given(
        patience=st.integers(min_value=2, max_value=10),
    )
    @settings(max_examples=100)
    def test_early_stopping_tracks_best_epoch(self, patience: int):
        """Property 13: Early stopping correctly tracks the best epoch.
        
        **Feature: mcv-patchtst-forecasting, Property 13: Early Stopping Behavior**
        **Validates: Requirements 9.4**
        """
        early_stopping = EarlyStopping(patience=patience)
        
        # Simulate: loss decreases for 5 epochs, then increases
        losses = [1.0, 0.9, 0.8, 0.7, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
        
        for epoch, loss in enumerate(losses):
            early_stopping(val_loss=loss, epoch=epoch)
        
        # Best epoch should be 4 (where loss was 0.6)
        assert early_stopping.best_epoch == 4, \
            f"Best epoch should be 4, got {early_stopping.best_epoch}"
        assert abs(early_stopping.best_loss - 0.6) < 1e-9, \
            f"Best loss should be 0.6, got {early_stopping.best_loss}"
