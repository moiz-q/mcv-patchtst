"""Property-based tests for complete MCV-PatchTST model."""

import torch
import tempfile
import os
import pytest
from hypothesis import given, strategies as st, settings

from mcv_patchtst.models.mcv_patchtst import MCVPatchTST


class TestModelForwardPassShape:
    """Tests for model forward pass shape - Property 11."""
    
    @given(
        batch_size=st.integers(1, 8),
        n_channels=st.integers(1, 7),
        lookback=st.sampled_from([48, 72, 96]),
        horizon=st.sampled_from([12, 24, 48]),
        d_model=st.sampled_from([64, 128])
    )
    @settings(max_examples=100)
    def test_model_forward_pass_shape(
        self,
        batch_size: int,
        n_channels: int,
        lookback: int,
        horizon: int,
        d_model: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 11: Model Forward Pass Shape**
        
        *For any* valid input of shape (batch, C, L), the complete MCV-PatchTST model
        should produce output of shape (batch, C, H) where H is the forecast horizon.
        
        **Validates: Requirements 7.1, 7.2, 8.2**
        """
        # Create model with all components enabled
        model = MCVPatchTST(
            n_channels=n_channels,
            lookback=lookback,
            horizon=horizon,
            d_model=d_model,
            patch_sizes=[8, 16, 24],
            n_heads=8,
            n_layers=2,  # Reduced for faster testing
            d_ff=d_model * 2,
            dropout=0.0,  # Disable dropout for deterministic testing
            use_multi_scale=True,
            use_cross_variate=True,
            use_global_pos=True
        )
        model.eval()
        
        # Create random input: (batch, channels, lookback)
        x = torch.randn(batch_size, n_channels, lookback)
        
        # Forward pass
        with torch.no_grad():
            output = model(x)
        
        # Property: output shape should be (batch, channels, horizon)
        expected_shape = (batch_size, n_channels, horizon)
        
        assert output.shape == expected_shape, \
            f"Output shape should be {expected_shape}, got {output.shape}"
        
        # Additional checks: output should not contain NaN or Inf
        assert not torch.isnan(output).any(), "Output should not contain NaN"
        assert not torch.isinf(output).any(), "Output should not contain Inf"



class TestModelSerializationRoundTrip:
    """Tests for model serialization round-trip - Property 12."""
    
    @given(
        n_channels=st.integers(1, 7),
        lookback=st.sampled_from([48, 72, 96]),
        horizon=st.sampled_from([12, 24]),
        d_model=st.sampled_from([64, 128])
    )
    @settings(max_examples=100)
    def test_model_serialization_round_trip(
        self,
        n_channels: int,
        lookback: int,
        horizon: int,
        d_model: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 12: Model Serialization Round-Trip**
        
        *For any* trained MCV-PatchTST model, saving and loading the checkpoint
        should produce a model that generates identical outputs for the same input.
        
        **Validates: Requirements 8.4**
        """
        # Create model
        model = MCVPatchTST(
            n_channels=n_channels,
            lookback=lookback,
            horizon=horizon,
            d_model=d_model,
            patch_sizes=[8, 16, 24],
            n_heads=8,
            n_layers=2,
            d_ff=d_model * 2,
            dropout=0.0,
            use_multi_scale=True,
            use_cross_variate=True,
            use_global_pos=True
        )
        model.eval()
        
        # Create test input
        x = torch.randn(2, n_channels, lookback)
        
        # Get original output
        with torch.no_grad():
            original_output = model(x)
        
        # Save model to temporary file
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            checkpoint_path = f.name
        
        try:
            # Save checkpoint with config
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'config': model.get_config()
            }
            torch.save(checkpoint, checkpoint_path)
            
            # Load checkpoint
            loaded_checkpoint = torch.load(checkpoint_path, weights_only=False)
            
            # Create new model from config
            loaded_model = MCVPatchTST.from_config(loaded_checkpoint['config'])
            loaded_model.load_state_dict(loaded_checkpoint['model_state_dict'])
            loaded_model.eval()
            
            # Get output from loaded model
            with torch.no_grad():
                loaded_output = loaded_model(x)
            
            # Property: outputs should be identical
            assert torch.allclose(original_output, loaded_output, atol=1e-6), \
                f"Loaded model output should match original. Max diff: {(original_output - loaded_output).abs().max()}"
            
        finally:
            # Clean up temporary file
            if os.path.exists(checkpoint_path):
                os.remove(checkpoint_path)


class TestAblationComponentDisabling:
    """Tests for ablation component disabling - Property 15."""
    
    @given(
        use_multi_scale=st.booleans(),
        use_cross_variate=st.booleans(),
        use_global_pos=st.booleans()
    )
    @settings(max_examples=100)
    def test_ablation_component_disabling(
        self,
        use_multi_scale: bool,
        use_cross_variate: bool,
        use_global_pos: bool
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 15: Ablation Component Disabling**
        
        *For any* ablation configuration, disabling a component (multi-scale,
        cross-variate, or global positional) should result in a model that
        does not use that component's parameters.
        
        **Validates: Requirements 12.1**
        """
        n_channels = 7
        lookback = 96
        horizon = 24
        d_model = 128
        
        # Create model with specified ablation flags
        model = MCVPatchTST(
            n_channels=n_channels,
            lookback=lookback,
            horizon=horizon,
            d_model=d_model,
            patch_sizes=[8, 16, 24],
            n_heads=8,
            n_layers=2,
            d_ff=d_model * 2,
            dropout=0.1,
            use_multi_scale=use_multi_scale,
            use_cross_variate=use_cross_variate,
            use_global_pos=use_global_pos
        )
        
        # Get component parameters
        component_params = model.get_component_parameters()
        
        # Property: disabled components should not have parameters
        if not use_multi_scale:
            assert 'multi_scale_patch' not in component_params, \
                "Multi-scale patch should not be present when disabled"
            assert 'single_scale_patch' in component_params, \
                "Single-scale patch should be present when multi-scale is disabled"
        else:
            assert 'multi_scale_patch' in component_params, \
                "Multi-scale patch should be present when enabled"
        
        if not use_cross_variate:
            assert 'cross_variate_attention' not in component_params, \
                "Cross-variate attention should not be present when disabled"
        else:
            assert 'cross_variate_attention' in component_params, \
                "Cross-variate attention should be present when enabled"
            assert component_params['cross_variate_attention'] > 0, \
                "Cross-variate attention should have parameters when enabled"
        
        if not use_global_pos:
            assert 'positional_encoding' not in component_params, \
                "Positional encoding should not be present when disabled"
        else:
            assert 'positional_encoding' in component_params, \
                "Positional encoding should be present when enabled"
            assert component_params['positional_encoding'] > 0, \
                "Positional encoding should have parameters when enabled"
        
        # Verify model still produces valid output
        model.eval()
        x = torch.randn(2, n_channels, lookback)
        
        with torch.no_grad():
            output = model(x)
        
        expected_shape = (2, n_channels, horizon)
        assert output.shape == expected_shape, \
            f"Output shape should be {expected_shape}, got {output.shape}"
        assert not torch.isnan(output).any(), "Output should not contain NaN"
        assert not torch.isinf(output).any(), "Output should not contain Inf"
