"""Property-based tests for MCV-PatchTST configuration validation.

**Feature: mcv-patchtst-forecasting, Property 16: Configuration Validation**
**Validates: Requirements 13.2**
"""

import os
import tempfile
import pytest
from hypothesis import given, strategies as st, settings, assume
from typing import Dict, Any, List

from mcv_patchtst.training.config_loader import (
    FullConfig,
    DataConfig,
    ModelConfig,
    TrainingConfigSection,
    ExperimentConfig,
    ConfigValidationError,
    load_config,
    save_config,
    validate_config_dict,
    get_required_parameters,
)


# Strategies for generating valid config values
valid_resolution = st.sampled_from(['minutely', 'hourly', 'daily', 'weekly'])
valid_scheduler = st.sampled_from(['cosine', 'step', 'none'])
positive_int = st.integers(min_value=1, max_value=1000)
positive_float = st.floats(min_value=1e-10, max_value=1.0, allow_nan=False, allow_infinity=False)
small_positive_float = st.floats(min_value=1e-10, max_value=0.1, allow_nan=False, allow_infinity=False)
ratio_float = st.floats(min_value=0.01, max_value=0.49, allow_nan=False, allow_infinity=False)
# Use alphanumeric characters for valid identifiers
non_empty_string = st.text(
    min_size=1, 
    max_size=50, 
    alphabet=st.characters(whitelist_categories=('L', 'N'), whitelist_characters='_')
)


@st.composite
def valid_data_config(draw) -> Dict[str, Any]:
    """Generate valid data configuration."""
    train_ratio = draw(ratio_float)
    val_ratio = draw(ratio_float)
    # Ensure train + val < 1
    if train_ratio + val_ratio >= 0.99:
        val_ratio = 0.99 - train_ratio - 0.01
    
    return {
        'path': draw(non_empty_string) + '.txt',
        'resolution': draw(valid_resolution),
        'lookback': draw(positive_int),
        'horizon': draw(positive_int),
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
    }


@st.composite
def valid_model_config(draw) -> Dict[str, Any]:
    """Generate valid model configuration."""
    return {
        'd_model': draw(positive_int),
        'patch_sizes': draw(st.lists(positive_int, min_size=1, max_size=5)),
        'n_heads': draw(positive_int),
        'n_layers': draw(positive_int),
        'd_ff': draw(positive_int),
        'dropout': draw(st.floats(min_value=0.0, max_value=0.99, allow_nan=False)),
        'use_multi_scale': draw(st.booleans()),
        'use_cross_variate': draw(st.booleans()),
        'use_global_pos': draw(st.booleans()),
    }


@st.composite
def valid_training_config(draw) -> Dict[str, Any]:
    """Generate valid training configuration."""
    return {
        'learning_rate': draw(small_positive_float),
        'weight_decay': draw(st.floats(min_value=0.0, max_value=0.1, allow_nan=False)),
        'batch_size': draw(positive_int),
        'max_epochs': draw(positive_int),
        'patience': draw(positive_int),
        'scheduler': draw(valid_scheduler),
    }


@st.composite
def valid_experiment_config(draw) -> Dict[str, Any]:
    """Generate valid experiment configuration."""
    return {
        'name': draw(non_empty_string),
        'seed': draw(st.integers(min_value=0, max_value=10000)),
        'checkpoint_dir': draw(non_empty_string),
    }


@st.composite
def valid_full_config(draw) -> Dict[str, Any]:
    """Generate a complete valid configuration."""
    return {
        'data': draw(valid_data_config()),
        'model': draw(valid_model_config()),
        'training': draw(valid_training_config()),
        'experiment': draw(valid_experiment_config()),
    }


class TestConfigurationValidation:
    """Tests for configuration validation - Property 16.
    
    **Feature: mcv-patchtst-forecasting, Property 16: Configuration Validation**
    **Validates: Requirements 13.2**
    """
    
    @given(config_dict=valid_full_config())
    @settings(max_examples=100)
    def test_valid_config_passes_validation(self, config_dict: Dict[str, Any]):
        """
        **Feature: mcv-patchtst-forecasting, Property 16: Configuration Validation**
        
        *For any* valid configuration dictionary with all required parameters,
        the validation should pass without errors.
        
        **Validates: Requirements 13.2**
        """
        config = FullConfig.from_dict(config_dict)
        missing = config.validate()
        
        # Property: valid config should have no missing parameters
        assert len(missing) == 0, f"Valid config should pass validation, but got: {missing}"
    
    @given(
        config_dict=valid_full_config(),
        section_to_remove=st.sampled_from(['data', 'model', 'training', 'experiment'])
    )
    @settings(max_examples=100)
    def test_missing_section_raises_validation_error(
        self, config_dict: Dict[str, Any], section_to_remove: str
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 16: Configuration Validation**
        
        *For any* configuration file missing a required section,
        the system should identify the missing section during validation.
        
        **Validates: Requirements 13.2**
        """
        # Remove a required section
        del config_dict[section_to_remove]
        
        # Validate the incomplete config
        missing = validate_config_dict(config_dict)
        
        # Property: missing section should be identified
        assert any(section_to_remove in m for m in missing), \
            f"Missing section '{section_to_remove}' should be identified in validation errors"
    
    @given(config_dict=valid_full_config())
    @settings(max_examples=100)
    def test_missing_data_path_raises_error(self, config_dict: Dict[str, Any]):
        """
        **Feature: mcv-patchtst-forecasting, Property 16: Configuration Validation**
        
        *For any* configuration with empty data.path,
        the system should raise a validation error.
        
        **Validates: Requirements 13.2**
        """
        config_dict['data']['path'] = ''
        
        config = FullConfig.from_dict(config_dict)
        missing = config.validate()
        
        # Property: empty path should be identified
        assert any('data.path' in m for m in missing), \
            "Empty data.path should be identified in validation errors"
    
    @given(
        config_dict=valid_full_config(),
        invalid_resolution=st.text(min_size=1, max_size=10).filter(
            lambda x: x not in ['minutely', 'hourly', 'daily', 'weekly']
        )
    )
    @settings(max_examples=100)
    def test_invalid_resolution_raises_error(
        self, config_dict: Dict[str, Any], invalid_resolution: str
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 16: Configuration Validation**
        
        *For any* configuration with invalid resolution value,
        the system should raise a validation error.
        
        **Validates: Requirements 13.2**
        """
        config_dict['data']['resolution'] = invalid_resolution
        
        config = FullConfig.from_dict(config_dict)
        missing = config.validate()
        
        # Property: invalid resolution should be identified
        assert any('resolution' in m for m in missing), \
            f"Invalid resolution '{invalid_resolution}' should be identified in validation errors"
    
    @given(
        config_dict=valid_full_config(),
        invalid_value=st.integers(max_value=0)
    )
    @settings(max_examples=100)
    def test_non_positive_lookback_raises_error(
        self, config_dict: Dict[str, Any], invalid_value: int
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 16: Configuration Validation**
        
        *For any* configuration with non-positive lookback,
        the system should raise a validation error.
        
        **Validates: Requirements 13.2**
        """
        config_dict['data']['lookback'] = invalid_value
        
        config = FullConfig.from_dict(config_dict)
        missing = config.validate()
        
        # Property: non-positive lookback should be identified
        assert any('lookback' in m for m in missing), \
            f"Non-positive lookback {invalid_value} should be identified in validation errors"


    @given(
        config_dict=valid_full_config(),
        invalid_scheduler=st.text(min_size=1, max_size=10).filter(
            lambda x: x not in ['cosine', 'step', 'none']
        )
    )
    @settings(max_examples=100)
    def test_invalid_scheduler_raises_error(
        self, config_dict: Dict[str, Any], invalid_scheduler: str
    ):
        """
        **Feature: mcv-patchtst-forecasting, Property 16: Configuration Validation**
        
        *For any* configuration with invalid scheduler value,
        the system should raise a validation error.
        
        **Validates: Requirements 13.2**
        """
        config_dict['training']['scheduler'] = invalid_scheduler
        
        config = FullConfig.from_dict(config_dict)
        missing = config.validate()
        
        # Property: invalid scheduler should be identified
        assert any('scheduler' in m for m in missing), \
            f"Invalid scheduler '{invalid_scheduler}' should be identified in validation errors"


class TestConfigSaveLoad:
    """Tests for configuration save/load functionality."""
    
    @given(config_dict=valid_full_config())
    @settings(max_examples=50)
    def test_config_yaml_round_trip(self, config_dict: Dict[str, Any]):
        """
        Test that config can be saved to YAML and loaded back.
        
        **Validates: Requirements 13.1, 13.3**
        """
        config = FullConfig.from_dict(config_dict)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
        
        try:
            # Save config
            save_config(config, temp_path)
            
            # Load config back
            loaded_config = load_config(temp_path, validate=False)
            
            # Property: loaded config should match original
            assert loaded_config.data.path == config.data.path
            assert loaded_config.data.resolution == config.data.resolution
            assert loaded_config.model.d_model == config.model.d_model
            assert loaded_config.training.learning_rate == config.training.learning_rate
            assert loaded_config.experiment.name == config.experiment.name
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_load_nonexistent_file_raises_error(self):
        """Test that loading a non-existent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_config('/nonexistent/path/config.yaml')
    
    def test_validate_or_raise_with_invalid_config(self):
        """Test that validate_or_raise raises ConfigValidationError for invalid config."""
        config = FullConfig()
        config.data.path = ''  # Invalid: empty path
        
        with pytest.raises(ConfigValidationError) as exc_info:
            config.validate_or_raise()
        
        assert 'data.path' in str(exc_info.value.missing_params)


class TestGetRequiredParameters:
    """Tests for get_required_parameters function."""
    
    def test_returns_all_sections(self):
        """Test that all required sections are returned."""
        params = get_required_parameters()
        
        assert 'data' in params
        assert 'model' in params
        assert 'training' in params
        assert 'experiment' in params
    
    def test_data_section_has_required_params(self):
        """Test that data section has all required parameters."""
        params = get_required_parameters()
        
        assert 'path' in params['data']
        assert 'resolution' in params['data']
        assert 'lookback' in params['data']
        assert 'horizon' in params['data']
    
    def test_model_section_has_required_params(self):
        """Test that model section has all required parameters."""
        params = get_required_parameters()
        
        assert 'd_model' in params['model']
        assert 'patch_sizes' in params['model']
        assert 'n_heads' in params['model']
