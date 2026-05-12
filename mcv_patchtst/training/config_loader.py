"""Configuration loading and validation for MCV-PatchTST.

This module provides comprehensive configuration management including:
- YAML config file loading
- Validation of all required parameters
- Saving config with checkpoints

**Validates: Requirements 13.1, 13.2, 13.3**
"""

import os
import json
import yaml
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional
from pathlib import Path


class ConfigValidationError(Exception):
    """Raised when configuration validation fails."""
    
    def __init__(self, missing_params: List[str], message: str = None):
        self.missing_params = missing_params
        if message is None:
            message = f"Missing required parameters: {', '.join(missing_params)}"
        super().__init__(message)


@dataclass
class DataConfig:
    """Data configuration parameters."""
    path: str = "data/household_power_consumption.txt"
    resolution: str = "hourly"
    lookback: int = 96
    horizon: int = 24
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    
    def validate(self) -> List[str]:
        """Validate data config and return list of missing/invalid params."""
        missing = []
        if not self.path:
            missing.append("data.path")
        if self.resolution not in ['minutely', 'hourly', 'daily', 'weekly']:
            missing.append("data.resolution (must be one of: minutely, hourly, daily, weekly)")
        if self.lookback <= 0:
            missing.append("data.lookback (must be positive)")
        if self.horizon <= 0:
            missing.append("data.horizon (must be positive)")
        if not (0 < self.train_ratio < 1):
            missing.append("data.train_ratio (must be between 0 and 1)")
        if not (0 < self.val_ratio < 1):
            missing.append("data.val_ratio (must be between 0 and 1)")
        if self.train_ratio + self.val_ratio >= 1:
            missing.append("data.train_ratio + data.val_ratio (must be less than 1)")
        return missing


@dataclass
class ModelConfig:
    """Model configuration parameters."""
    d_model: int = 128
    patch_sizes: List[int] = field(default_factory=lambda: [8, 16, 24])
    n_heads: int = 8
    n_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.1
    use_multi_scale: bool = True
    use_cross_variate: bool = True
    use_global_pos: bool = True

    def validate(self) -> List[str]:
        """Validate model config and return list of missing/invalid params."""
        missing = []
        if self.d_model <= 0:
            missing.append("model.d_model (must be positive)")
        if not self.patch_sizes or len(self.patch_sizes) == 0:
            missing.append("model.patch_sizes (must be non-empty list)")
        if any(p <= 0 for p in self.patch_sizes):
            missing.append("model.patch_sizes (all values must be positive)")
        if self.n_heads <= 0:
            missing.append("model.n_heads (must be positive)")
        if self.n_layers <= 0:
            missing.append("model.n_layers (must be positive)")
        if self.d_ff <= 0:
            missing.append("model.d_ff (must be positive)")
        if not (0 <= self.dropout < 1):
            missing.append("model.dropout (must be between 0 and 1)")
        return missing


@dataclass
class TrainingConfigSection:
    """Training configuration parameters."""
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 10
    scheduler: str = "cosine"
    
    def validate(self) -> List[str]:
        """Validate training config and return list of missing/invalid params."""
        missing = []
        if self.learning_rate <= 0:
            missing.append("training.learning_rate (must be positive)")
        if self.weight_decay < 0:
            missing.append("training.weight_decay (must be non-negative)")
        if self.batch_size <= 0:
            missing.append("training.batch_size (must be positive)")
        if self.max_epochs <= 0:
            missing.append("training.max_epochs (must be positive)")
        if self.patience <= 0:
            missing.append("training.patience (must be positive)")
        if self.scheduler not in ['cosine', 'step', 'none']:
            missing.append("training.scheduler (must be one of: cosine, step, none)")
        return missing


@dataclass
class ExperimentConfig:
    """Experiment configuration parameters."""
    name: str = "mcv_patchtst_experiment"
    seed: int = 42
    checkpoint_dir: str = "checkpoints"
    
    def validate(self) -> List[str]:
        """Validate experiment config and return list of missing/invalid params."""
        missing = []
        if not self.name:
            missing.append("experiment.name")
        if self.seed < 0:
            missing.append("experiment.seed (must be non-negative)")
        if not self.checkpoint_dir:
            missing.append("experiment.checkpoint_dir")
        return missing


@dataclass
class FullConfig:
    """Complete configuration for MCV-PatchTST experiments.
    
    **Validates: Requirements 13.1, 13.2, 13.3**
    """
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfigSection = field(default_factory=TrainingConfigSection)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    def validate(self) -> List[str]:
        """Validate all config sections and return list of missing/invalid params.
        
        **Validates: Requirements 13.2**
        """
        missing = []
        missing.extend(self.data.validate())
        missing.extend(self.model.validate())
        missing.extend(self.training.validate())
        missing.extend(self.experiment.validate())
        return missing
    
    def validate_or_raise(self) -> None:
        """Validate config and raise ConfigValidationError if invalid.
        
        **Validates: Requirements 13.2**
        """
        missing = self.validate()
        if missing:
            raise ConfigValidationError(missing)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to nested dictionary."""
        return {
            'data': asdict(self.data),
            'model': asdict(self.model),
            'training': asdict(self.training),
            'experiment': asdict(self.experiment),
        }
    
    def to_yaml(self) -> str:
        """Serialize configuration to YAML string."""
        return yaml.dump(self.to_dict(), default_flow_style=False, sort_keys=False)
    
    def to_json(self) -> str:
        """Serialize configuration to JSON string."""
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FullConfig':
        """Create from nested dictionary.
        
        **Validates: Requirements 13.1**
        """
        config = cls()
        
        if 'data' in data:
            config.data = DataConfig(**data['data'])
        if 'model' in data:
            config.model = ModelConfig(**data['model'])
        if 'training' in data:
            config.training = TrainingConfigSection(**data['training'])
        if 'experiment' in data:
            config.experiment = ExperimentConfig(**data['experiment'])
        
        return config
    
    @classmethod
    def from_yaml(cls, yaml_str: str) -> 'FullConfig':
        """Deserialize configuration from YAML string.
        
        **Validates: Requirements 13.1**
        """
        data = yaml.safe_load(yaml_str)
        if data is None:
            data = {}
        return cls.from_dict(data)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'FullConfig':
        """Deserialize configuration from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)


def load_config(path: str, validate: bool = True) -> FullConfig:
    """Load configuration from YAML file.
    
    Args:
        path: Path to YAML configuration file
        validate: Whether to validate the configuration (default True)
    
    Returns:
        FullConfig object with all parameters
    
    Raises:
        FileNotFoundError: If config file doesn't exist
        ConfigValidationError: If validation fails and validate=True
    
    **Validates: Requirements 13.1, 13.2**
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")
    
    with open(path, 'r') as f:
        content = f.read()
    
    if path.endswith('.json'):
        config = FullConfig.from_json(content)
    else:
        config = FullConfig.from_yaml(content)
    
    if validate:
        config.validate_or_raise()
    
    return config


def save_config(config: FullConfig, path: str) -> None:
    """Save configuration to file.
    
    Args:
        config: FullConfig object to save
        path: Path to save configuration (YAML or JSON based on extension)
    
    **Validates: Requirements 13.3**
    """
    # Create directory if it doesn't exist
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    
    if path.endswith('.json'):
        content = config.to_json()
    else:
        content = config.to_yaml()
    
    with open(path, 'w') as f:
        f.write(content)


def save_config_with_checkpoint(
    config: FullConfig,
    checkpoint_dir: str,
    checkpoint_name: str = "config.yaml"
) -> str:
    """Save configuration alongside model checkpoint.
    
    Args:
        config: FullConfig object to save
        checkpoint_dir: Directory where checkpoint is saved
        checkpoint_name: Name of config file (default "config.yaml")
    
    Returns:
        Path to saved config file
    
    **Validates: Requirements 13.3**
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    config_path = os.path.join(checkpoint_dir, checkpoint_name)
    save_config(config, config_path)
    return config_path


def validate_config_dict(data: Dict[str, Any]) -> List[str]:
    """Validate a configuration dictionary without creating a FullConfig.
    
    This is useful for checking raw config data before instantiation.
    
    Args:
        data: Configuration dictionary
    
    Returns:
        List of missing or invalid parameter descriptions
    
    **Validates: Requirements 13.2**
    """
    missing = []
    
    # Check required top-level sections
    required_sections = ['data', 'model', 'training', 'experiment']
    for section in required_sections:
        if section not in data:
            missing.append(f"{section} (required section)")
    
    # If sections exist, validate them
    try:
        config = FullConfig.from_dict(data)
        missing.extend(config.validate())
    except (TypeError, KeyError) as e:
        missing.append(f"Invalid config structure: {str(e)}")
    
    return missing


def get_required_parameters() -> Dict[str, List[str]]:
    """Get list of all required parameters by section.
    
    Returns:
        Dictionary mapping section names to lists of required parameter names
    """
    return {
        'data': ['path', 'resolution', 'lookback', 'horizon', 'train_ratio', 'val_ratio'],
        'model': ['d_model', 'patch_sizes', 'n_heads', 'n_layers', 'd_ff', 'dropout',
                  'use_multi_scale', 'use_cross_variate', 'use_global_pos'],
        'training': ['learning_rate', 'weight_decay', 'batch_size', 'max_epochs',
                     'patience', 'scheduler'],
        'experiment': ['name', 'seed', 'checkpoint_dir'],
    }
