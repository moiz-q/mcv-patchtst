"""Training configuration dataclass for MCV-PatchTST.

This module defines the TrainingConfig dataclass with all training hyperparameters
and serialization support.

**Validates: Requirements 9.1, 9.2**
"""

import json
import yaml
from dataclasses import dataclass, asdict
from typing import Any, Dict


@dataclass
class TrainingConfig:
    """Training configuration with all hyperparameters.
    
    Attributes:
        learning_rate: Initial learning rate for AdamW optimizer (default 1e-4)
        weight_decay: L2 regularization weight for AdamW (default 1e-5)
        batch_size: Number of samples per training batch (default 64)
        max_epochs: Maximum number of training epochs (default 100)
        patience: Early stopping patience - epochs without improvement (default 10)
        scheduler: Learning rate scheduler type (default 'cosine')
        checkpoint_dir: Directory for saving model checkpoints (default 'checkpoints')
        min_lr: Minimum learning rate for cosine annealing (default 1e-6)
        gradient_clip: Maximum gradient norm for clipping (default 1.0)
        log_interval: Log training metrics every N batches (default 100)
        checkpoint_interval: Save checkpoint every N epochs (default 10)
    
    **Validates: Requirements 9.1, 9.2**
    """
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 10
    scheduler: str = 'cosine'
    checkpoint_dir: str = 'checkpoints'
    min_lr: float = 1e-6
    gradient_clip: float = 1.0
    log_interval: int = 100
    checkpoint_interval: int = 10
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Serialize configuration to JSON string."""
        return json.dumps(self.to_dict(), indent=2)
    
    def to_yaml(self) -> str:
        """Serialize configuration to YAML string."""
        return yaml.dump(self.to_dict(), default_flow_style=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TrainingConfig':
        """Create from dictionary."""
        return cls(**data)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'TrainingConfig':
        """Deserialize configuration from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)
    
    @classmethod
    def from_yaml(cls, yaml_str: str) -> 'TrainingConfig':
        """Deserialize configuration from YAML string."""
        data = yaml.safe_load(yaml_str)
        return cls.from_dict(data)
    
    @classmethod
    def from_file(cls, path: str) -> 'TrainingConfig':
        """Load configuration from file (JSON or YAML based on extension)."""
        with open(path, 'r') as f:
            content = f.read()
        
        if path.endswith('.json'):
            return cls.from_json(content)
        elif path.endswith('.yaml') or path.endswith('.yml'):
            return cls.from_yaml(content)
        else:
            # Try YAML first, then JSON
            try:
                return cls.from_yaml(content)
            except yaml.YAMLError:
                return cls.from_json(content)
    
    def save(self, path: str) -> None:
        """Save configuration to file (JSON or YAML based on extension)."""
        if path.endswith('.json'):
            content = self.to_json()
        else:
            content = self.to_yaml()
        
        with open(path, 'w') as f:
            f.write(content)
