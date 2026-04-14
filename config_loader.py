"""
Configuration Loader for Federated Learning Simulation
Loads settings from config.yaml and provides easy access throughout the project
"""

import yaml
import os
from pathlib import Path
from typing import Any, Dict


class Config:
    """
    Configuration class that loads settings from config.yaml

    Usage:
        from config_loader import config

        num_clients = config.clients.total
        learning_rate = config.training.learning_rate
        dataset_name = config.data.dataset
    """

    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize configuration from YAML file

        Args:
            config_path: Path to config.yaml file
        """
        self.config_path = config_path
        self._config = self._load_config()
        self._create_directories()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        with open(self.config_path, 'r') as f:
            config_dict = yaml.safe_load(f)

        return config_dict

    def _create_directories(self):
        """Create necessary directories if they don't exist"""
        directories = [
            self._config['data']['data_path'],
            self._config['logging']['save_path'],
            self._config['logging']['model_save_path'],
            self._config['plotting']['plot_path'],
        ]

        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)

    def __getattr__(self, name: str):
        """
        Allow dot notation access to config values

        Example: config.clients returns the clients section
        """
        if name.startswith('_'):
            # Allow access to private attributes
            return object.__getattribute__(self, name)

        if name in self._config:
            value = self._config[name]
            # If value is a dictionary, wrap it in ConfigSection for nested access
            if isinstance(value, dict):
                return ConfigSection(value)
            return value

        raise AttributeError(f"Configuration has no attribute '{name}'")

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value with default fallback

        Args:
            key: Configuration key
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        return self._config.get(key, default)

    def update(self, updates: Dict[str, Any]):
        """
        Update configuration values programmatically

        Args:
            updates: Dictionary of updates to apply
        """
        self._deep_update(self._config, updates)

    def _deep_update(self, base_dict: Dict, update_dict: Dict):
        """Recursively update nested dictionaries"""
        for key, value in update_dict.items():
            if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value

    def save(self, path: str = None):
        """
        Save current configuration to YAML file

        Args:
            path: Path to save config (default: original config_path)
        """
        save_path = path or self.config_path
        with open(save_path, 'w') as f:
            yaml.dump(self._config, f, default_flow_style=False, indent=2)

    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary"""
        return self._config.copy()


class ConfigSection:
    """
    Wrapper for configuration sections to enable dot notation access

    Example:
        clients = ConfigSection({'total': 10, 'per_round': 5})
        print(clients.total)  # 10
        print(clients.per_round)  # 5
    """

    def __init__(self, section_dict: Dict[str, Any]):
        self._section = section_dict

    def __getattr__(self, name: str):
        if name.startswith('_'):
            return object.__getattribute__(self, name)

        if name in self._section:
            value = self._section[name]
            # Recursively wrap nested dictionaries
            if isinstance(value, dict):
                return ConfigSection(value)
            return value

        raise AttributeError(f"Configuration section has no attribute '{name}'")

    def get(self, key: str, default: Any = None) -> Any:
        """Get value with default fallback"""
        return self._section.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        """Return section as dictionary"""
        return self._section.copy()


# Global configuration instance
# Import this in other modules: from config_loader import config
config = Config()


# Example usage and testing
if __name__ == "__main__":
    # Test configuration loading
    print("=" * 60)
    print("Federated Learning Configuration")
    print("=" * 60)

    print(f"\n[Clients]")
    print(f"  Total clients: {config.clients.total}")
    print(f"  Clients per round: {config.clients.per_round}")

    print(f"\n[Training]")
    print(f"  Local epochs: {config.training.local_epochs}")
    print(f"  Global rounds: {config.training.global_rounds}")
    print(f"  Batch size: {config.training.batch_size}")
    print(f"  Learning rate: {config.training.learning_rate}")
    print(f"  Optimizer: {config.training.optimizer}")

    print(f"\n[Data]")
    print(f"  Dataset: {config.data.dataset}")
    print(f"  IID: {config.data.iid}")
    print(f"  Data path: {config.data.data_path}")

    print(f"\n[Model]")
    print(f"  Architecture: {config.model.architecture}")

    print(f"\n[Strategy]")
    print(f"  Aggregation: {config.strategy.name}")

    print(f"\n[Experiment]")
    print(f"  Name: {config.experiment.name}")
    print(f"  Seed: {config.experiment.seed}")
    print(f"  Device: {config.experiment.device}")

    print("\n" + "=" * 60)
