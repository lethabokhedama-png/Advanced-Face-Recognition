"""
Configuration loader for face recognition system.
Loads and validates YAML configuration files.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Config:
    """Configuration manager for face recognition system."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to config.yaml file
        """
        if config_path is None:
            # Default to config/config.yaml
            config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self._validate_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            logger.error(f"Config file not found: {self.config_path}")
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Loaded configuration from {self.config_path}")
            return config
        except yaml.YAMLError as e:
            logger.error(f"Error parsing config file: {e}")
            raise
    
    def _validate_config(self):
        """Validate required configuration fields."""
        required_sections = ['model', 'detection', 'recognition', 'input', 'output']
        
        for section in required_sections:
            if section not in self.config:
                logger.warning(f"Missing config section: {section}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key path (e.g., 'model.detector').
        
        Args:
            key: Dot-separated key path
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """
        Set configuration value by key path.
        
        Args:
            key: Dot-separated key path
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, path: Optional[str] = None):
        """
        Save configuration to file.
        
        Args:
            path: Path to save (default: original config path)
        """
        save_path = Path(path) if path else self.config_path
        
        try:
            with open(save_path, 'w') as f:
                yaml.safe_dump(self.config, f, default_flow_style=False, indent=2)
            logger.info(f"Saved configuration to {save_path}")
        except Exception as e:
            logger.error(f"Error saving config: {e}")
            raise
    
    @property
    def model(self) -> Dict[str, Any]:
        """Get model configuration."""
        return self.config.get('model', {})
    
    @property
    def detection(self) -> Dict[str, Any]:
        """Get detection configuration."""
        return self.config.get('detection', {})
    
    @property
    def recognition(self) -> Dict[str, Any]:
        """Get recognition configuration."""
        return self.config.get('recognition', {})
    
    @property
    def input(self) -> Dict[str, Any]:
        """Get input configuration."""
        return self.config.get('input', {})
    
    @property
    def output(self) -> Dict[str, Any]:
        """Get output configuration."""
        return self.config.get('output', {})
    
    @property
    def training(self) -> Dict[str, Any]:
        """Get training configuration."""
        return self.config.get('training', {})
    
    @property
    def performance(self) -> Dict[str, Any]:
        """Get performance configuration."""
        return self.config.get('performance', {})


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config.yaml file
        
    Returns:
        Config object
    """
    return Config(config_path)