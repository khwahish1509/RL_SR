"""
Configuration module for RL-SR-IDP framework.

Centralizes all hyperparameters, paths, and settings for reproducibility.
"""

import os
from pathlib import Path
from typing import Dict, Any
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Central configuration class for the framework."""

    def __init__(self, config_path: str = None):
        """
        Initialize configuration.

        Args:
            config_path: Optional path to YAML config file to override defaults
        """
        # Project paths
        self.PROJECT_ROOT = Path(__file__).parent.parent
        self.DATA_DIR = self.PROJECT_ROOT / "data"
        self.RAW_DATA_DIR = self.DATA_DIR / "raw"
        self.PROCESSED_DATA_DIR = self.DATA_DIR / "processed"
        self.RESULTS_DIR = self.PROJECT_ROOT / "results"
        self.CHECKPOINT_DIR = self.PROJECT_ROOT / "checkpoints"
        self.LOGS_DIR = self.PROJECT_ROOT / "logs"

        # Create directories if they don't exist
        for dir_path in [
            self.DATA_DIR,
            self.RAW_DATA_DIR,
            self.PROCESSED_DATA_DIR,
            self.RESULTS_DIR,
            self.CHECKPOINT_DIR,
            self.LOGS_DIR,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Computational settings
        self.DEVICE = os.getenv("DEVICE", "cpu")
        self.N_ENVS = int(os.getenv("N_ENVS", "4"))
        self.RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

        # RL Hyperparameters (defaults for PPO)
        self.RL_CONFIG = {
            "algorithm": "PPO",
            "policy": "MlpPolicy",
            "learning_rate": 3e-4,
            "n_steps": 2048,
            "batch_size": 64,
            "n_epochs": 10,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "total_timesteps": 100000,
            "verbose": 1,
        }

        # SR Hyperparameters (PySR)
        self.SR_CONFIG = {
            "population_size": 30,
            "niterations": 40,
            "binary_operators": ["+", "-", "*", "/"],
            "unary_operators": ["exp", "log", "sin", "cos"],
            "complexity_of_operators": {"+": 1, "-": 1, "*": 2, "/": 2, "exp": 3, "log": 3},
            "parsimony": 0.01,
            "maxsize": 20,
            "R2_threshold": 0.82,
        }

        # Environment-specific settings
        self.ENV_CONFIG = {
            "docking": {
                "state_dim": 10,  # Pose + protein features
                "action_dim": 6,  # Translation (3) + Rotation (3)
                "max_steps": 100,
                "target_affinity": -58.0,  # kcal/mol
                "rmsd_threshold": 6.3,  # Angstroms
            },
            "conformational": {
                "state_dim": 50,  # Dihedral angles, structural features
                "action_dim": 10,  # Bias forces on collective variables
                "max_steps": 500,
                "exploration_bonus_coef": 0.1,
            },
            "drug_discovery": {
                "max_atoms": 50,
                "max_steps": 20,
                "affinity_weight": 0.7,
                "druglikeness_weight": 0.3,
            },
        }

        # Gemini API settings
        self.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
        self.GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-pro")

        # Dataset information
        self.DATASETS = {
            "disprot_id": "DP00070",  # Alpha-synuclein
            "ped_id": "PED00006",  # Alpha-synuclein NMR ensemble
        }

        # Load custom config if provided
        if config_path and Path(config_path).exists():
            self.load_from_yaml(config_path)

    def load_from_yaml(self, yaml_path: str):
        """Load and merge configuration from YAML file."""
        with open(yaml_path, "r") as f:
            custom_config = yaml.safe_load(f)

        # Update configs
        if "rl" in custom_config:
            self.RL_CONFIG.update(custom_config["rl"])
        if "sr" in custom_config:
            self.SR_CONFIG.update(custom_config["sr"])
        if "env" in custom_config:
            for env_name, env_params in custom_config["env"].items():
                if env_name in self.ENV_CONFIG:
                    self.ENV_CONFIG[env_name].update(env_params)

    def save_to_yaml(self, yaml_path: str):
        """Save current configuration to YAML file."""
        config_dict = {
            "rl": self.RL_CONFIG,
            "sr": self.SR_CONFIG,
            "env": self.ENV_CONFIG,
        }
        with open(yaml_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)

    def get_rl_config(self, env_type: str = None) -> Dict[str, Any]:
        """Get RL configuration, optionally merged with env-specific settings."""
        config = self.RL_CONFIG.copy()
        if env_type and env_type in self.ENV_CONFIG:
            config.update(self.ENV_CONFIG[env_type])
        return config

    def get_sr_config(self) -> Dict[str, Any]:
        """Get SR configuration."""
        return self.SR_CONFIG.copy()


# Global config instance
config = Config()
