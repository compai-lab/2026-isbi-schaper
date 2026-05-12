import yaml
import os
import argparse
from types import SimpleNamespace

import yaml
import random
import numpy as np
import torch

def parse_args():
    """Parse command line arguments for config loading."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to config file"
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Override config values, e.g. training.batch_size=16",
    )
    return parser.parse_args()


def load_config(config_path, overrides=None):
    """
    Load config from YAML file with optional command line overrides.

    Args:
        config_path (str): Path to the YAML config file
        overrides (list): Optional list of override strings in format "key.path=value"

    Returns:
        config: Nested SimpleNamespace object with configuration values
    """
    # Handle file extension if not provided
    if not config_path.endswith((".yaml", ".yml")):
        config_path = f"{config_path}.yaml"

    # Load the config file
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    else:
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # Apply overrides from command line
    if overrides:
        for override in overrides:
            if "=" not in override:
                continue
            key_path, value = override.split("=", 1)

            # Handle nested keys (e.g., "training.batch_size")
            keys = key_path.split(".")
            current = config
            for key in keys[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]

            # Try to infer the value type
            try:
                # Try as int
                value = int(value)
            except ValueError:
                try:
                    # Try as float
                    value = float(value)
                except ValueError:
                    # Handle boolean values
                    if value.lower() == "true":
                        value = True
                    elif value.lower() == "false":
                        value = False
                    # Otherwise keep as string

            # Set the value
            current[keys[-1]] = value

    # Convert to nested SimpleNamespace for dot access
    return dict_to_namespace(config)


def dict_to_namespace(d):
    """Convert a dictionary to a nested SimpleNamespace."""
    if not isinstance(d, dict):
        return d
    ns = SimpleNamespace()
    for k, v in d.items():
        setattr(ns, k, dict_to_namespace(v) if isinstance(v, dict) else v)
    return ns


def namespace_to_dict(namespace):
    """Convert a nested SimpleNamespace back to a dictionary."""
    if not isinstance(namespace, SimpleNamespace):
        return namespace
    result = {}
    for key, value in namespace.__dict__.items():
        result[key] = (
            namespace_to_dict(value) if isinstance(value, SimpleNamespace) else value
        )
    return result


def save_config(config, filepath):
    """Save config to a YAML file."""
    # Convert to dict if it's a namespace
    if isinstance(config, SimpleNamespace):
        config_dict = namespace_to_dict(config)
    else:
        config_dict = config

    # Ensure directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Save to file
    with open(filepath, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False)

    print(f"Config saved to {filepath}")

# def load_config(config_path: str):
#     """Load YAML configuration file."""
#     with open(config_path, "r") as f:
#         config = yaml.safe_load(f)
#     return config

def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)