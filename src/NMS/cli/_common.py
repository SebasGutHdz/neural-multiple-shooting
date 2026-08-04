"""Shared CLI output and metadata helpers."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
from datetime import datetime

from hydra import compose, initialize_config_dir
import jax
import numpy as np
from omegaconf import OmegaConf

from NMS.problems import get_config_dir, load_config


def compose_cli_config():
    with initialize_config_dir(
        version_base=None, config_dir=str(get_config_dir())
    ):
        return compose(config_name="train", overrides=sys.argv[1:])


def create_run_directory(root="outputs"):
    timestamp = datetime.now().strftime("%Y-%m-%d/%H-%M-%S-%f")
    directory = Path(root) / timestamp
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def resolve_problem_config(config):
    """Replace the CLI problem name with its repository YAML mapping."""
    resolved = load_config(str(config.problem))
    for key, value in config.items():
        if key != "problem":
            resolved[key] = value
    return resolved


def write_run_metadata(directory, config):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "resolved_config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    packages = {}
    for package in ("jax", "flax", "optax", "ott-jax", "hydra-core", "POT"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    metadata = {
        "packages": packages,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
    }
    (directory / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if hasattr(value, "shape"):
        array = np.asarray(value)
        return float(array) if array.ndim == 0 else array.tolist()
    return value
