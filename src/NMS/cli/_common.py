"""Shared CLI output and metadata helpers."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import jax
import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from NMS.problems import get_config_dir, load_config


def compose_cli_config(overrides=None):
    with initialize_config_dir(
        version_base=None, config_dir=str(get_config_dir())
    ):
        return compose(
            config_name="train",
            overrides=sys.argv[1:] if overrides is None else overrides,
        )


def _safe_path_segment(value):
    segment = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value).strip())
    return segment.strip("-") or "experiment"


def experiment_name(config):
    configured = config.get("experiment", None)
    if configured:
        return str(configured)
    problem = config.get("problem", None)
    if isinstance(problem, str):
        return problem
    if hasattr(problem, "get"):
        return str(problem.get("name", "experiment"))
    return "experiment"


def create_run_directory(root="outputs", experiment=None):
    now = datetime.now()
    directory = (
        Path(root)
        / _safe_path_segment(experiment or "experiment")
        / now.strftime("%Y-%m-%d")
        / now.strftime("%H-%M-%S-%f")
    )
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def resolve_problem_config(config):
    """Replace the CLI problem name with its repository YAML mapping."""
    resolved = load_config(str(config.problem))
    for key, value in config.items():
        if key == "model":
            model_overrides = {
                name: item for name, item in value.items() if item is not None
            }
            resolved.problem.model = OmegaConf.merge(
                resolved.problem.model, model_overrides
            )
        elif key != "problem":
            resolved[key] = value
    resolved.pop("model", None)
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
