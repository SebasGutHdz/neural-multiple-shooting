"""Problem construction from Hydra/OmegaConf mappings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
from jax import random
from omegaconf import DictConfig, OmegaConf

from NMS.config import (
    ModelConfig,
    OptimizerConfig,
    PotentialConfig,
    PotentialTermConfig,
    SinkhornConfig,
    SolverConfig,
    TrainConfig,
    WarmupConfig,
)
from NMS.SteeringFunctions.controls import (
    AccelerationControl,
    AsinhControl,
    IdentityControl,
    ScalarControl,
    UnicycleControl,
)
from NMS.SteeringFunctions.drifts import AsinhDrift, DoubleIntegratorDrag, ZeroDrift
from NMS.SteeringFunctions.endpoint_geometry import (
    EuclideanEndpointGeometry,
    UnicycleEndpointGeometry,
)
from NMS.SteeringFunctions.metrics import IdentityMetric, StateDependentScalarMetric
from NMS.SteeringFunctions.nonlinear_density_steering import NonlinearDensitySteering
from NMS.SteeringFunctions.potential import Potential
from NMS.SteeringFunctions.two_unicycle import (
    TwoUnicycleControl,
    TwoUnicycleControlMetric,
    TwoUnicycleEndpointGeometry,
    sample_two_unicycle_product_disk,
)

PROBLEM_NAMES = (
    "asinh",
    "coulomb_roots",
    "double_integrator_drag",
    "fixed_center_three_body",
    "gmm",
    "gmm_gaussian_obstacle",
    "stunnel_congestion",
    "unicycle",
    "two_unicycle",
    "vneck_entropy",
)


@dataclass(frozen=True)
class ProblemDefinition:
    name: str
    sample_mu: Any
    sample_nu: Any
    dim: int
    control_dim: int
    horizon: float
    f: Any
    G: Any
    R: Any
    endpoint_geometry: Any
    potential: Potential
    diagnostics: Any
    projection: tuple[int, int] | None


def _plain(config):
    if isinstance(config, DictConfig):
        return OmegaConf.to_container(config, resolve=True)
    return dict(config)


def _sampler(spec: Mapping[str, Any], dim: int):
    kind = spec.get("kind", "gaussian")
    if kind == "gaussian":
        mean = jnp.asarray(spec["mean"], dtype=jnp.float32)
        std = jnp.asarray(spec.get("std", 1.0), dtype=jnp.float32)
        sample_noise = float(spec.get("sample_noise", 0.0))

        def sample(key, n):
            key_main, key_extra = random.split(key)
            value = mean + std * random.normal(key_main, (n, dim))
            return value + sample_noise * random.normal(key_extra, (n, dim))

        return sample
    if kind == "gmm":
        centers = jnp.asarray(spec["centers"], dtype=jnp.float32)
        weights = jnp.asarray(spec.get("weights", [1.0 / len(centers)] * len(centers)))
        std = float(spec.get("std", 1.0))

        def sample(key, n):
            key_mode, key_noise = random.split(key)
            indices = random.categorical(key_mode, jnp.log(weights), shape=(n,))
            return centers[indices] + std * random.normal(key_noise, (n, dim))

        return sample
    if kind == "two_unicycle_product_disk":
        if dim != 6:
            raise ValueError("two-unicycle product disks require dim=6")
        centers = spec["centers"]
        radius_xy = float(spec.get("radius_xy", 0.4))
        theta_half_width = float(spec.get("theta_half_width", 0.12))

        def sample(key, n):
            return sample_two_unicycle_product_disk(
                key,
                n,
                centers=centers,
                radius_xy=radius_xy,
                theta_half_width=theta_half_width,
            )

        return sample
    if kind == "uniform_ball_mixture":
        centers = jnp.asarray(spec["centers"], dtype=jnp.float32)
        if centers.ndim != 2 or centers.shape[0] == 0 or centers.shape[1] != dim:
            raise ValueError(
                f"uniform-ball centers must have shape (components, {dim}); "
                f"got {centers.shape}"
            )
        radius = float(spec["radius"])
        if radius <= 0.0:
            raise ValueError("uniform-ball radius must be positive")
        weights = jnp.asarray(
            spec.get("weights", [1.0 / len(centers)] * len(centers)),
            dtype=jnp.float32,
        )
        if weights.shape != (centers.shape[0],):
            raise ValueError("uniform-ball weights must match the number of centers")
        if bool(jnp.any(weights < 0.0)) or float(jnp.sum(weights)) <= 0.0:
            raise ValueError("uniform-ball weights must be nonnegative with positive sum")
        weights = weights / jnp.sum(weights)

        def sample(key, n):
            key_mode, key_direction, key_radius = random.split(key, 3)
            indices = random.categorical(key_mode, jnp.log(weights), shape=(n,))
            direction = random.normal(key_direction, (n, dim))
            norm = jnp.linalg.norm(direction, axis=-1, keepdims=True)
            direction = direction / jnp.maximum(
                norm, jnp.finfo(direction.dtype).tiny
            )
            radial = radius * random.uniform(key_radius, (n,)) ** (1.0 / dim)
            return centers[indices] + radial[:, None] * direction

        return sample
    raise ValueError(f"unknown endpoint distribution {kind!r}")


def _dynamics(config, dim, control_dim):
    drift = config.get("drift", {"name": "zero"})
    control = config.get("control", {"name": "identity"})
    metric = config.get("metric", {"name": "identity"})
    drift_name, drift_kwargs = drift["name"], drift.get("kwargs", {})
    control_name, control_kwargs = control["name"], control.get("kwargs", {})
    metric_name, metric_kwargs = metric["name"], metric.get("kwargs", {})
    drifts = {
        "zero": lambda: ZeroDrift(dim),
        "asinh": lambda: AsinhDrift(**drift_kwargs),
        "double_integrator_drag": lambda: DoubleIntegratorDrag(**drift_kwargs),
    }
    controls = {
        "identity": lambda: IdentityControl(dim, control_dim),
        "asinh": AsinhControl,
        "acceleration": lambda: AccelerationControl(**control_kwargs),
        "scalar": ScalarControl,
        "unicycle": UnicycleControl,
        "two_unicycle": TwoUnicycleControl,
    }
    metrics = {
        "identity": lambda: IdentityMetric(control_dim),
        "state_dependent_scalar": StateDependentScalarMetric,
        "two_unicycle": lambda: TwoUnicycleControlMetric(**metric_kwargs),
    }
    try:
        return drifts[drift_name](), controls[control_name](), metrics[metric_name]()
    except KeyError as error:
        raise ValueError(f"unknown dynamics component {error.args[0]!r}") from error


def _endpoint_geometry(config):
    name = config.get("name", "squared_euclidean")
    geometries = {
        "squared_euclidean": EuclideanEndpointGeometry,
        "unicycle_s1_r2": UnicycleEndpointGeometry,
        "two_unicycle_s1_r2": TwoUnicycleEndpointGeometry,
    }
    try:
        return geometries[name]()
    except KeyError as error:
        raise ValueError(f"unknown endpoint geometry {name!r}") from error


def _potential(config):
    def terms(group):
        return tuple(
            PotentialTermConfig(
                name=entry["name"],
                coefficient=entry.get("coefficient", 1.0),
                kwargs=dict(entry.get("kwargs", {})),
            )
            for entry in config.get(group, [])
        )

    return Potential.from_config(
        PotentialConfig(
            linear=terms("linear"),
            internal=terms("internal"),
            interaction=terms("interaction"),
            seed=int(config.get("seed", 0)),
        )
    )


def _diagnostic_function(name, config):
    if name == "stunnel_congestion":
        def diagnostics(states):
            d1 = 20.0 * (states[..., 0] - 5.0) ** 2 + (states[..., 1] - 6.0) ** 2
            d2 = 20.0 * (states[..., 0] + 5.0) ** 2 + (states[..., 1] + 6.0) ** 2
            return {"obstacle_clearance_margin": jnp.min(jnp.sqrt(jnp.minimum(d1, d2)) - jnp.sqrt(90.0))}
        return diagnostics
    if name == "vneck_entropy":
        return lambda states: {"vneck_margin": jnp.min(2.0 * states[..., 0] ** 2 - states[..., 1] ** 2 + 0.36)}
    if name == "gmm":
        centers = jnp.asarray(config["potential"]["linear"][0]["kwargs"]["centers"])
        radius = float(config["potential"]["linear"][0]["kwargs"].get("radius", 1.5))
        return lambda states: {"obstacle_clearance_margin": jnp.min(jnp.linalg.norm(states[..., None, :] - centers, axis=-1) - radius)}
    if name == "gmm_gaussian_obstacle":
        centers = jnp.asarray(config["potential"]["linear"][0]["kwargs"]["centers"])
        radius = float(config["diagnostics"]["obstacle_clearance_radius"])
        return lambda states: {"obstacle_clearance_margin": jnp.min(jnp.linalg.norm(states[..., None, :] - centers, axis=-1) - radius)}
    if name == "coulomb_roots":
        def diagnostics(states):
            particles = states.reshape(states.shape[:-1] + (6, 2))
            distances = [
                jnp.linalg.norm(particles[..., i, :] - particles[..., j, :], axis=-1)
                for i in range(6) for j in range(i + 1, 6)
            ]
            return {"minimum_pair_distance": jnp.min(jnp.stack(distances, axis=-1))}
        return diagnostics
    if name == "two_unicycle":
        def diagnostics(states):
            distance = jnp.linalg.norm(states[..., 1:3] - states[..., 4:6], axis=-1)
            return {
                "minimum_pair_distance": jnp.min(distance),
                "mean_pair_distance": jnp.mean(distance),
            }
        return diagnostics
    if name == "fixed_center_three_body":
        def diagnostics(states):
            particles = states.reshape(states.shape[:-1] + (2, 2))
            return {
                "minimum_center_distance": jnp.min(jnp.linalg.norm(particles, axis=-1)),
                "minimum_pair_distance": jnp.min(jnp.linalg.norm(particles[..., 0, :] - particles[..., 1, :], axis=-1)),
            }
        return diagnostics
    return lambda states: {}


def build_problem(config) -> ProblemDefinition:
    config = _plain(config)
    name = config["name"]
    if name not in PROBLEM_NAMES:
        raise ValueError(f"unknown problem {name!r}")
    dim, control_dim = int(config["dim"]), int(config["control_dim"])
    f, G, R = _dynamics(config.get("dynamics", {}), dim, control_dim)
    projection = config.get("projection", [0, 1])
    projection = None if projection is None else tuple(projection)
    return ProblemDefinition(
        name,
        _sampler(config["source"], dim),
        _sampler(config["target"], dim),
        dim,
        control_dim,
        float(config.get("horizon", 1.0)),
        f,
        G,
        R,
        _endpoint_geometry(config.get("endpoint_geometry", {})),
        _potential(config.get("potential", {})),
        _diagnostic_function(name, config),
        projection,
    )


def _optimizer_config(config):
    return OptimizerConfig(**dict(config))


def build_steering(config) -> NonlinearDensitySteering:
    config = _plain(config)
    problem = build_problem(config["problem"])
    warmup_data = dict(config["warmup"])
    warmup_data["optimizer"] = _optimizer_config(warmup_data["optimizer"])
    train_data = dict(config["train"])
    train_data["optimizer"] = _optimizer_config(train_data["optimizer"])
    train_data["sinkhorn"] = SinkhornConfig(**dict(train_data["sinkhorn"]))
    train_data["solver"] = SolverConfig(**dict(train_data["solver"]))
    steering = NonlinearDensitySteering(
        problem.sample_mu,
        problem.sample_nu,
        problem.potential,
        dim=problem.dim,
        control_dim=problem.control_dim,
        horizon=problem.horizon,
        f=problem.f,
        G=problem.G,
        R=problem.R,
        endpoint_geometry=problem.endpoint_geometry,
        model_config=ModelConfig(**dict(config["problem"]["model"])),
        warmup_config=WarmupConfig(**warmup_data),
        train_config=TrainConfig(**train_data),
        solver=train_data["solver"],
        seed=int(config.get("seed", 0)),
        projection=problem.projection,
    )
    steering.problem_name = problem.name
    steering.problem_diagnostics = problem.diagnostics
    return steering


def get_config_dir(config_dir=None) -> Path:
    if config_dir is not None:
        candidate = Path(config_dir)
        if not candidate.is_dir():
            raise FileNotFoundError(f"configuration directory does not exist: {candidate}")
        return candidate
    candidates = (
        Path(__file__).resolve().parents[3] / "configs",
        Path(__file__).resolve().parents[1] / "repository_configs",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("could not locate packaged or repository configurations")


def load_config(problem: str = "double_integrator_drag", config_dir=None):
    if problem not in PROBLEM_NAMES:
        raise ValueError(f"unknown problem {problem!r}")
    config_dir = get_config_dir(config_dir)
    root = OmegaConf.load(config_dir / "train.yaml")
    root.pop("defaults", None)
    root.problem = OmegaConf.load(config_dir / "problems" / f"{problem}.yaml")
    return root


def load_problem(problem: str = "double_integrator_drag", config_dir=None):
    return build_steering(load_config(problem, config_dir))
