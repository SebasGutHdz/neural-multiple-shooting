"""Validated configuration objects for neural multiple shooting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive; got {value}")


@dataclass(frozen=True)
class DataConfig:
    seed: int = 0
    dim: int = 2
    control_dim: int = 2
    horizon: float = 1.0
    source: dict[str, Any] = field(default_factory=dict)
    target: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _positive("dim", self.dim)
        _positive("control_dim", self.control_dim)
        _positive("horizon", self.horizon)


@dataclass(frozen=True)
class ModelConfig:
    num_shooting_nets: int = 15
    width: int = 64
    depth: int = 3
    architecture: str = "independent"
    body_width: int | None = None
    body_depth: int | None = None
    head_width: int | None = None
    head_depth: int | None = None
    train_body_during_main: bool = True

    def __post_init__(self) -> None:
        _positive("num_shooting_nets", self.num_shooting_nets)
        _positive("width", self.width)
        _positive("depth", self.depth)
        if self.architecture not in {"independent", "multi_head"}:
            raise ValueError(f"unknown model architecture {self.architecture!r}")
        component_fields = ("body_width", "body_depth", "head_width", "head_depth")
        for name in component_fields:
            value = getattr(self, name)
            if value is not None:
                _positive(name, value)
        if self.architecture == "multi_head":
            missing = [name for name in component_fields if getattr(self, name) is None]
            if missing:
                raise ValueError(
                    "multi_head architecture requires " + ", ".join(missing)
                )


@dataclass(frozen=True)
class OptimizerConfig:
    learning_rate: float = 5e-4
    clip_norm: float = 5.0
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        _positive("learning_rate", self.learning_rate)
        _positive("clip_norm", self.clip_norm)


@dataclass(frozen=True)
class WarmupConfig:
    enabled: bool = True
    steps: int = 500
    batch_size: int = 500
    ot_epsilon: float = 0.0
    bridge_std: float = 0.0
    optimizer: OptimizerConfig = field(
        default_factory=lambda: OptimizerConfig(learning_rate=1e-3)
    )

    def __post_init__(self) -> None:
        if self.steps < 0:
            raise ValueError("warmup steps cannot be negative")
        _positive("warmup batch_size", self.batch_size)


@dataclass(frozen=True)
class SinkhornConfig:
    epsilon: float = 0.01
    max_iterations: int = 100
    terminal_weight: float = 250.0

    def __post_init__(self) -> None:
        _positive("Sinkhorn epsilon", self.epsilon)
        _positive("Sinkhorn max_iterations", self.max_iterations)
        if self.terminal_weight < 0:
            raise ValueError("terminal_weight cannot be negative")


@dataclass(frozen=True)
class SolverConfig:
    name: str = "euler"
    n_sub_steps: int = 15

    def __post_init__(self) -> None:
        if self.name not in {"euler", "rk4", "leapfrog"}:
            raise ValueError(f"unknown solver {self.name!r}")
        _positive("n_sub_steps", self.n_sub_steps)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 1_834
    total_data: int = 5_120
    batch_size: int = 1_024
    test_fraction: float = 0.2
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    sinkhorn: SinkhornConfig = field(default_factory=SinkhornConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    momentum_weight_start: float = 0.1
    momentum_weight_end: float = 10.0
    potential_continuation_fraction: float = 0.5
    dynamics_continuation_fraction: float = 0.25
    log_every: int = 100

    def __post_init__(self) -> None:
        _positive("training epochs", self.epochs)
        _positive("total_data", self.total_data)
        _positive("training batch_size", self.batch_size)
        _positive("log_every", self.log_every)
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError("test_fraction must lie in (0, 1)")
        train_count = int(self.total_data * (1.0 - self.test_fraction))
        test_count = self.total_data - train_count
        if train_count <= 0 or test_count <= 0:
            raise ValueError("total_data and test_fraction must produce nonempty splits")
        if train_count < self.batch_size:
            raise ValueError("training data must contain at least one full batch")
        for name in (
            "potential_continuation_fraction",
            "dynamics_continuation_fraction",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")


@dataclass(frozen=True)
class PotentialTermConfig:
    name: str
    coefficient: float = 1.0
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PotentialConfig:
    linear: tuple[PotentialTermConfig, ...] = ()
    internal: tuple[PotentialTermConfig, ...] = ()
    interaction: tuple[PotentialTermConfig, ...] = ()
    seed: int = 0


@dataclass(frozen=True)
class VisualizationConfig:
    snapshot_every: int = 1_000
    n_particles: int = 4_000
    n_particles_w2: int = 5_000
    n_trajectories: int = 40
    n_times: int = 4
    projection: tuple[int, int] | None = (0, 1)


@dataclass(frozen=True)
class EvaluationConfig:
    n_samples: int = 1_024
    metrics_every: int = 25
    plot_every: int = 100

    def __post_init__(self) -> None:
        _positive("evaluation n_samples", self.n_samples)
        _positive("metrics_every", self.metrics_every)
        _positive("plot_every", self.plot_every)


@dataclass(frozen=True)
class CheckpointConfig:
    directory: str = "outputs/checkpoints"
    save_every: int = 1_000
    keep: int = 3
    resume_path: str | None = None

    def __post_init__(self) -> None:
        _positive("checkpoint save_every", self.save_every)
        if self.keep < 0:
            raise ValueError("checkpoint keep cannot be negative")


@dataclass(frozen=True)
class ExperimentConfig:
    problem: str = "double_integrator_drag"
    experiment: str | None = None
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    warmup: WarmupConfig = field(default_factory=WarmupConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    potential: PotentialConfig = field(default_factory=PotentialConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
