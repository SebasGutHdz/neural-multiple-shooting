"""General nonlinear Hamiltonian density steering with multiple shooting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from flax import serialization
from jax import random

from NMS.config import ModelConfig, SolverConfig, TrainConfig, WarmupConfig
from NMS.models import SegmentedMomentumMLP
from NMS.ODEs_solver import LeapfrogSolver, PhaseState, build_solver

from .controls import IdentityControl
from .drifts import ZeroDrift
from .endpoint_geometry import EuclideanEndpointGeometry
from .metrics import IdentityMetric
from .potential import Potential


class Trajectory(NamedTuple):
    times: jnp.ndarray
    segment_times: jnp.ndarray
    positions: jnp.ndarray
    momenta: jnp.ndarray
    segment_positions: jnp.ndarray
    segment_momenta: jnp.ndarray
    boundary_momentum_left: jnp.ndarray
    boundary_momentum_right: jnp.ndarray
    boundary_hamiltonian_left: jnp.ndarray
    boundary_hamiltonian_right: jnp.ndarray
    x_final: jnp.ndarray
    x_initial: jnp.ndarray


def _validate_reset_mask(reset_mask, num_segments):
    if reset_mask is None:
        return (True,) * num_segments
    if isinstance(reset_mask, jax.Array):
        # Traced masks let one compiled rollout serve every mask; entry 0 is ignored.
        if reset_mask.shape != (num_segments,):
            raise ValueError(
                f"reset_mask must have shape ({num_segments},), got {reset_mask.shape}"
            )
        return reset_mask
    mask = tuple(bool(value) for value in reset_mask)
    if len(mask) != num_segments:
        raise ValueError(f"reset_mask must have length {num_segments}, got {len(mask)}")
    if not mask[0]:
        raise ValueError("reset_mask[0] must be True: segment 0 needs its initial momentum")
    return mask


class NonlinearDensitySteering:
    """Train and evaluate momentum shooting for controlled nonlinear dynamics."""

    def __init__(
        self,
        sample_mu,
        sample_nu,
        potential: Potential,
        *,
        dim: int,
        control_dim: int,
        horizon: float = 1.0,
        R=None,
        f=None,
        G=None,
        endpoint_geometry=None,
        model_config: ModelConfig | None = None,
        warmup_config: WarmupConfig | None = None,
        train_config: TrainConfig | None = None,
        solver: str | SolverConfig = "euler",
        seed: int = 0,
        projection: tuple[int, int] | None = (0, 1),
    ):
        self.sample_mu, self.sample_nu = sample_mu, sample_nu
        self.potential = potential
        self.dim, self.control_dim = int(dim), int(control_dim)
        self.horizon = float(horizon)
        if self.dim < 1 or self.control_dim < 1 or self.horizon <= 0:
            raise ValueError("dimensions and horizon must be positive")
        self.f = ZeroDrift(self.dim) if f is None else f
        self.G = IdentityControl(self.dim, self.control_dim) if G is None else G
        self.R = IdentityMetric(self.control_dim) if R is None else R
        self.endpoint_geometry = (
            EuclideanEndpointGeometry() if endpoint_geometry is None else endpoint_geometry
        )
        self.model_config = model_config or ModelConfig()
        self.warmup_config = warmup_config or WarmupConfig()
        self.train_config = train_config or TrainConfig()
        solver_name = getattr(solver, "name", solver)
        self.solver = build_solver(solver_name)
        self.seed = int(seed)
        self.key = random.PRNGKey(self.seed)
        self.projection = self._validate_projection(projection)
        self.key, model_key = random.split(self.key)
        self.model = SegmentedMomentumMLP(
            self.dim,
            self.model_config.width,
            self.model_config.depth,
            self.model_config.num_shooting_nets,
            rngs=nnx.Rngs(model_key),
        )
        self.warmup_history: list[float] = []
        self.history: dict[str, list[float]] = {
            name: []
            for name in (
                "loss",
                "kinetic_integral",
                "potential_integral",
                "action",
                "terminal_sinkhorn",
                "terminal_penalty",
                "momentum_continuity",
                "momentum_penalty",
                "grad_norm",
                "potential_scale",
                "potential_linear_scale",
                "potential_internal_scale",
                "potential_interaction_scale",
                "dynamics_scale",
                "momentum_weight",
            )
        }
        self._validate_contracts()
        if isinstance(self.solver, LeapfrogSolver):
            self.solver.validate(self)

    @property
    def is_separable(self) -> bool:
        return bool(
            getattr(self.f, "is_zero", False)
            and getattr(self.G, "is_constant", False)
            and getattr(self.R, "is_constant", False)
        )

    def _validate_projection(self, projection):
        if projection is None:
            return None
        projection = tuple(int(i) for i in projection)
        if len(projection) != 2 or projection[0] == projection[1]:
            raise ValueError("projection must contain two distinct indices")
        if any(i < 0 or i >= self.dim for i in projection):
            raise ValueError(f"projection {projection} is invalid for dim={self.dim}")
        return projection

    def _validate_particles(self, x, name="particles"):
        x = jnp.asarray(x)
        if x.ndim != 2 or x.shape[-1] != self.dim:
            raise ValueError(f"{name} must have shape (batch, {self.dim}); got {x.shape}")
        return x

    @staticmethod
    def _broadcast_matrix(value, expected, name):
        value = jnp.asarray(value)
        if value.shape == expected[-2:]:
            value = jnp.broadcast_to(value, expected)
        if value.shape != expected:
            raise ValueError(f"{name} returned {value.shape}; expected {expected}")
        return value

    def _validate_contracts(self):
        self.key, key_mu, key_nu = random.split(self.key, 3)
        x, y = self.sample_mu(key_mu, 2), self.sample_nu(key_nu, 2)
        self._validate_particles(x, "sample_mu output")
        self._validate_particles(y, "sample_nu output")
        self.drift(0.0, x)
        self.G_matrix(0.0, x)
        self.R_matrix(0.0, x)
        endpoint_cost = jnp.asarray(self.endpoint_geometry.cost_matrix(x, y))
        endpoint_displacement = jnp.asarray(
            self.endpoint_geometry.pairwise_displacement(x, y)
        )
        if endpoint_cost.shape != (2, 2):
            raise ValueError("endpoint cost matrix must have shape (source, target)")
        if endpoint_displacement.shape != (2, 2, self.dim):
            raise ValueError(
                "endpoint pairwise displacement must have shape (source, target, dim)"
            )
        values, gradients = self.potential(x), self.potential.grad(x)
        if values.shape != x.shape[:-1] or gradients.shape != x.shape:
            raise ValueError("potential value/gradient does not preserve the particle batch")

    def drift(self, t, x):
        value = jnp.asarray(self.f(t, x))
        if value.shape != jnp.asarray(x).shape:
            raise ValueError("f(t, x) must preserve the particle shape")
        return value

    def G_matrix(self, t, x):
        x = jnp.asarray(x)
        expected = x.shape[:-1] + (self.dim, self.control_dim)
        return self._broadcast_matrix(self.G(t, x), expected, "G(t, x)")

    def R_matrix(self, t, x):
        x = jnp.asarray(x)
        expected = x.shape[:-1] + (self.control_dim, self.control_dim)
        return self._broadcast_matrix(self.R(t, x), expected, "R(t, x)")

    def optimal_control(self, t, x, p):
        """Recover u = R^-1 G^T p in the configured control ordering."""
        x, p = jnp.asarray(x), jnp.asarray(p)
        projected = jnp.einsum("...ji,...j->...i", self.G_matrix(t, x), p)
        return jnp.linalg.solve(self.R_matrix(t, x), projected)

    def controlled_metric(self, t, x):
        G = self.G_matrix(t, x)
        return G @ jnp.linalg.solve(self.R_matrix(t, x), jnp.swapaxes(G, -1, -2))

    def continued_metric(self, t, x, dynamics_scale=1.0):
        metric = self.controlled_metric(t, x)
        identity = jnp.broadcast_to(jnp.eye(self.dim, dtype=metric.dtype), metric.shape)
        scale = jnp.asarray(dynamics_scale, dtype=metric.dtype)
        return (1.0 - scale) * identity + scale * metric

    def drift_jacobian(self, t, x):
        x = jnp.asarray(x)
        if hasattr(self.f, "differential"):
            expected = x.shape[:-1] + (self.dim, self.dim)
            return self._broadcast_matrix(self.f.differential(t, x), expected, "f differential")
        return jax.vmap(jax.jacfwd(lambda particle: self.f(t, particle)))(x)

    def metric_energy_gradient(self, t, x, p, dynamics_scale=1.0):
        def energy(one_x, one_p):
            metric = self.continued_metric(t, one_x, dynamics_scale)
            return 0.5 * jnp.einsum("i,ij,j->", one_p, metric, one_p)

        return jax.vmap(jax.grad(energy, argnums=0))(x, p)

    def rhs(self, t, state, potential_scale=1.0, dynamics_scale=1.0, key=None):
        x, p = state
        scale = jnp.asarray(dynamics_scale, dtype=jnp.asarray(x).dtype)
        metric = self.continued_metric(t, x, scale)
        x_dot = scale * self.drift(t, x) + jnp.einsum("...ij,...j->...i", metric, p)
        drift_adjoint = scale * jnp.einsum("bij,bi->bj", self.drift_jacobian(t, x), p)
        p_dot = (
            -drift_adjoint
            - self.metric_energy_gradient(t, x, p, scale)
            - self.potential.grad(x, key=key, potential_scale=potential_scale)
        )
        return x_dot, p_dot

    def separable_velocity(
        self, t, p, potential_scale=1.0, dynamics_scale=1.0, key=None
    ):
        del potential_scale, key
        dummy = jnp.zeros_like(p)
        return jnp.einsum(
            "...ij,...j->...i",
            self.continued_metric(t, dummy, dynamics_scale),
            p,
        )

    def separable_force(self, t, x, potential_scale=1.0, dynamics_scale=1.0, key=None):
        del t, dynamics_scale
        return -self.potential.grad(x, key=key, potential_scale=potential_scale)

    def hamiltonian_value(
        self, t, x, p, potential_scale=1.0, dynamics_scale=1.0, key=None
    ):
        scale = jnp.asarray(dynamics_scale, dtype=jnp.asarray(x).dtype)
        metric = self.continued_metric(t, x, scale)
        kinetic = 0.5 * jnp.einsum("...i,...ij,...j->...", p, metric, p)
        return (
            scale * jnp.sum(p * self.drift(t, x), axis=-1)
            + kinetic
            + self.potential(x, key=key, potential_scale=potential_scale)
        )

    def _evolve_segment(self, state, t0, n_steps, h, **kwargs):
        def body(carry, _):
            phase, t = carry
            phase = self.solver.step(self.rhs, phase, t, h, **kwargs)
            return (phase, t + h), phase

        (final, _), history = jax.lax.scan(
            body, (state, jnp.asarray(t0, dtype=state.position.dtype)), None, length=n_steps
        )
        return final, history

    def rollout(
        self,
        x0,
        *,
        model=None,
        n_sub_steps: int | None = None,
        potential_scale=1.0,
        dynamics_scale=1.0,
        key=None,
        reset_mask=None,
    ) -> Trajectory:
        """Roll out the segmented Hamiltonian system.

        ``reset_mask`` selects which shooting interfaces reinitialize momentum. Entry ``k``
        is True when the momentum network of segment ``k`` is used at ``t_k``; when False,
        the incoming momentum continues unchanged, so the interface defect is zero there.
        ``None`` resets at every interface. Entry 0 must be True (the initial momentum).
        A boolean ``jax.Array`` of shape ``(K,)`` is also accepted (entry 0 ignored), so a
        single jitted rollout can evaluate many masks.
        The replay of a trained model without interior resets is ``(True, False, ..., False)``.
        """
        x0 = self._validate_particles(x0, "x0")
        model = self.model if model is None else model
        n_sub_steps = self.train_config.solver.n_sub_steps if n_sub_steps is None else int(n_sub_steps)
        if n_sub_steps < 1:
            raise ValueError("n_sub_steps must be positive")
        key = self.key if key is None else key
        num_segments = int(model.num_segments)
        reset_mask = _validate_reset_mask(reset_mask, num_segments)
        segment_dt = self.horizon / num_segments
        h = segment_dt / n_sub_steps
        x_current = x0
        segments_x, segments_p = [], []
        left_p, right_p, left_h, right_h = [], [], [], []
        p_start = model.momentum_for_segment(x_current, 0)
        for segment in range(num_segments):
            t_start = segment * segment_dt
            final, history = self._evolve_segment(
                PhaseState(x_current, p_start),
                t_start,
                n_sub_steps,
                h,
                potential_scale=potential_scale,
                dynamics_scale=dynamics_scale,
                key=random.fold_in(key, segment),
            )
            segment_x = jnp.concatenate([x_current[None], history.position], axis=0)
            segment_p = jnp.concatenate([p_start[None], history.momentum], axis=0)
            segments_x.append(segment_x)
            segments_p.append(segment_p)
            if segment < num_segments - 1:
                if isinstance(reset_mask, tuple):
                    p_right = (
                        model.momentum_for_segment(final.position, segment + 1)
                        if reset_mask[segment + 1]
                        else final.momentum
                    )
                else:
                    p_right = jnp.where(
                        reset_mask[segment + 1],
                        model.momentum_for_segment(final.position, segment + 1),
                        final.momentum,
                    )
                boundary_t = (segment + 1) * segment_dt
                left_p.append(final.momentum)
                right_p.append(p_right)
                left_h.append(
                    self.hamiltonian_value(
                        boundary_t,
                        final.position,
                        final.momentum,
                        potential_scale,
                        dynamics_scale,
                        random.fold_in(key, segment),
                    )
                )
                right_h.append(
                    self.hamiltonian_value(
                        boundary_t,
                        final.position,
                        p_right,
                        potential_scale,
                        dynamics_scale,
                        random.fold_in(key, segment),
                    )
                )
                p_start = p_right
            x_current = final.position
        segment_positions, segment_momenta = jnp.stack(segments_x), jnp.stack(segments_p)
        positions = jnp.concatenate(
            [segment_positions[0, :1], segment_positions[:, 1:].reshape((-1,) + x0.shape)], axis=0
        )
        momenta = jnp.concatenate(
            [segment_momenta[0, :1], segment_momenta[:, 1:].reshape((-1,) + x0.shape)], axis=0
        )
        empty_momentum = jnp.zeros((0,) + x0.shape, dtype=x0.dtype)
        empty_energy = jnp.zeros((0, x0.shape[0]), dtype=x0.dtype)
        segment_times = jnp.stack(
            [
                jnp.linspace(i * segment_dt, (i + 1) * segment_dt, n_sub_steps + 1)
                for i in range(num_segments)
            ]
        )
        return Trajectory(
            jnp.linspace(0.0, self.horizon, num_segments * n_sub_steps + 1),
            segment_times,
            positions,
            momenta,
            segment_positions,
            segment_momenta,
            jnp.stack(left_p) if left_p else empty_momentum,
            jnp.stack(right_p) if right_p else empty_momentum,
            jnp.stack(left_h) if left_h else empty_energy,
            jnp.stack(right_h) if right_h else empty_energy,
            positions[-1],
            x0,
        )

    def trajectory_action(self, trajectory: Trajectory, potential_scale=1.0, dynamics_scale=1.0):
        def frame(t, x, p):
            metric = self.continued_metric(t, x, dynamics_scale)
            kinetic = jnp.mean(0.5 * jnp.einsum("bi,bij,bj->b", p, metric, p))
            potential = jnp.mean(self.potential(x, potential_scale=potential_scale))
            return kinetic, potential

        segment_count, local_count = trajectory.segment_positions.shape[:2]
        flat_times = trajectory.segment_times.reshape(-1)
        flat_positions = trajectory.segment_positions.reshape(
            (segment_count * local_count,) + trajectory.segment_positions.shape[2:]
        )
        flat_momenta = trajectory.segment_momenta.reshape(
            (segment_count * local_count,) + trajectory.segment_momenta.shape[2:]
        )
        kinetic, potential = jax.vmap(frame)(flat_times, flat_positions, flat_momenta)
        kinetic = kinetic.reshape(segment_count, local_count)
        potential = potential.reshape(segment_count, local_count)
        kinetic_integral = jnp.sum(
            jax.vmap(jnp.trapezoid)(kinetic, trajectory.segment_times)
        )
        potential_integral = jnp.sum(
            jax.vmap(jnp.trapezoid)(potential, trajectory.segment_times)
        )
        return kinetic_integral, potential_integral, kinetic_integral - potential_integral

    def objective(
        self,
        model,
        source,
        target,
        *,
        terminal_weight,
        momentum_weight,
        n_sub_steps,
        potential_scale=1.0,
        dynamics_scale=1.0,
    ):
        from NMS.training.objectives import momentum_continuity_penalty
        from NMS.training.transport import sinkhorn_divergence

        trajectory = self.rollout(
            source,
            model=model,
            n_sub_steps=n_sub_steps,
            potential_scale=potential_scale,
            dynamics_scale=dynamics_scale,
        )
        kinetic, potential, action = self.trajectory_action(
            trajectory, potential_scale, dynamics_scale
        )
        terminal = sinkhorn_divergence(
            trajectory.x_final,
            target,
            self.train_config.sinkhorn,
            endpoint_geometry=self.endpoint_geometry,
        )
        continuity = momentum_continuity_penalty(trajectory)
        terminal_penalty = terminal_weight * terminal
        momentum_penalty = momentum_weight * continuity
        loss = action + terminal_penalty + momentum_penalty
        return loss, (
            kinetic,
            potential,
            action,
            terminal,
            terminal_penalty,
            continuity,
            momentum_penalty,
            trajectory.x_final,
        )

    def warm_start(self):
        from NMS.training.trainer import warm_start

        return warm_start(self)

    def fit(
        self,
        *,
        output_dir=None,
        evaluation_config=None,
        checkpoint_config=None,
    ):
        from NMS.training.trainer import fit

        return fit(
            self,
            output_dir=output_dir,
            evaluation_config=evaluation_config,
            checkpoint_config=checkpoint_config,
        )

    def evaluate(self, n_samples: int = 1_024, *, key=None):
        from NMS.evaluation.diagnostics import evaluate_steering

        return evaluate_steering(
            self,
            n_samples=n_samples,
            key=key,
            problem_diagnostics=getattr(self, "problem_diagnostics", None),
        )

    def _checkpoint_metadata(self):
        return {
            "format_version": 1,
            "dim": self.dim,
            "control_dim": self.control_dim,
            "horizon": self.horizon,
            "solver": self.solver.name,
            "endpoint_geometry": self.endpoint_geometry.name,
            "model": {
                "num_shooting_nets": self.model_config.num_shooting_nets,
                "width": self.model_config.width,
                "depth": self.model_config.depth,
            },
        }

    def save_checkpoint(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        parameter_state = nnx.state(self.model, nnx.Param)
        (path / "params.msgpack").write_bytes(
            serialization.to_bytes(nnx.to_pure_dict(parameter_state))
        )
        metadata = self._checkpoint_metadata() | {
            "warmup_history": self.warmup_history,
            "history": self.history,
        }
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return path

    def load_checkpoint(self, path):
        path = Path(path)
        metadata = json.loads((path / "metadata.json").read_text())
        expected = self._checkpoint_metadata()
        checkpoint_geometry = metadata.get("endpoint_geometry", "squared_euclidean")
        actual = metadata | {"endpoint_geometry": checkpoint_geometry}
        mismatches = {
            key: (expected[key], actual.get(key))
            for key in expected
            if expected[key] != actual.get(key)
        }
        if mismatches:
            raise ValueError(f"incompatible checkpoint: {mismatches}")
        template = nnx.state(self.model, nnx.Param)
        restored = serialization.from_bytes(
            nnx.to_pure_dict(template), (path / "params.msgpack").read_bytes()
        )
        nnx.replace_by_pure_dict(template, restored)
        nnx.update(self.model, template)
        self.warmup_history = list(metadata.get("warmup_history", []))
        self.history = {key: list(value) for key, value in metadata.get("history", {}).items()}
        return path
