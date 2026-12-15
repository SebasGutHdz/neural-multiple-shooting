"""Solver, feasibility, and problem-specific diagnostics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import random

from NMS.SteeringFunctions.potential import PotentialScales
from NMS.training.objectives import relative_momentum_interface_defect
from NMS.training.transport import sinkhorn_divergence

from .metrics import empirical_w2_exact


def solver_diagnostics(steering, trajectory, *, potential_scale=1.0, dynamics_scale=1.0):
    hamiltonian = jax.vmap(
        lambda t, x, p: steering.hamiltonian_value(
            t,
            x,
            p,
            potential_scale=potential_scale,
            dynamics_scale=dynamics_scale,
        )
    )(trajectory.times, trajectory.positions, trajectory.momenta)
    mean_hamiltonian = jnp.mean(hamiltonian, axis=-1)
    relative = jnp.abs(mean_hamiltonian - mean_hamiltonian[0]) / jnp.maximum(
        jnp.abs(mean_hamiltonian[0]), 1e-6
    )
    force = jax.vmap(
        lambda x: steering.potential.grad(x, potential_scale=potential_scale)
    )(trajectory.positions)
    force_norm = jnp.linalg.norm(force, axis=-1)
    left_p, right_p = trajectory.boundary_momentum_left, trajectory.boundary_momentum_right
    left_h, right_h = (
        trajectory.boundary_hamiltonian_left,
        trajectory.boundary_hamiltonian_right,
    )
    return {
        "potential_force_p50": jnp.quantile(force_norm, 0.5),
        "potential_force_p95": jnp.quantile(force_norm, 0.95),
        "potential_force_max": jnp.max(force_norm),
        "relative_hamiltonian_drift_max": jnp.max(relative),
        "boundary_momentum_jump_rms": (
            jnp.sqrt(jnp.mean((left_p - right_p) ** 2))
            if left_p.shape[0]
            else jnp.asarray(0.0)
        ),
        "boundary_hamiltonian_jump_mean_abs": (
            jnp.mean(jnp.abs(left_h - right_h))
            if left_h.shape[0]
            else jnp.asarray(0.0)
        ),
    }


def potential_component_integrals(
    steering, trajectory, *, potential_scale=1.0
):
    """Integrate signed linear, internal, and interaction potential terms."""

    shape = trajectory.segment_positions.shape
    flat_positions = trajectory.segment_positions.reshape((-1,) + shape[2:])
    components = jax.vmap(steering.potential.components)(flat_positions)
    scales = (
        potential_scale
        if isinstance(potential_scale, PotentialScales)
        else PotentialScales(potential_scale, potential_scale, potential_scale)
    )
    integrals = []
    for component, scale in zip(components, scales, strict=True):
        mean = jnp.mean(scale * component, axis=-1).reshape(shape[:2])
        integrals.append(
            jnp.sum(jax.vmap(jnp.trapezoid)(mean, trajectory.segment_times))
        )
    return PotentialScales(*integrals)


def evaluate_obstacle_avoidance(
    steering,
    *,
    n_samples=10_000,
    n_sub_steps=None,
    online_sinkhorn_batch_size=1_024,
    sinkhorn_config=None,
    key=None,
    potential_scale=1.0,
    dynamics_scale=1.0,
):
    """Evaluate obstacle-avoidance quantities without constructing dense OT costs."""

    n_samples = int(n_samples)
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if n_sub_steps is not None and int(n_sub_steps) <= 0:
        raise ValueError("n_sub_steps must be positive")
    if int(online_sinkhorn_batch_size) <= 0:
        raise ValueError("online_sinkhorn_batch_size must be positive")

    if key is None:
        steering.key, key = random.split(steering.key)
    key_source, key_target, key_rollout = random.split(key, 3)
    source = steering.sample_mu(key_source, n_samples)
    target = steering.sample_nu(key_target, n_samples)
    trajectory = steering.rollout(
        source,
        n_sub_steps=n_sub_steps,
        potential_scale=potential_scale,
        dynamics_scale=dynamics_scale,
        key=key_rollout,
    )
    kinetic, potential, action = steering.trajectory_action(
        trajectory, potential_scale, dynamics_scale
    )
    components = potential_component_integrals(
        steering, trajectory, potential_scale=potential_scale
    )
    component_total = sum(components)
    if not bool(
        jnp.isclose(
            potential,
            component_total,
            rtol=1e-5,
            atol=1e-6,
        )
    ):
        raise RuntimeError(
            "potential component integrals do not reproduce the total potential"
        )
    if not bool(jnp.isclose(action, kinetic - component_total, rtol=1e-5, atol=1e-6)):
        raise RuntimeError("action does not match kinetic minus potential components")

    sinkhorn_config = (
        steering.train_config.sinkhorn
        if sinkhorn_config is None
        else sinkhorn_config
    )
    terminal_sinkhorn = sinkhorn_divergence(
        trajectory.x_final,
        target,
        sinkhorn_config,
        endpoint_geometry=steering.endpoint_geometry,
        online_batch_size=int(online_sinkhorn_batch_size),
        require_convergence=True,
    )
    return {
        "action": action,
        "kinetic_integral": kinetic,
        "potential_integral": potential,
        "linear_potential_integral": components.linear,
        "internal_potential_integral": components.internal,
        "interaction_potential_integral": components.interaction,
        "terminal_sinkhorn": terminal_sinkhorn,
        "relative_interface_defect": relative_momentum_interface_defect(
            trajectory
        ),
        "sinkhorn_converged": True,
        "trajectory": trajectory,
        "target_samples": target,
    }


def evaluate_steering(
    steering,
    *,
    n_samples: int = 1_024,
    key=None,
    potential_scale=1.0,
    dynamics_scale=1.0,
    problem_diagnostics=None,
):
    if key is None:
        steering.key, key = random.split(steering.key)
    key_source, key_target, key_rollout = random.split(key, 3)
    source = steering.sample_mu(key_source, n_samples)
    target = steering.sample_nu(key_target, n_samples)
    trajectory = steering.rollout(
        source,
        potential_scale=potential_scale,
        dynamics_scale=dynamics_scale,
        key=key_rollout,
    )
    w2_squared, w2 = empirical_w2_exact(
        trajectory.x_final, target, endpoint_geometry=steering.endpoint_geometry
    )
    kinetic, potential, action = steering.trajectory_action(
        trajectory, potential_scale, dynamics_scale
    )
    result = {
        "w2_squared": w2_squared,
        "w2": w2,
        "kinetic_integral": kinetic,
        "potential_integral": potential,
        "action": action,
        "relative_interface_defect": relative_momentum_interface_defect(trajectory),
        **solver_diagnostics(
            steering,
            trajectory,
            potential_scale=potential_scale,
            dynamics_scale=dynamics_scale,
        ),
    }
    if problem_diagnostics is not None:
        result.update(problem_diagnostics(trajectory.positions))
    result["trajectory"] = trajectory
    result["target_samples"] = target
    return result
