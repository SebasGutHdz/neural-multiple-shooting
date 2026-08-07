"""Solver, feasibility, and problem-specific diagnostics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import random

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
