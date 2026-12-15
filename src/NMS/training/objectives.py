"""Warmup and action-Sinkhorn objectives."""

from __future__ import annotations

import flax.nnx as nnx
import jax.numpy as jnp
import optax
from jax import random


def warmup_path_and_target(x0, displacement, key, horizon, bridge_std=0.0):
    key_time, key_noise = random.split(key)
    epsilon = 1e-3 if bridge_std > 0 else 0.0
    time = random.uniform(
        key_time, (x0.shape[0],), minval=epsilon, maxval=1.0 - epsilon
    )
    noise = random.normal(key_noise, x0.shape)
    x_t = (
        x0
        + time[:, None] * displacement
        + bridge_std * jnp.sqrt(time * (1.0 - time))[:, None] * noise
    )
    bridge = (
        -bridge_std * jnp.sqrt(time / (1.0 - time))[:, None] * noise
        if bridge_std > 0
        else jnp.zeros_like(displacement)
    )
    return x_t, (displacement + bridge) / jnp.asarray(horizon, x0.dtype), time


def momentum_warmup_loss(model, x0, displacement, key, horizon, bridge_std=0.0):
    x_t, target, time = warmup_path_and_target(
        x0, displacement, key, horizon, bridge_std
    )
    prediction = model.momentum_at(x_t, time)
    return jnp.mean(jnp.sum((prediction - target) ** 2, axis=-1))


@nnx.jit(static_argnames=("bridge_std",))
def momentum_warmup_step(model, optimizer, x0, displacement, key, horizon, bridge_std=0.0):
    """Run one compiled warmup update with a static bridge-noise scale.

    The first call for each model shape and ``bridge_std`` value includes JAX
    compilation; subsequent calls reuse the compiled update.
    """
    loss, gradients = nnx.value_and_grad(
        momentum_warmup_loss, argnums=nnx.DiffState(0, nnx.Param)
    )(model, x0, displacement, key, horizon, bridge_std)
    optimizer.update(model, gradients)
    return loss


def momentum_continuity_penalty(trajectory):
    left, right = trajectory.boundary_momentum_left, trajectory.boundary_momentum_right
    if left.shape[0] == 0:
        return jnp.asarray(0.0, dtype=trajectory.x_final.dtype)
    return 0.5 * jnp.mean(jnp.sum((left - right) ** 2, axis=-1))


def relative_momentum_interface_defect(trajectory):
    """Return the RMS interface jump relative to the RMS boundary momentum."""

    left, right = trajectory.boundary_momentum_left, trajectory.boundary_momentum_right
    if left.shape[0] == 0:
        return None
    jump_rms = jnp.sqrt(jnp.mean(jnp.sum((left - right) ** 2, axis=-1)))
    momentum_rms = jnp.sqrt(
        0.5
        * jnp.mean(jnp.sum(left**2, axis=-1) + jnp.sum(right**2, axis=-1))
    )
    return jump_rms / jnp.maximum(momentum_rms, jnp.asarray(1e-12, left.dtype))


@nnx.jit(static_argnames=("steering", "n_sub_steps"))
def action_sinkhorn_step(
    model,
    optimizer,
    source,
    target,
    terminal_weight,
    momentum_weight,
    potential_scale,
    dynamics_scale,
    *,
    steering,
    n_sub_steps,
):
    """Run one compiled continuation update for a fixed steering setup.

    ``steering`` and ``n_sub_steps`` define the compiled objective structure.
    The first call for each static setup and array shape includes compilation.
    """
    def loss_fn(trainable_model):
        return steering.objective(
            trainable_model,
            source,
            target,
            terminal_weight=terminal_weight,
            momentum_weight=momentum_weight,
            n_sub_steps=n_sub_steps,
            potential_scale=potential_scale,
            dynamics_scale=dynamics_scale,
        )

    (loss, auxiliary), gradients = nnx.value_and_grad(
        loss_fn, argnums=nnx.DiffState(0, nnx.Param), has_aux=True
    )(model)
    gradient_norm = optax.global_norm(gradients)
    optimizer.update(model, gradients)
    return loss, *auxiliary[:-1], gradient_norm
