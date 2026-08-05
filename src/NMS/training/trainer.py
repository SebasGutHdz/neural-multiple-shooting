"""Reference warmup and continuation training loops."""

from __future__ import annotations

import flax.nnx as nnx
import jax.numpy as jnp
from jax import random
import numpy as np
import optax
from tqdm.auto import tqdm

from .objectives import action_sinkhorn_step, momentum_warmup_step
from .transport import ot_barycentric_targets


def _optimizer(model, config, steps):
    schedule = optax.cosine_decay_schedule(
        config.learning_rate, max(1, int(0.8 * steps)), alpha=0.1
    )
    transform = optax.chain(
        optax.clip_by_global_norm(config.clip_norm),
        optax.adamw(schedule, weight_decay=config.weight_decay),
    )
    return nnx.Optimizer(model, transform, wrt=nnx.Param)


def warm_start(steering):
    config = steering.warmup_config
    if not config.enabled or config.steps == 0:
        return steering.warmup_history
    optimizer = _optimizer(steering.model, config.optimizer, config.steps)
    for _ in tqdm(range(config.steps), desc="momentum OT warmup"):
        steering.key, key_source, key_target, key_step = random.split(steering.key, 4)
        source = steering.sample_mu(key_source, config.batch_size)
        target = steering.sample_nu(key_target, config.batch_size)
        _, displacement = ot_barycentric_targets(source, target, config.ot_epsilon)
        loss = momentum_warmup_step(
            steering.model,
            optimizer,
            jnp.asarray(source),
            displacement,
            key_step,
            steering.horizon,
            bridge_std=config.bridge_std,
        )
        steering.warmup_history.append(float(loss))
    return steering.warmup_history


def fit(steering, *, full: bool = True):
    config = steering.train_config
    steps = config.steps if full else config.pilot_steps
    optimizer = _optimizer(steering.model, config.optimizer, steps)
    potential_steps = max(1, int(steps * config.potential_continuation_fraction))
    dynamics_steps = max(1, int(steps * config.dynamics_continuation_fraction))
    potential_schedule = optax.linear_schedule(0.0, 1.0, potential_steps)
    dynamics_schedule = optax.linear_schedule(0.0, 1.0, dynamics_steps)
    momentum_schedule = optax.linear_schedule(
        config.momentum_weight_start,
        config.momentum_weight_end,
        max(potential_steps, dynamics_steps),
    )
    names = (
        "loss",
        "kinetic_integral",
        "potential_integral",
        "action",
        "terminal_sinkhorn",
        "terminal_penalty",
        "momentum_continuity",
        "momentum_penalty",
        "grad_norm",
    )
    progress = tqdm(range(steps), desc=f"{steering.solver.name} continuation training")
    for step in progress:
        steering.key, key_source, key_target = random.split(steering.key, 3)
        source = steering.sample_mu(key_source, config.batch_size)
        target = steering.sample_nu(key_target, config.batch_size)
        potential_scale = potential_schedule(step)
        dynamics_scale = dynamics_schedule(step)
        momentum_weight = momentum_schedule(step)
        outputs = action_sinkhorn_step(
            steering.model,
            optimizer,
            source,
            target,
            config.sinkhorn.terminal_weight,
            momentum_weight,
            potential_scale,
            dynamics_scale,
            steering=steering,
            n_sub_steps=config.solver.n_sub_steps,
        )
        values = {name: float(value) for name, value in zip(names, outputs, strict=True)}
        values |= {
            "potential_scale": float(potential_scale),
            "dynamics_scale": float(dynamics_scale),
            "momentum_weight": float(momentum_weight),
        }
        if not all(np.isfinite(value) for value in values.values()):
            raise FloatingPointError(f"non-finite diagnostic at step {step}: {values}")
        for name, value in values.items():
            steering.history[name].append(value)
        if step % config.log_every == 0 or step == steps - 1:
            progress.set_postfix(loss=values["loss"], sinkhorn=values["terminal_sinkhorn"])
    return steering.history
