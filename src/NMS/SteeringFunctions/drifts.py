"""Drift fields used by the reference steering problems."""

from __future__ import annotations

import jax.numpy as jnp


class ZeroDrift:
    is_zero = True

    def __init__(self, dim: int):
        self.dim = int(dim)

    def __call__(self, t, x):
        del t
        return jnp.zeros_like(x)

    def differential(self, t, x):
        del t
        return jnp.zeros(jnp.asarray(x).shape + (self.dim,), dtype=jnp.asarray(x).dtype)


class AsinhDrift:
    is_zero = False

    def __init__(self, kappa: float):
        self.kappa = float(kappa)

    def __call__(self, t, x):
        del t
        x = jnp.asarray(x)
        return self.kappa * jnp.sqrt(1.0 + x**2) * jnp.arcsinh(x)

    def differential(self, t, x):
        del t
        x = jnp.asarray(x)
        derivative = self.kappa * (
            1.0 + x * jnp.arcsinh(x) / jnp.sqrt(1.0 + x**2)
        )
        return derivative[..., None]


class DoubleIntegratorDrag:
    is_zero = False

    def __init__(self, coefficient: float = 0.005, delta: float = 1e-4):
        self.coefficient = float(coefficient)
        self.delta = float(delta)

    def __call__(self, t, x):
        del t
        x = jnp.asarray(x)
        velocity = x[..., x.shape[-1] // 2 :]
        speed = jnp.sqrt(jnp.sum(velocity**2, axis=-1, keepdims=True) + self.delta**2)
        drag = -self.coefficient * speed * velocity
        return jnp.concatenate([velocity, drag], axis=-1)
