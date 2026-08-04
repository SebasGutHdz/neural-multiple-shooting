"""Positive-definite control metrics R(t, x)."""

from __future__ import annotations

import jax.numpy as jnp


class IdentityMetric:
    is_constant = True

    def __init__(self, control_dim: int):
        self.control_dim = int(control_dim)

    def __call__(self, t, x):
        del t
        x = jnp.asarray(x)
        eye = jnp.eye(self.control_dim, dtype=x.dtype)
        return jnp.broadcast_to(eye, x.shape[:-1] + eye.shape)


class StateDependentScalarMetric:
    is_constant = False

    def __call__(self, t, x):
        del t
        return (1.0 + jnp.asarray(x)[..., :1] ** 2)[..., None]
