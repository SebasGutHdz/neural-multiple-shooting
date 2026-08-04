"""Control matrices G(t, x)."""

from __future__ import annotations

import jax.numpy as jnp


class IdentityControl:
    is_constant = True

    def __init__(self, dim: int, control_dim: int | None = None):
        self.dim = int(dim)
        self.control_dim = self.dim if control_dim is None else int(control_dim)
        if self.dim != self.control_dim:
            raise ValueError("IdentityControl requires dim == control_dim")

    def __call__(self, t, x):
        del t
        x = jnp.asarray(x)
        eye = jnp.eye(self.dim, dtype=x.dtype)
        return jnp.broadcast_to(eye, x.shape[:-1] + eye.shape)


class AsinhControl:
    is_constant = False

    def __call__(self, t, x):
        del t
        return jnp.sqrt(1.0 + jnp.asarray(x) ** 2)[..., None]


class AccelerationControl:
    is_constant = True

    def __init__(self, position_dim: int = 2):
        self.position_dim = int(position_dim)

    def __call__(self, t, x):
        del t
        x = jnp.asarray(x)
        n = self.position_dim
        matrix = jnp.concatenate(
            [jnp.zeros((n, n), dtype=x.dtype), jnp.eye(n, dtype=x.dtype)], axis=0
        )
        return jnp.broadcast_to(matrix, x.shape[:-1] + matrix.shape)


class ScalarControl:
    is_constant = True

    def __call__(self, t, x):
        del t
        return jnp.ones(jnp.asarray(x).shape[:-1] + (1, 1), dtype=jnp.asarray(x).dtype)
