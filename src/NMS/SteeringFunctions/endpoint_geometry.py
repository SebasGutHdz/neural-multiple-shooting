"""Endpoint geometries used by optimal-transport losses and diagnostics."""

from __future__ import annotations

import jax.numpy as jnp


def _validate_samples(value, name, *, dim=None):
    value = jnp.asarray(value)
    if value.ndim != 2:
        raise ValueError(f"{name} must have shape (batch, dim); got {value.shape}")
    if dim is not None and value.shape[-1] != dim:
        raise ValueError(f"{name} must have shape (batch, {dim}); got {value.shape}")
    return value


class EuclideanEndpointGeometry:
    """Squared-Euclidean endpoint geometry used by existing problems."""

    name = "squared_euclidean"

    def cost_matrix(self, source, target):
        source = _validate_samples(source, "source")
        target = _validate_samples(target, "target")
        if source.shape[-1] != target.shape[-1]:
            raise ValueError("source and target must have the same state dimension")
        displacement = self.pairwise_displacement(source, target)
        return jnp.sum(displacement**2, axis=-1)

    def pairwise_displacement(self, source, target):
        source = _validate_samples(source, "source")
        target = _validate_samples(target, "target")
        if source.shape[-1] != target.shape[-1]:
            raise ValueError("source and target must have the same state dimension")
        return target[None, :, :] - source[:, None, :]


class UnicycleEndpointGeometry:
    """Squared product geometry on ``S1 x R2`` for ``(theta, x1, x2)`` states."""

    name = "unicycle_s1_r2"

    def pairwise_displacement(self, source, target):
        source = _validate_samples(source, "source", dim=3)
        target = _validate_samples(target, "target", dim=3)
        raw = target[None, :, :] - source[:, None, :]
        angle = jnp.arctan2(jnp.sin(raw[..., 0]), jnp.cos(raw[..., 0]))
        return raw.at[..., 0].set(angle)

    def cost_matrix(self, source, target):
        displacement = self.pairwise_displacement(source, target)
        return displacement[..., 0] ** 2 + jnp.sum(displacement[..., 1:] ** 2, axis=-1)
