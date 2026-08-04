"""Density-dependent internal energies."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


class DensityEstimate(NamedTuple):
    log_density: jnp.ndarray
    score: jnp.ndarray


def gaussian_kde_log_density_score(
    query,
    reference,
    *,
    bandwidth: float = 0.5,
    density_floor: float = 1e-12,
    self_mask=None,
) -> DensityEstimate:
    query, reference = jnp.asarray(query), jnp.asarray(reference)
    delta = reference - query[:, None, :]
    bandwidth_array = jnp.asarray(bandwidth, dtype=query.dtype)
    log_kernel = -0.5 * jnp.sum(delta**2, axis=-1) / bandwidth_array**2
    if self_mask is not None:
        log_kernel = jnp.where(self_mask, -jnp.inf, log_kernel)
    raw_log_density = (
        jax.nn.logsumexp(log_kernel, axis=-1)
        - 0.5 * query.shape[-1] * jnp.log(jnp.asarray(2.0 * jnp.pi, query.dtype))
        - query.shape[-1] * jnp.log(bandwidth_array)
        - jnp.log(jnp.asarray(reference.shape[-2], query.dtype))
    )
    log_floor = jnp.log(jnp.asarray(density_floor, query.dtype))
    log_density = jnp.logaddexp(raw_log_density, log_floor)
    weights = jax.nn.softmax(log_kernel, axis=-1)
    raw_score = jnp.sum(weights[..., None] * delta, axis=-2) / bandwidth_array**2
    score = jnp.exp(raw_log_density - log_density)[..., None] * raw_score
    return DensityEstimate(log_density, score)


class EntropyPotential:
    def __init__(
        self,
        bandwidth: float = 0.5,
        density_floor: float = 1e-12,
        landmarks: int = 256,
    ):
        self.bandwidth = float(bandwidth)
        self.density_floor = float(density_floor)
        self.landmarks = int(landmarks)

    def estimate(self, x) -> DensityEstimate:
        x = jnp.asarray(x)
        reference_ids = jnp.arange(min(x.shape[0], self.landmarks), dtype=jnp.int32)
        query_ids = jnp.arange(x.shape[0], dtype=jnp.int32)
        return gaussian_kde_log_density_score(
            x,
            x[reference_ids],
            bandwidth=self.bandwidth,
            density_floor=self.density_floor,
            self_mask=query_ids[:, None] == reference_ids[None, :],
        )

    def __call__(self, x, *, key=None):
        del key
        return 1.0 + self.estimate(x).log_density

    def grad(self, x, *, key=None):
        del key
        return self.estimate(x).score

    def energy(self, x):
        return jnp.mean(self.estimate(x).log_density)


INTERNAL_POTENTIALS = {"entropy": EntropyPotential}


def build_internal_potential(name: str, **kwargs):
    try:
        return INTERNAL_POTENTIALS[name](**kwargs)
    except KeyError as error:
        raise ValueError(f"unknown internal potential {name!r}") from error
