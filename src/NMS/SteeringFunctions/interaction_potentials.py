"""Particle-ensemble interaction energies."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import random

from .two_unicycle import TwoUnicycleGaussianRepulsion


class CongestionPotential:
    def __init__(self, offset: float = 1.0):
        self.offset = float(offset)

    def __call__(self, x, *, key):
        x = jnp.asarray(x)
        paired = x[random.permutation(key, x.shape[0])]
        return 2.0 / (jnp.sum((x - paired) ** 2, axis=-1) + self.offset)

    def grad(self, x, *, key):
        return jax.grad(lambda value: jnp.sum(self(value, key=key)))(jnp.asarray(x))


INTERACTION_POTENTIALS = {
    "congestion": CongestionPotential,
    "two_unicycle_gaussian_repulsion": TwoUnicycleGaussianRepulsion,
}


def build_interaction_potential(name: str, **kwargs):
    try:
        return INTERACTION_POTENTIALS[name](**kwargs)
    except KeyError as error:
        raise ValueError(f"unknown interaction potential {name!r}") from error
