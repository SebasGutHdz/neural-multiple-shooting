"""Composition of linear, internal, and interaction potential energies."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import random

from NMS.config import PotentialConfig, PotentialTermConfig

from .interaction_potentials import build_interaction_potential
from .internal_potentials import build_internal_potential
from .linear_potentials import ZeroPotential, build_linear_potential


@dataclass(frozen=True)
class WeightedTerm:
    coefficient: float
    potential: object


class Potential:
    """Weighted potential composition with one traced continuation scale."""

    def __init__(self, *, linear=(), internal=(), interaction=(), seed: int = 0):
        self.linear = tuple(linear)
        self.internal = tuple(internal)
        self.interaction = tuple(interaction)
        self.seed = int(seed)

    @staticmethod
    def _weighted(config: PotentialTermConfig, builder):
        return WeightedTerm(float(config.coefficient), builder(config.name, **config.kwargs))

    @classmethod
    def from_config(cls, config: PotentialConfig) -> "Potential":
        return cls(
            linear=tuple(cls._weighted(term, build_linear_potential) for term in config.linear),
            internal=tuple(cls._weighted(term, build_internal_potential) for term in config.internal),
            interaction=tuple(
                cls._weighted(term, build_interaction_potential) for term in config.interaction
            ),
            seed=config.seed,
        )

    @classmethod
    def zero(cls) -> "Potential":
        return cls(linear=(WeightedTerm(1.0, ZeroPotential()),))

    def _key(self, key):
        return random.PRNGKey(self.seed) if key is None else key

    def external_value(self, x):
        x = jnp.asarray(x)
        value = jnp.zeros(x.shape[:-1], dtype=x.dtype)
        for term in self.linear:
            value = value + term.coefficient * term.potential(x)
        return value

    def external_grad(self, x):
        value = jnp.zeros_like(x)
        for term in self.linear:
            value = value + term.coefficient * term.potential.grad(x)
        return value

    def __call__(self, x, *, key=None, plotting: bool = False, potential_scale=1.0):
        x = jnp.asarray(x)
        value = self.external_value(x)
        if not plotting:
            resolved_key = self._key(key)
            keys = random.split(resolved_key, max(1, len(self.internal) + len(self.interaction)))
            index = 0
            for term in self.internal:
                value = value + term.coefficient * term.potential(x, key=keys[index])
                index += 1
            for term in self.interaction:
                value = value + term.coefficient * term.potential(x, key=keys[index])
                index += 1
        return jnp.asarray(potential_scale, dtype=x.dtype) * value

    def grad(self, x, *, key=None, potential_scale=1.0):
        value = self.external_grad(x)
        resolved_key = self._key(key)
        keys = random.split(resolved_key, max(1, len(self.internal) + len(self.interaction)))
        index = 0
        for term in self.internal:
            value = value + term.coefficient * term.potential.grad(x, key=keys[index])
            index += 1
        for term in self.interaction:
            value = value + term.coefficient * term.potential.grad(x, key=keys[index])
            index += 1
        return jnp.asarray(potential_scale, dtype=jnp.asarray(x).dtype) * value
