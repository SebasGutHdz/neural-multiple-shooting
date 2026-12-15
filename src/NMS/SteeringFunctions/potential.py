"""Composition of linear, internal, and interaction potential energies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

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


class PotentialScales(NamedTuple):
    """JAX-compatible continuation scales for each potential component."""

    linear: object = 1.0
    internal: object = 1.0
    interaction: object = 1.0


def _resolve_scales(value, dtype):
    if isinstance(value, PotentialScales):
        return PotentialScales(*(jnp.asarray(item, dtype=dtype) for item in value))
    scalar = jnp.asarray(value, dtype=dtype)
    return PotentialScales(scalar, scalar, scalar)


class Potential:
    """Weighted potential composition with scalar or component continuation."""

    def __init__(self, *, linear=(), internal=(), interaction=(), seed: int = 0):
        self.linear = tuple(linear)
        self.internal = tuple(internal)
        self.interaction = tuple(interaction)
        self.seed = int(seed)

    @staticmethod
    def _weighted(config: PotentialTermConfig, builder):
        return WeightedTerm(float(config.coefficient), builder(config.name, **config.kwargs))

    @classmethod
    def from_config(cls, config: PotentialConfig) -> Potential:
        return cls(
            linear=tuple(cls._weighted(term, build_linear_potential) for term in config.linear),
            internal=tuple(cls._weighted(term, build_internal_potential) for term in config.internal),
            interaction=tuple(
                cls._weighted(term, build_interaction_potential) for term in config.interaction
            ),
            seed=config.seed,
        )

    @classmethod
    def zero(cls) -> Potential:
        return cls(linear=(WeightedTerm(1.0, ZeroPotential()),))

    def _key(self, key):
        return random.PRNGKey(self.seed) if key is None else key

    def external_value(self, x):
        x = jnp.asarray(x)
        value = jnp.zeros(x.shape[:-1], dtype=x.dtype)
        for term in self.linear:
            if term.coefficient != 0.0:
                value = value + term.coefficient * term.potential(x)
        return value

    def external_grad(self, x):
        value = jnp.zeros_like(x)
        for term in self.linear:
            if term.coefficient != 0.0:
                value = value + term.coefficient * term.potential.grad(x)
        return value

    def components(self, x, *, key=None, plotting: bool = False):
        x = jnp.asarray(x)
        linear = self.external_value(x)
        internal = jnp.zeros(x.shape[:-1], dtype=x.dtype)
        interaction = jnp.zeros(x.shape[:-1], dtype=x.dtype)
        if not plotting:
            keys = random.split(
                self._key(key), max(1, len(self.internal) + len(self.interaction))
            )
            index = 0
            for term in self.internal:
                if term.coefficient != 0.0:
                    internal = internal + term.coefficient * term.potential(
                        x, key=keys[index]
                    )
                index += 1
            for term in self.interaction:
                if term.coefficient != 0.0:
                    interaction = interaction + term.coefficient * term.potential(
                        x, key=keys[index]
                    )
                index += 1
        return PotentialScales(linear, internal, interaction)

    def grad_components(self, x, *, key=None):
        x = jnp.asarray(x)
        linear = self.external_grad(x)
        internal = jnp.zeros_like(x)
        interaction = jnp.zeros_like(x)
        keys = random.split(
            self._key(key), max(1, len(self.internal) + len(self.interaction))
        )
        index = 0
        for term in self.internal:
            if term.coefficient != 0.0:
                internal = internal + term.coefficient * term.potential.grad(
                    x, key=keys[index]
                )
            index += 1
        for term in self.interaction:
            if term.coefficient != 0.0:
                interaction = interaction + term.coefficient * term.potential.grad(
                    x, key=keys[index]
                )
            index += 1
        return PotentialScales(linear, internal, interaction)

    def __call__(self, x, *, key=None, plotting: bool = False, potential_scale=1.0):
        x = jnp.asarray(x)
        scale = _resolve_scales(potential_scale, x.dtype)
        value = self.components(x, key=key, plotting=plotting)
        return (
            scale.linear * value.linear
            + scale.internal * value.internal
            + scale.interaction * value.interaction
        )

    def grad(self, x, *, key=None, potential_scale=1.0):
        x = jnp.asarray(x)
        scale = _resolve_scales(potential_scale, x.dtype)
        value = self.grad_components(x, key=key)
        return (
            scale.linear * value.linear
            + scale.internal * value.internal
            + scale.interaction * value.interaction
        )
