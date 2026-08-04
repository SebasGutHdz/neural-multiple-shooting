"""Shared state and trajectory types for ODE solvers."""

from __future__ import annotations

from typing import NamedTuple, Protocol

import jax.numpy as jnp


class PhaseState(NamedTuple):
    position: jnp.ndarray
    momentum: jnp.ndarray


class Solver(Protocol):
    name: str

    def step(self, rhs, state: PhaseState, t, h, **kwargs) -> PhaseState: ...
