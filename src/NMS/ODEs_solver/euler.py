"""Explicit forward Euler integration."""

from __future__ import annotations

from .base import PhaseState


class EulerSolver:
    name = "euler"

    def step(self, rhs, state: PhaseState, t, h, **kwargs) -> PhaseState:
        dx, dp = rhs(t, state, **kwargs)
        return PhaseState(
            state.position + h * dx,
            state.momentum + h * dp,
        )
