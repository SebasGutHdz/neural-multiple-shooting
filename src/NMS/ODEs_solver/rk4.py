"""Explicit fourth-order Runge--Kutta integration."""

from __future__ import annotations

from .base import PhaseState


class RK4Solver:
    name = "rk4"

    def step(self, rhs, state: PhaseState, t, h, **kwargs) -> PhaseState:
        x, p = state
        k1x, k1p = rhs(t, PhaseState(x, p), **kwargs)
        k2x, k2p = rhs(
            t + h / 2,
            PhaseState(x + h * k1x / 2, p + h * k1p / 2),
            **kwargs,
        )
        k3x, k3p = rhs(
            t + h / 2,
            PhaseState(x + h * k2x / 2, p + h * k2p / 2),
            **kwargs,
        )
        k4x, k4p = rhs(
            t + h, PhaseState(x + h * k3x, p + h * k3p), **kwargs
        )
        return PhaseState(
            x + h * (k1x + 2 * k2x + 2 * k3x + k4x) / 6,
            p + h * (k1p + 2 * k2p + 2 * k3p + k4p) / 6,
        )
