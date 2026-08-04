"""Velocity-Verlet integration for explicitly separable Hamiltonians."""

from __future__ import annotations

from .base import PhaseState


class LeapfrogSolver:
    name = "leapfrog"

    @staticmethod
    def validate(system) -> None:
        if not getattr(system, "is_separable", False):
            raise ValueError(
                "leapfrog requires zero drift and constant G R^{-1} G^T; use RK4"
            )

    def step_system(self, system, state: PhaseState, t, h, **kwargs) -> PhaseState:
        self.validate(system)
        x, p = state
        force0 = system.separable_force(t, x, **kwargs)
        p_half = p + 0.5 * h * force0
        x_next = x + h * system.separable_velocity(t + 0.5 * h, p_half, **kwargs)
        force1 = system.separable_force(t + h, x_next, **kwargs)
        return PhaseState(x_next, p_half + 0.5 * h * force1)

    def step(self, rhs, state: PhaseState, t, h, **kwargs) -> PhaseState:
        system = getattr(rhs, "__self__", None)
        if system is None:
            raise ValueError("leapfrog requires a bound Hamiltonian-system RHS")
        return self.step_system(system, state, t, h, **kwargs)
