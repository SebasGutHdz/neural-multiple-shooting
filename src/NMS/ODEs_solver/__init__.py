from .base import PhaseState, Solver
from .euler import EulerSolver
from .leapfrog import LeapfrogSolver
from .rk4 import RK4Solver


def build_solver(name: str):
    if name == "euler":
        return EulerSolver()
    if name == "rk4":
        return RK4Solver()
    if name == "leapfrog":
        return LeapfrogSolver()
    raise ValueError(f"unknown ODE solver {name!r}")


__all__ = [
    "PhaseState",
    "Solver",
    "EulerSolver",
    "RK4Solver",
    "LeapfrogSolver",
    "build_solver",
]
