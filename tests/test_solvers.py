from pathlib import Path

import jax.numpy as jnp
from omegaconf import OmegaConf

from NMS.config import SolverConfig
from NMS.ODEs_solver import EulerSolver, LeapfrogSolver, PhaseState, RK4Solver, build_solver


def test_euler_is_default_and_rk4_remains_selectable():
    config = OmegaConf.load(Path(__file__).parents[1] / "configs" / "train.yaml")
    assert config.problem is None
    assert config.train.solver.name == "euler"
    assert SolverConfig().name == "euler"
    assert build_solver("rk4").name == "rk4"


def test_euler_step():
    solver = EulerSolver()
    initial = PhaseState(jnp.asarray([1.0, 2.0]), jnp.asarray([3.0, 4.0]))

    def rhs(t, state, *, scale):
        return scale * state.position + t, scale * state.momentum - t

    result = solver.step(rhs, initial, 0.5, 0.25, scale=2.0)

    assert jnp.allclose(result.position, jnp.asarray([1.625, 3.125]))
    assert jnp.allclose(result.momentum, jnp.asarray([4.375, 5.875]))


def test_rk4_fourth_order_convergence():
    solver = RK4Solver()

    def rhs(t, state):
        del t
        return state.position, jnp.zeros_like(state.momentum)

    def error(steps):
        state = PhaseState(jnp.asarray(1.0), jnp.asarray(0.0))
        h = 1.0 / steps
        for index in range(steps):
            state = solver.step(rhs, state, index * h, h)
        return jnp.abs(state.position - jnp.e)

    assert error(4) / error(8) > 10.0


class HarmonicOscillator:
    is_separable = True

    def separable_velocity(self, t, momentum, **kwargs):
        del t, kwargs
        return momentum

    def separable_force(self, t, position, **kwargs):
        del t, kwargs
        return -position


def test_leapfrog_forward_reverse():
    solver, system = LeapfrogSolver(), HarmonicOscillator()
    initial = PhaseState(jnp.asarray([1.0]), jnp.asarray([0.25]))
    state = initial
    for index in range(100):
        state = solver.step_system(system, state, 0.01 * index, 0.01)
    for index in range(100):
        state = solver.step_system(system, state, 1.0 - 0.01 * index, -0.01)
    assert jnp.allclose(state.position, initial.position, atol=1e-5)
    assert jnp.allclose(state.momentum, initial.momentum, atol=1e-5)


def test_leapfrog_rejects_nonseparable_system():
    try:
        LeapfrogSolver.validate(object())
    except ValueError as error:
        assert "requires zero drift" in str(error)
    else:
        raise AssertionError("nonseparable system was accepted")
