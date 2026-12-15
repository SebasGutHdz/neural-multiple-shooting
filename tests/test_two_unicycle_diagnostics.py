"""Focused regression checks for joint-run diagnostic accounting."""

import jax.numpy as jnp
import numpy as np
import pytest

from NMS import Trajectory
from NMS.evaluation import two_unicycle as diagnostics_module
from NMS.problems import build_steering, load_config


@pytest.fixture
def steering(monkeypatch):
    config = load_config("two_unicycle")
    config.train.solver.name = "euler"
    config.problem.model.num_shooting_nets = 2
    config.problem.model.width = 8
    config.problem.model.depth = 1
    for component in ("linear", "internal", "interaction"):
        config.problem.potential[component] = []
    # These checks concern diagnostics, not endpoint transport costs.
    monkeypatch.setattr(
        diagnostics_module, "sinkhorn_divergence", lambda *args, **kwargs: jnp.asarray(0.0)
    )
    return build_steering(config)


def _trajectory(states, momenta=None):
    """Two half-horizon intervals, including both momenta at the interface."""
    segments = jnp.stack((states[:2], states[1:]))
    if momenta is None:
        momenta = jnp.zeros_like(segments)
    flat_momenta = jnp.concatenate((momenta[0, :1], momenta[:, 1:].reshape(states[1:].shape)))
    batch = states.shape[1]
    return Trajectory(
        times=jnp.asarray([0.0, 0.5, 1.0]),
        segment_times=jnp.asarray([[0.0, 0.5], [0.5, 1.0]]),
        positions=states,
        momenta=flat_momenta,
        segment_positions=segments,
        segment_momenta=momenta,
        boundary_momentum_left=momenta[:1, -1],
        boundary_momentum_right=momenta[1:, 0],
        boundary_hamiltonian_left=jnp.zeros((1, batch)),
        boundary_hamiltonian_right=jnp.zeros((1, batch)),
        x_final=states[-1],
        x_initial=states[0],
    )


def test_terminal_heading_statistics_wrap_at_pi(steering):
    generated = jnp.zeros((4, 6))
    angles = jnp.asarray([jnp.pi - 0.1, -jnp.pi + 0.1, jnp.pi - 0.2, -jnp.pi + 0.2])
    generated = generated.at[:, 0].set(angles).at[:, 3].set(angles)
    generated = generated.at[:, 1].set(jnp.arange(4, dtype=jnp.float32))
    target = generated.at[:, 0].add(jnp.where(angles < 0, 2 * jnp.pi, 0.0))
    target = target.at[:, 3].add(jnp.where(angles < 0, 2 * jnp.pi, 0.0))
    trajectory = _trajectory(jnp.broadcast_to(generated, (3,) + generated.shape))
    result = diagnostics_module.two_unicycle_diagnostics(steering, trajectory, target)
    assert float(result["summary"]["terminal_mean_error"]) < 1e-5
    assert float(result["summary"]["terminal_covariance_error"]) < 1e-5
    # The same circular mean helper is used in the heading plot, over particles.
    means = diagnostics_module._circular_mean(trajectory.positions[..., 0], axis=1)
    np.testing.assert_allclose(jnp.abs(means), jnp.pi, atol=1e-5)


@pytest.mark.parametrize("crosses", [False, True])
def test_branch_fractions_count_only_crossing_samples(steering, crosses):
    states = jnp.zeros((3, 4, 6))
    states = states.at[:, :, 2].set(jnp.asarray([-0.2, 0.8, -0.2, 0.8]))
    states = states.at[:, :, 5].set(jnp.asarray([1.0, 2.7, 1.0, 2.7]))
    if crosses:
        for index in (1, 4):
            states = states.at[:, :2, index].set(jnp.asarray([0.0, 4.0, 7.0])[:, None])
    result = diagnostics_module.two_unicycle_diagnostics(steering, _trajectory(states), states[-1])
    expected = [0.25] * 4 if crosses else [0.0] * 4
    np.testing.assert_allclose(result["branch_fractions"], expected)
    np.testing.assert_allclose(
        result["branch_fractions"].reshape(2, 2).sum(axis=1), result["crossing_coverage"]
    )


def test_cumulative_action_retains_momentum_jump(steering):
    states = jnp.zeros((3, 4, 6))
    momenta = jnp.zeros((2, 2, 4, 6))
    for index in (1, 4):
        momenta = momenta.at[0, :, :, index].set(1.0)
        momenta = momenta.at[1, :, :, index].set(3.0)
    trajectory = _trajectory(states, momenta)
    result = diagnostics_module.two_unicycle_diagnostics(steering, trajectory, states[-1])
    np.testing.assert_allclose(result["cumulative_action"], [0.0, 0.5, 5.0], rtol=1e-6)
    assert result["cumulative_action"].shape == trajectory.times.shape
    assert float(result["cumulative_action"][-1]) == pytest.approx(
        float(result["summary"]["control_action"]), rel=1e-6
    )
    np.testing.assert_allclose(
        result["cumulative_total_action"],
        result["cumulative_action"] - result["cumulative_potential"],
        rtol=1e-6,
    )
    assert float(result["cumulative_potential"][-1]) == pytest.approx(
        float(result["summary"]["signed_potential_integral"]), abs=1e-6
    )
    assert float(result["cumulative_total_action"][-1]) == pytest.approx(
        float(result["summary"]["action"]), rel=1e-6
    )


def test_velocity_abs_mean_uses_spatial_components_per_agent(steering):
    states = jnp.zeros((3, 4, 6))
    states = states.at[..., 3].set(0.5 * jnp.pi)
    momenta = jnp.zeros((2, 2, 4, 6))
    momenta = momenta.at[..., 0].set(-3.0)
    momenta = momenta.at[..., 1].set(2.0)
    momenta = momenta.at[..., 3].set(5.0)
    momenta = momenta.at[..., 5].set(-4.0)
    trajectory = _trajectory(states, momenta)
    result = diagnostics_module.two_unicycle_diagnostics(steering, trajectory, states[-1])

    expected = np.asarray([[[2.0, 0.0, 3.0], [0.0, 4.0, 5.0]]] * 3)
    assert result["velocity_abs_mean"].shape == (trajectory.times.shape[0], 2, 3)
    np.testing.assert_allclose(result["velocity_abs_mean"], expected, atol=1e-6)
