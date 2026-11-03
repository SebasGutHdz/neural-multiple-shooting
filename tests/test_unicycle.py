import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pytest
from jax import random

from NMS import ModelConfig, NonlinearDensitySteering, Potential
from NMS.config import SinkhornConfig, SolverConfig, TrainConfig, WarmupConfig
from NMS.evaluation.animate import _set_projected_limits
from NMS.problems import build_problem, build_steering, load_config
from NMS.problems.registry import _sampler
from NMS.SteeringFunctions import (
    EuclideanEndpointGeometry,
    UnicycleControl,
    UnicycleEndpointGeometry,
    ZeroDrift,
)
from NMS.training import empirical_w2_exact, ot_barycentric_targets, sinkhorn_divergence


def sample_unicycle(key, n):
    return random.normal(key, (n, 3))


def small_unicycle(*, solver="rk4", endpoint_geometry=None):
    return NonlinearDensitySteering(
        sample_unicycle,
        sample_unicycle,
        Potential.zero(),
        dim=3,
        control_dim=2,
        G=UnicycleControl(),
        endpoint_geometry=endpoint_geometry or UnicycleEndpointGeometry(),
        model_config=ModelConfig(num_shooting_nets=2, width=8, depth=1),
        warmup_config=WarmupConfig(enabled=False),
        train_config=TrainConfig(
            epochs=1,
            total_data=10,
            batch_size=4,
            test_fraction=0.2,
            sinkhorn=SinkhornConfig(epsilon=0.1, max_iterations=20),
            solver=SolverConfig(name=solver, n_sub_steps=2),
        ),
        solver=solver,
        projection=(1, 2),
    )


def test_unicycle_wrapped_angles_match_jax_arctan2_and_have_finite_gradient():
    geometry = UnicycleEndpointGeometry()
    deltas = jnp.array([0.7, -1.2, jnp.pi])
    source = jnp.zeros((3, 3))
    target = jnp.zeros((3, 3)).at[:, 0].set(deltas)
    wrapped = jnp.diag(geometry.pairwise_displacement(source, target)[..., 0])
    expected = jnp.arctan2(jnp.sin(deltas), jnp.cos(deltas))

    assert jnp.allclose(wrapped, expected)

    def wrapped_angle(angle):
        one_target = jnp.zeros((1, 3)).at[0, 0].set(angle)
        return geometry.pairwise_displacement(jnp.zeros((1, 3)), one_target)[0, 0, 0]

    derivative = jax.grad(wrapped_angle)(jnp.asarray(0.7))
    assert jnp.isfinite(derivative)
    assert jnp.allclose(derivative, 1.0, atol=1e-5)


def test_unicycle_endpoint_cost_matrix_uses_periodic_angle_and_euclidean_position():
    geometry = UnicycleEndpointGeometry()
    source = jnp.array([[jnp.pi - 0.1, 0.0, 0.0], [0.0, 1.0, 2.0]])
    target = jnp.array([[-jnp.pi + 0.1, 0.0, 0.0], [0.0, 4.0, 6.0]])

    cost = geometry.cost_matrix(source, target)
    reverse = geometry.cost_matrix(target, source)

    assert cost.shape == (2, 2)
    assert jnp.all(cost >= 0.0)
    assert jnp.allclose(cost, reverse.T, atol=1e-5)
    assert jnp.allclose(cost[0, 0], 0.2**2, atol=1e-5)
    assert jnp.allclose(cost[1, 1], 3.0**2 + 4.0**2)


def test_unicycle_control_matrix_at_canonical_headings_and_shape_validation():
    states = jnp.array(
        [[0.0, 2.0, 3.0], [jnp.pi / 2.0, -1.0, 4.0], [jnp.pi, 0.0, 0.0]]
    )
    matrix = UnicycleControl()(0.0, states)
    expected = jnp.array(
        [
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, -1.0], [0.0, 0.0]],
        ]
    )
    assert matrix.shape == (3, 3, 2)
    assert jnp.allclose(matrix, expected, atol=1e-6)
    with pytest.raises(ValueError, match="final dimension 3"):
        UnicycleControl()(0.0, jnp.ones((2, 2)))


def test_unicycle_hamiltonian_rhs_matches_analytic_equations():
    steering = small_unicycle()
    state = jnp.array([[0.3, 1.0, -2.0], [-0.7, 0.0, 4.0]])
    momentum = jnp.array([[0.4, -0.2, 0.8], [-0.1, 0.5, -0.3]])

    position_dot, momentum_dot = steering.rhs(0.0, (state, momentum))
    theta = state[:, 0]
    p_theta, p_x1, p_x2 = momentum.T
    forward = p_x1 * jnp.cos(theta) + p_x2 * jnp.sin(theta)
    expected_position_dot = jnp.stack(
        (p_theta, forward * jnp.cos(theta), forward * jnp.sin(theta)), axis=-1
    )
    expected_p_theta_dot = forward * (
        p_x1 * jnp.sin(theta) - p_x2 * jnp.cos(theta)
    )
    expected_momentum_dot = jnp.stack(
        (expected_p_theta_dot, jnp.zeros_like(theta), jnp.zeros_like(theta)), axis=-1
    )

    assert jnp.allclose(position_dot, expected_position_dot, atol=1e-6)
    assert jnp.allclose(momentum_dot, expected_momentum_dot, atol=1e-6)


def test_unicycle_rk4_rollout_is_finite_and_leapfrog_is_rejected():
    trajectory = small_unicycle().rollout(sample_unicycle(random.PRNGKey(2), 4))
    assert jnp.all(jnp.isfinite(trajectory.positions))
    assert jnp.all(jnp.isfinite(trajectory.momenta))

    with pytest.raises(ValueError, match="leapfrog requires"):
        small_unicycle(solver="leapfrog")


def test_periodic_ot_warmup_uses_coupling_weighted_wrapped_displacement():
    source = jnp.array([[jnp.pi - 0.1, 0.0, 0.0]])
    target = jnp.array([[-jnp.pi + 0.1, 2.0, -1.0]])
    barycenter, displacement = ot_barycentric_targets(
        source, target, endpoint_geometry=UnicycleEndpointGeometry()
    )

    assert jnp.allclose(displacement, jnp.array([[0.2, 2.0, -1.0]]), atol=1e-5)
    assert jnp.allclose(barycenter, source + displacement)


def test_transport_defaults_to_euclidean_and_accepts_unicycle_geometry():
    source = jnp.array([[jnp.pi - 0.1, 0.0, 0.0]])
    target = jnp.array([[-jnp.pi + 0.1, 0.0, 0.0]])
    periodic = UnicycleEndpointGeometry()

    periodic_squared, periodic_w2 = empirical_w2_exact(
        source, target, endpoint_geometry=periodic
    )
    euclidean_squared, euclidean_w2 = empirical_w2_exact(source, target)
    terminal = sinkhorn_divergence(
        source,
        target,
        SinkhornConfig(epsilon=0.1, max_iterations=20),
        endpoint_geometry=periodic,
    )

    assert periodic_squared == pytest.approx(0.2**2, abs=1e-5)
    assert periodic_w2 == pytest.approx(0.2, abs=1e-5)
    assert euclidean_squared == pytest.approx((2.0 * jnp.pi - 0.2) ** 2, rel=1e-5)
    assert euclidean_w2 > periodic_w2
    assert jnp.allclose(terminal, 0.2**2, atol=1e-5)


def test_checkpoint_validates_geometry_and_accepts_legacy_euclidean(tmp_path):
    periodic = small_unicycle()
    checkpoint = periodic.save_checkpoint(tmp_path / "periodic")
    euclidean = small_unicycle(endpoint_geometry=EuclideanEndpointGeometry())
    with pytest.raises(ValueError, match="endpoint_geometry"):
        euclidean.load_checkpoint(checkpoint)

    legacy = euclidean.save_checkpoint(tmp_path / "legacy")
    metadata_path = legacy / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.pop("endpoint_geometry")
    metadata_path.write_text(json.dumps(metadata))
    euclidean.load_checkpoint(legacy)


def test_uniform_ball_mixture_sampling_is_reproducible_and_uniform_in_volume():
    problem = build_problem(load_config("unicycle").problem)
    key = random.PRNGKey(31)
    source = problem.sample_mu(key, 8192)
    repeated = problem.sample_mu(key, 8192)
    source_center = jnp.array([0.0, 0.1, 0.5])
    source_radius = jnp.linalg.norm(source - source_center, axis=-1)

    assert source.shape == (8192, 3)
    assert jnp.allclose(source, repeated)
    assert jnp.max(source_radius) <= 0.1 + 1e-6
    assert jnp.mean((source_radius / 0.1) ** 3) == pytest.approx(0.5, abs=0.03)

    target = problem.sample_nu(random.PRNGKey(32), 8192)
    target_centers = jnp.array([[0.0, 0.9, 0.1], [0.0, 0.9, 0.9]])
    distances = jnp.linalg.norm(
        target[:, None, :] - target_centers[None, :, :], axis=-1
    )
    assignments = jnp.argmin(distances, axis=1)

    assert jnp.max(jnp.min(distances, axis=1)) <= 0.1 + 1e-6
    assert jnp.mean(assignments == 0) == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize(
    ("spec", "message"),
    (
        ({"kind": "uniform_ball_mixture", "centers": [[0.0, 0.0]], "radius": 0.1}, "centers"),
        ({"kind": "uniform_ball_mixture", "centers": [[0.0, 0.0, 0.0]], "radius": 0.0}, "radius"),
        ({"kind": "uniform_ball_mixture", "centers": [[0.0, 0.0, 0.0]], "radius": 0.1, "weights": [0.5, 0.5]}, "weights"),
        ({"kind": "uniform_ball_mixture", "centers": [[0.0, 0.0, 0.0]], "radius": 0.1, "weights": [-1.0]}, "weights"),
        ({"kind": "uniform_ball_mixture", "centers": [[0.0, 0.0, 0.0]], "radius": 0.1, "weights": [0.0]}, "weights"),
    ),
)
def test_uniform_ball_mixture_rejects_invalid_configuration(spec, message):
    with pytest.raises(ValueError, match=message):
        _sampler(spec, 3)


def test_registered_unicycle_problem_builds_expected_steering():
    config = load_config("unicycle")
    problem = build_problem(config.problem)
    steering = build_steering(config)
    source = steering.sample_mu(random.PRNGKey(33), 16)
    target = steering.sample_nu(random.PRNGKey(34), 16)

    assert problem.name == "unicycle"
    assert steering.problem_name == "unicycle"
    assert steering.dim == 3
    assert steering.control_dim == 2
    assert steering.horizon == 1.0
    assert steering.projection == (1, 2)
    assert isinstance(steering.f, ZeroDrift)
    assert isinstance(steering.G, UnicycleControl)
    assert isinstance(steering.endpoint_geometry, UnicycleEndpointGeometry)
    assert steering.solver.name == "euler"
    assert source.shape == target.shape == (16, 3)
    assert jnp.all(jnp.isfinite(source))
    assert jnp.all(jnp.isfinite(target))


def test_unicycle_notebook_json_and_code_cells_compile():
    path = Path(__file__).parents[1] / "examples" / "unicycle_steering.ipynb"
    notebook = json.loads(path.read_text())
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{path.name}:cell-{index}", "exec")


def test_projected_particle_limits_keep_coordinate_axes_aligned():
    figure, axis = plt.subplots()
    try:
        low = jnp.array([-1.4, 2.0])
        high = jnp.array([-1.0, 2.3])
        _set_projected_limits(axis, low, high)

        assert axis.get_xlim() == pytest.approx((-1.4, -1.0))
        assert axis.get_ylim() == pytest.approx((2.0, 2.3))
        assert axis.get_xlim()[0] < axis.get_xlim()[1]
        assert axis.get_ylim()[0] < axis.get_ylim()[1]
    finally:
        plt.close(figure)
