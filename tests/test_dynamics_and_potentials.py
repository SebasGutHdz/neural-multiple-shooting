from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest
from jax import random

from NMS import ModelConfig, NonlinearDensitySteering
from NMS.SteeringFunctions import (
    AccelerationControl,
    DoubleIntegratorDrag,
    GaussianMixtureObstacle,
    IdentityMetric,
    Potential,
    STunnelObstacle,
    WeightedTerm,
)
from NMS.SteeringFunctions.interaction_potentials import CongestionPotential
from NMS.SteeringFunctions.internal_potentials import (
    EntropyPotential,
    TwoUnicycleSpatialEntropyPotential,
    gaussian_kde_log_density_score,
)


def test_dynamics_shapes():
    x = jnp.ones((5, 4))
    assert DoubleIntegratorDrag()(0.0, x).shape == x.shape
    assert AccelerationControl()(0.0, x).shape == (5, 4, 2)
    assert IdentityMetric(2)(0.0, x).shape == (5, 2, 2)


def test_linear_potential_scaling_and_gradient():
    potential = Potential(linear=(WeightedTerm(-25.0, STunnelObstacle()),))
    x = jnp.array([[-11.0, -1.0], [0.0, 0.0]])
    unit = potential(x)
    assert jnp.allclose(potential(x, potential_scale=0.25), 0.25 * unit)
    assert potential.grad(x).shape == x.shape
    assert jnp.all(jnp.isfinite(potential.grad(x)))


def test_gaussian_mixture_obstacle_values_gradients_and_dtype():
    obstacle = GaussianMixtureObstacle([[0.0, 0.0]], sigma=0.75, amplitude=2.0)
    x = jnp.array([[0.0, 0.0], [0.75, 0.0]], dtype=jnp.float32)
    values = obstacle(x)
    expected = 2.0 * jnp.array([1.0, jnp.exp(-0.5)], dtype=x.dtype)

    assert values.shape == (2,)
    assert values.dtype == x.dtype
    assert jnp.allclose(values, expected)

    query = jnp.array([0.25, -0.5], dtype=jnp.float32)
    expected_gradient = -query * obstacle(query) / obstacle.sigma**2
    assert jnp.allclose(obstacle.grad(query), expected_gradient, atol=1e-6)

    center_gradient = obstacle.grad(jnp.array([0.0, 0.0], dtype=jnp.float32))
    assert jnp.all(jnp.isfinite(center_gradient))
    assert jnp.allclose(center_gradient, jnp.zeros(2))


def test_gaussian_mixture_obstacle_validation():
    for centers in ([], [[]]):
        with pytest.raises(ValueError, match="centers"):
            GaussianMixtureObstacle(centers)
    with pytest.raises(ValueError, match="sigma"):
        GaussianMixtureObstacle([[0.0, 0.0]], sigma=0.0)
    with pytest.raises(ValueError, match="amplitude"):
        GaussianMixtureObstacle([[0.0, 0.0]], amplitude=-1.0)

    obstacle = GaussianMixtureObstacle([[0.0, 0.0]])
    with pytest.raises(ValueError, match="final dimension"):
        obstacle(jnp.zeros((3, 3)))
    with pytest.raises(ValueError, match="final dimension"):
        obstacle(jnp.asarray(1.0))


def test_gaussian_mixture_weight_and_action_hamiltonian_contract():
    obstacle = GaussianMixtureObstacle([[0.0, 0.0]], sigma=0.75, amplitude=1.0)
    potential = Potential(linear=(WeightedTerm(-500.0, obstacle),))
    x = jnp.array([[0.0, 0.0], [0.5, 0.25]], dtype=jnp.float32)

    assert jnp.allclose(potential.external_value(x), -500.0 * obstacle(x))
    assert jnp.allclose(potential.external_grad(x), -500.0 * obstacle.grad(x))

    def sample(key, n):
        del key
        return jnp.zeros((n, 2), dtype=jnp.float32)

    steering = NonlinearDensitySteering(
        sample,
        sample,
        potential,
        dim=2,
        control_dim=2,
        model_config=ModelConfig(num_shooting_nets=1, width=4, depth=1),
    )
    momentum = jnp.array([[0.3, -0.4]], dtype=jnp.float32)
    hamiltonian = steering.hamiltonian_value(0.0, x[:1], momentum)
    assert jnp.allclose(hamiltonian, 0.5 * jnp.sum(momentum**2, axis=-1) - 500.0)

    class ZeroMomentum:
        num_segments = 1

        @staticmethod
        def momentum_for_segment(states, segment):
            del segment
            return jnp.zeros_like(states)

    trajectory = steering.rollout(x[:1], model=ZeroMomentum(), n_sub_steps=2)
    kinetic, signed_potential, action = steering.trajectory_action(trajectory)
    assert jnp.allclose(kinetic, 0.0)
    assert jnp.allclose(signed_potential, -500.0)
    assert jnp.allclose(action, 500.0)


def test_entropy_score_matches_query_gradient():
    query = jnp.array([[-1.0, 0.2], [0.5, -0.3]])
    reference = jnp.array([[-2.0, 0.0], [0.0, 0.4], [2.0, -0.5]])
    estimate = gaussian_kde_log_density_score(query, reference)
    automatic = jax.grad(
        lambda value: jnp.sum(
            gaussian_kde_log_density_score(value, reference).log_density
        )
    )(query)
    assert jnp.allclose(estimate.score, automatic, atol=1e-5)


def test_entropy_value_energy_coefficient_and_action_use_log_density():
    x = jnp.array([[-1.0, 0.2], [0.5, -0.3], [1.5, 0.7]], dtype=jnp.float32)
    entropy = EntropyPotential(bandwidth=1.5, landmarks=3)
    estimate = entropy.estimate(x)

    assert jnp.allclose(entropy(x), estimate.log_density)
    assert jnp.allclose(entropy.energy(x), jnp.mean(estimate.log_density))

    coefficient = -10.0
    potential = Potential(internal=(WeightedTerm(coefficient, entropy),))
    assert jnp.allclose(potential(x), coefficient * estimate.log_density)
    assert jnp.allclose(potential.grad(x), coefficient * estimate.score)

    def sample(key, n):
        del key
        return jnp.zeros((n, 2), dtype=jnp.float32)

    steering = NonlinearDensitySteering(
        sample,
        sample,
        potential,
        dim=2,
        control_dim=2,
        model_config=ModelConfig(num_shooting_nets=1, width=4, depth=1),
    )
    trajectory = SimpleNamespace(
        segment_times=jnp.array([[0.0, 1.0]], dtype=x.dtype),
        segment_positions=jnp.stack((x, x))[None, ...],
        segment_momenta=jnp.zeros((1, 2, *x.shape), dtype=x.dtype),
    )
    kinetic, signed_potential, action = steering.trajectory_action(trajectory)
    expected_potential = coefficient * jnp.mean(estimate.log_density)

    assert jnp.allclose(kinetic, 0.0)
    assert jnp.allclose(signed_potential, expected_potential)
    assert jnp.allclose(action, -expected_potential)


def test_two_unicycle_spatial_entropy_matches_two_dimensional_kdes():
    x = jnp.array(
        [
            [0.1, -1.0, 0.2, -0.3, 0.5, 0.8],
            [0.4, -0.2, 0.7, 0.9, 1.2, -0.4],
            [-0.6, 0.8, -0.5, -1.1, -0.7, 0.3],
            [1.3, 1.4, 0.1, 0.2, 0.4, -1.0],
        ],
        dtype=jnp.float32,
    )
    entropy = TwoUnicycleSpatialEntropyPotential(bandwidth=1.5, landmarks=3)
    marginal_entropy = EntropyPotential(bandwidth=1.5, landmarks=3)
    first = marginal_entropy.estimate(x[:, 1:3])
    second = marginal_entropy.estimate(x[:, 4:6])

    assert jnp.allclose(entropy(x), first.log_density + second.log_density)

    _, pullback = jax.vjp(
        lambda value: jnp.concatenate((value[:, 1:3], value[:, 4:6]), axis=-1),
        x,
    )
    expected_gradient = pullback(jnp.concatenate((first.score, second.score), axis=-1))[0]
    assert jnp.allclose(entropy.grad(x), expected_gradient)

    heading_shifted = x.at[:, 0].add(1.2).at[:, 3].add(-0.7)
    assert jnp.allclose(entropy(heading_shifted), entropy(x))
    assert jnp.allclose(entropy.grad(heading_shifted), entropy.grad(x))


def test_congestion_is_keyed_and_deterministic():
    x = jnp.arange(20, dtype=jnp.float32).reshape(10, 2)
    congestion = CongestionPotential()
    key = random.PRNGKey(7)
    assert jnp.allclose(congestion(x, key=key), congestion(x, key=key))
    assert congestion.grad(x, key=key).shape == x.shape
