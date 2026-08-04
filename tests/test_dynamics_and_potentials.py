import jax
import jax.numpy as jnp
from jax import random

from NMS.SteeringFunctions import (
    AccelerationControl,
    DoubleIntegratorDrag,
    IdentityMetric,
    Potential,
    STunnelObstacle,
    WeightedTerm,
)
from NMS.SteeringFunctions.interaction_potentials import CongestionPotential
from NMS.SteeringFunctions.internal_potentials import gaussian_kde_log_density_score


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


def test_congestion_is_keyed_and_deterministic():
    x = jnp.arange(20, dtype=jnp.float32).reshape(10, 2)
    congestion = CongestionPotential()
    key = random.PRNGKey(7)
    assert jnp.allclose(congestion(x, key=key), congestion(x, key=key))
    assert congestion.grad(x, key=key).shape == x.shape
