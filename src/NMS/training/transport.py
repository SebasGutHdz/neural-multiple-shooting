"""Optimal-transport helpers used by warmup and terminal matching."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import ot
from ott.geometry import geometry
from ott.solvers import linear

from NMS.config import SinkhornConfig
from NMS.SteeringFunctions.endpoint_geometry import EuclideanEndpointGeometry


def _resolve_geometry(endpoint_geometry):
    return EuclideanEndpointGeometry() if endpoint_geometry is None else endpoint_geometry


def ot_barycentric_targets(
    x_source,
    y_target,
    epsilon: float = 0.0,
    *,
    endpoint_geometry=None,
):
    """Return a deterministic OT target and source-relative displacement."""

    x, y = jnp.asarray(x_source), jnp.asarray(y_target)
    endpoint_geometry = _resolve_geometry(endpoint_geometry)
    source_weights = ot.unif(x.shape[0])
    target_weights = ot.unif(y.shape[0])
    cost = np.asarray(endpoint_geometry.cost_matrix(x, y))
    coupling = (
        ot.sinkhorn(source_weights, target_weights, cost, reg=epsilon)
        if epsilon > 1e-5
        else ot.emd(source_weights, target_weights, cost)
    )
    coupling = jnp.asarray(coupling, dtype=x.dtype)
    normalized = coupling / (jnp.sum(coupling, axis=1, keepdims=True) + 1e-8)
    pairwise_displacement = endpoint_geometry.pairwise_displacement(x, y)
    displacement = jnp.sum(normalized[..., None] * pairwise_displacement, axis=1)
    return x + displacement, displacement


def regularized_ot_cost(x, y, config: SinkhornConfig, *, endpoint_geometry=None):
    endpoint_geometry = _resolve_geometry(endpoint_geometry)
    cost_matrix = endpoint_geometry.cost_matrix(x, y)
    solution = linear.solve(
        geometry.Geometry(cost_matrix=cost_matrix, epsilon=config.epsilon),
        max_iterations=config.max_iterations,
    )
    return solution.reg_ot_cost


def sinkhorn_divergence(x, y, config: SinkhornConfig, *, endpoint_geometry=None):
    return (
        regularized_ot_cost(x, y, config, endpoint_geometry=endpoint_geometry)
        - 0.5
        * regularized_ot_cost(x, x, config, endpoint_geometry=endpoint_geometry)
        - 0.5
        * regularized_ot_cost(y, y, config, endpoint_geometry=endpoint_geometry)
    )


def empirical_w2_exact(x, y, *, endpoint_geometry=None):
    """Exact empirical W2 for independently uniform finite samples."""

    x, y = jnp.asarray(x), jnp.asarray(y)
    endpoint_geometry = _resolve_geometry(endpoint_geometry)
    source_weights, target_weights = ot.unif(x.shape[0]), ot.unif(y.shape[0])
    cost = np.asarray(endpoint_geometry.cost_matrix(x, y))
    squared = float(ot.emd2(source_weights, target_weights, cost, numItermax=200_000))
    return squared, float(np.sqrt(max(squared, 0.0)))
