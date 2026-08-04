"""Optimal-transport helpers used by warmup and terminal matching."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import ot
from ott.geometry import geometry, pointcloud
from ott.solvers import linear

from NMS.config import SinkhornConfig


def ot_barycentric_targets(x_source, y_target, epsilon: float = 0.0):
    """Return a deterministic uniform-OT barycentric projection and displacement."""
    x, y = np.asarray(x_source), np.asarray(y_target)
    source_weights = ot.unif(x.shape[0])
    target_weights = ot.unif(y.shape[0])
    cost = ot.dist(x, y, metric="sqeuclidean")
    coupling = (
        ot.sinkhorn(source_weights, target_weights, cost, reg=epsilon)
        if epsilon > 1e-5
        else ot.emd(source_weights, target_weights, cost)
    )
    barycenter = coupling @ y / (coupling.sum(axis=1, keepdims=True) + 1e-8)
    barycenter = jnp.asarray(barycenter, dtype=jnp.asarray(x_source).dtype)
    return barycenter, barycenter - jnp.asarray(x_source)


def regularized_ot_cost(x, y, config: SinkhornConfig):
    cloud = pointcloud.PointCloud(x, y)
    solution = linear.solve(
        geometry.Geometry(cost_matrix=cloud.cost_matrix, epsilon=config.epsilon),
        max_iterations=config.max_iterations,
    )
    return solution.reg_ot_cost


def sinkhorn_divergence(x, y, config: SinkhornConfig):
    return (
        regularized_ot_cost(x, y, config)
        - 0.5 * regularized_ot_cost(x, x, config)
        - 0.5 * regularized_ot_cost(y, y, config)
    )


def empirical_w2_exact(x, y):
    """Exact empirical W2 for independently uniform finite samples."""
    x, y = np.asarray(x), np.asarray(y)
    source_weights, target_weights = ot.unif(x.shape[0]), ot.unif(y.shape[0])
    cost = ot.dist(x, y, metric="sqeuclidean")
    squared = float(ot.emd2(source_weights, target_weights, cost, numItermax=200_000))
    return squared, float(np.sqrt(max(squared, 0.0)))
