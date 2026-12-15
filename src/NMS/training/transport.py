"""Optimal-transport helpers used by warmup and terminal matching."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import ot
from ott.geometry import costs, geometry, pointcloud
from ott.solvers import linear

from NMS.config import SinkhornConfig
from NMS.SteeringFunctions.endpoint_geometry import EuclideanEndpointGeometry


def _resolve_geometry(endpoint_geometry):
    return EuclideanEndpointGeometry() if endpoint_geometry is None else endpoint_geometry


@jax.tree_util.register_pytree_node_class
class _PeriodicSquaredEuclidean(costs.CostFn):
    """Squared Euclidean cost with selected coordinates wrapped on the circle."""

    def __init__(self, periodic_indices=()):
        self.periodic_indices = tuple(int(index) for index in periodic_indices)

    def __call__(self, x, y):
        displacement = y - x
        for index in self.periodic_indices:
            wrapped = jnp.arctan2(
                jnp.sin(displacement[index]), jnp.cos(displacement[index])
            )
            displacement = displacement.at[index].set(wrapped)
        return jnp.sum(displacement**2)

    def tree_flatten(self):
        return (), self.periodic_indices

    @classmethod
    def tree_unflatten(cls, auxiliary, children):
        del children
        return cls(auxiliary)


def _online_cost(endpoint_geometry, dim):
    name = getattr(endpoint_geometry, "name", None)
    definitions = {
        "squared_euclidean": (None, ()),
        "unicycle_s1_r2": (3, (0,)),
        "two_unicycle_s1_r2": (6, (0, 3)),
    }
    try:
        expected_dim, periodic_indices = definitions[name]
    except KeyError as error:
        raise ValueError(
            f"online Sinkhorn does not support endpoint geometry {name!r}"
        ) from error
    if expected_dim is not None and int(dim) != expected_dim:
        raise ValueError(
            f"endpoint geometry {name!r} requires dimension {expected_dim}, got {dim}"
        )
    return (
        costs.SqEuclidean()
        if not periodic_indices
        else _PeriodicSquaredEuclidean(periodic_indices)
    )


def _ensure_ott_online_batching_compatibility():
    # ott-jax 0.6 imports this predicate from JAX's former public shim.
    from jax.interpreters import batching

    if not hasattr(batching, "is_vmappable"):
        from jax._src.interpreters import batching as internal_batching

        batching.is_vmappable = internal_batching.is_vmappable


def _online_pointcloud(x, y, config, endpoint_geometry, batch_size):
    x, y = jnp.asarray(x), jnp.asarray(y)
    if x.ndim != 2 or y.ndim != 2 or x.shape[-1] != y.shape[-1]:
        raise ValueError(
            "online Sinkhorn samples must have shape (batch, dim) with matching dimensions"
        )
    if int(batch_size) <= 0:
        raise ValueError("online Sinkhorn batch_size must be positive")
    _ensure_ott_online_batching_compatibility()
    return pointcloud.PointCloud(
        x,
        y,
        cost_fn=_online_cost(endpoint_geometry, x.shape[-1]),
        batch_size=int(batch_size),
        epsilon=config.epsilon,
        scale_cost=1.0,
    )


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


def regularized_ot_cost(
    x,
    y,
    config: SinkhornConfig,
    *,
    endpoint_geometry=None,
    online_batch_size=None,
    require_convergence=False,
    _label="OT",
):
    endpoint_geometry = _resolve_geometry(endpoint_geometry)
    if online_batch_size is None:
        transport_geometry = geometry.Geometry(
            cost_matrix=endpoint_geometry.cost_matrix(x, y), epsilon=config.epsilon
        )
        weights = {}
    else:
        x, y = jnp.asarray(x), jnp.asarray(y)
        transport_geometry = _online_pointcloud(
            x, y, config, endpoint_geometry, online_batch_size
        )
        weights = {
            "a": jnp.full((x.shape[0],), 1.0 / x.shape[0], dtype=x.dtype),
            "b": jnp.full((y.shape[0],), 1.0 / y.shape[0], dtype=y.dtype),
        }
    solution = linear.solve(
        transport_geometry,
        max_iterations=config.max_iterations,
        lse_mode=True,
        **weights,
    )
    # if require_convergence:
    #     converged = solution.converged
    #     if converged is None or not bool(np.asarray(jax.device_get(converged))):
    #         raise RuntimeError(
    #             f"{_label} Sinkhorn did not converge within "
    #             f"{config.max_iterations} iterations"
    #         )
    return solution.reg_ot_cost


def sinkhorn_divergence(
    x,
    y,
    config: SinkhornConfig,
    *,
    endpoint_geometry=None,
    online_batch_size=None,
    require_convergence=False,
):
    return (
        regularized_ot_cost(
            x,
            y,
            config,
            endpoint_geometry=endpoint_geometry,
            online_batch_size=online_batch_size,
            require_convergence=require_convergence,
            _label="OT(x,y)",
        )
        - 0.5
        * regularized_ot_cost(
            x,
            x,
            config,
            endpoint_geometry=endpoint_geometry,
            online_batch_size=online_batch_size,
            require_convergence=require_convergence,
            _label="OT(x,x)",
        )
        - 0.5
        * regularized_ot_cost(
            y,
            y,
            config,
            endpoint_geometry=endpoint_geometry,
            online_batch_size=online_batch_size,
            require_convergence=require_convergence,
            _label="OT(y,y)",
        )
    )


def empirical_w2_exact(x, y, *, endpoint_geometry=None):
    """Exact empirical W2 for independently uniform finite samples."""

    x, y = jnp.asarray(x), jnp.asarray(y)
    endpoint_geometry = _resolve_geometry(endpoint_geometry)
    source_weights, target_weights = ot.unif(x.shape[0]), ot.unif(y.shape[0])
    cost = np.asarray(endpoint_geometry.cost_matrix(x, y))
    # The network-simplex solver needs far more than 2e5 iterations to converge
    # for 1e4 samples; an unconverged solve overestimates W2.
    squared = float(
        ot.emd2(source_weights, target_weights, cost, numItermax=100_000_000)
    )
    return squared, float(np.sqrt(max(squared, 0.0)))
