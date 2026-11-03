"""Focused checks for dense and blockwise Sinkhorn terminal matching."""

from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from NMS.config import SinkhornConfig
from NMS.SteeringFunctions.endpoint_geometry import (
    EuclideanEndpointGeometry,
    UnicycleEndpointGeometry,
)
from NMS.training import transport


@pytest.mark.parametrize(
    ("geometry", "source", "target"),
    (
        (
            EuclideanEndpointGeometry(),
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [[0.1, -0.2], [1.1, -0.2], [0.1, 0.8]],
        ),
        (
            UnicycleEndpointGeometry(),
            [[3.1, 0.0, 0.0], [-3.1, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[-3.1, 0.0, 0.0], [3.1, 1.0, 0.0], [0.1, 0.0, 1.0]],
        ),
    ),
)
def test_blockwise_sinkhorn_matches_dense(geometry, source, target):
    config = SinkhornConfig(epsilon=0.2, max_iterations=500)
    source, target = jnp.asarray(source), jnp.asarray(target)
    dense = transport.sinkhorn_divergence(
        source, target, config, endpoint_geometry=geometry
    )
    blockwise = transport.sinkhorn_divergence(
        source, target, config, endpoint_geometry=geometry, online_batch_size=2
    )
    assert float(blockwise) == pytest.approx(float(dense), abs=1e-5)


def test_blockwise_sinkhorn_avoids_dense_cost_matrix(monkeypatch):
    geometries = []

    def fake_solve(geometry, **kwargs):
        geometries.append((geometry, kwargs))
        return SimpleNamespace(reg_ot_cost=jnp.asarray(1.0))

    class NoDenseGeometry:
        name = "squared_euclidean"

        def cost_matrix(self, source, target):
            raise AssertionError("dense cost matrix must not be constructed")

    monkeypatch.setattr(transport.linear, "solve", fake_solve)
    source = jnp.zeros((10_000, 2))
    target = jnp.ones((10_000, 2))
    transport.sinkhorn_divergence(
        source,
        target,
        SinkhornConfig(epsilon=0.1, max_iterations=20),
        endpoint_geometry=NoDenseGeometry(),
        online_batch_size=1_024,
    )
    assert len(geometries) == 3
    assert all(geometry.is_online for geometry, _ in geometries)
    assert all(geometry.batch_size == 1_024 for geometry, _ in geometries)
    assert all(kwargs["lse_mode"] is True for _, kwargs in geometries)
