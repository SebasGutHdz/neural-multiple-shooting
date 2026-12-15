"""Physics for paired states (theta1, x11, x12, theta2, x21, x22).

Each sample is one robot pair with controls (v1, omega1, v2, omega2).
For robot i, theta_dot = omega, x_dot = v*cos(theta), y_dot = v*sin(theta).
The action subtracts the composed potential: negative coefficients on the
nonnegative obstacle and repulsion primitives therefore produce positive
costs. The configured entropy term sums independent spatial marginals for the
two robots.
Training and continuation belong to the training layer, not these primitives.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import nn, random


class TwoUnicycleControl:
    """Control matrix for the paired state and (v1, omega1, v2, omega2)."""

    is_constant = False

    def __call__(self, t, x):
        del t
        x = jnp.asarray(x)
        if x.ndim == 0 or x.shape[-1] != 6:
            raise ValueError("TwoUnicycleControl requires final dimension 6")
        theta1, theta2 = x[..., 0], x[..., 3]
        zero = jnp.zeros_like(theta1)
        one = jnp.ones_like(theta1)
        return jnp.stack(
            (
                jnp.stack((zero, one, zero, zero), axis=-1),
                jnp.stack((jnp.cos(theta1), zero, zero, zero), axis=-1),
                jnp.stack((jnp.sin(theta1), zero, zero, zero), axis=-1),
                jnp.stack((zero, zero, zero, one), axis=-1),
                jnp.stack((zero, zero, jnp.cos(theta2), zero), axis=-1),
                jnp.stack((zero, zero, jnp.sin(theta2), zero), axis=-1),
            ),
            axis=-2,
        )


class TwoUnicycleControlMetric:
    """Positive metric diag(1, alpha_heading, 1, alpha_heading).

    Kinetic action is one half of u.T @ R @ u, with controls ordered as
    (v1, omega1, v2, omega2).
    """

    is_constant = True

    def __init__(self, alpha_heading: float = 1.0):
        self.alpha_heading = float(alpha_heading)
        if self.alpha_heading <= 0.0:
            raise ValueError("alpha_heading must be positive")

    def __call__(self, t, x):
        del t
        x = jnp.asarray(x)
        diagonal = jnp.asarray(
            (1.0, self.alpha_heading, 1.0, self.alpha_heading), dtype=x.dtype
        )
        matrix = jnp.diag(diagonal)
        return jnp.broadcast_to(matrix, x.shape[:-1] + matrix.shape)


class TwoUnicycleEndpointGeometry:
    """Squared product geometry on two copies of S1 x R2.

    Endpoint displacement wraps both heading differences to the principal
    angle before summing all six squared coordinates in the transport cost.
    """

    name = "two_unicycle_s1_r2"

    @staticmethod
    def _validate(value, name):
        value = jnp.asarray(value)
        if value.ndim != 2 or value.shape[-1] != 6:
            raise ValueError(f"{name} must have shape (batch, 6); got {value.shape}")
        return value

    def pairwise_displacement(self, source, target):
        source = self._validate(source, "source")
        target = self._validate(target, "target")
        raw = target[None, :, :] - source[:, None, :]
        for index in (0, 3):
            wrapped = jnp.arctan2(jnp.sin(raw[..., index]), jnp.cos(raw[..., index]))
            raw = raw.at[..., index].set(wrapped)
        return raw

    def cost_matrix(self, source, target):
        return jnp.sum(self.pairwise_displacement(source, target) ** 2, axis=-1)


def sample_two_unicycle_product_disk(
    key,
    n: int,
    *,
    centers: Sequence[Sequence[float]],
    radius_xy: float = 0.4,
    theta_half_width: float = 0.12,
):
    """Sample an independent heading interval and positional disk per agent."""

    centers = jnp.asarray(centers, dtype=jnp.float32)
    if centers.shape != (2, 3):
        raise ValueError("two-unicycle centers must have shape (2, 3)")
    if radius_xy <= 0.0 or theta_half_width <= 0.0:
        raise ValueError("radius_xy and theta_half_width must be positive")
    keys = random.split(key, 6)
    agents = []
    for agent in range(2):
        theta = centers[agent, 0] + random.uniform(
            keys[3 * agent], (n,), minval=-theta_half_width, maxval=theta_half_width
        )
        angle = random.uniform(
            keys[3 * agent + 1], (n,), minval=0.0, maxval=2.0 * jnp.pi
        )
        radius = radius_xy * jnp.sqrt(random.uniform(keys[3 * agent + 2], (n,)))
        xy = centers[agent, 1:] + jnp.stack(
            (radius * jnp.cos(angle), radius * jnp.sin(angle)), axis=-1
        )
        agents.append(jnp.concatenate((theta[:, None], xy), axis=-1))
    return jnp.concatenate(agents, axis=-1)


class TwoUnicycleGaussianObstacle:
    """Nonnegative softplus obstacles summed over both robots and all centers.

    Use a negative composition coefficient to penalize obstacle proximity in
    kinetic action minus potential action; ``grad`` differentiates this value.
    """

    def __init__(
        self,
        centers: Sequence[Sequence[float]] = ((3.5, 0.0), (3.5, 2.0)),
        radius: float = 0.5,
        sharpness: float = 100.0,
    ):
        self.centers = jnp.asarray(centers, dtype=jnp.float32)
        self.radius = float(radius)
        self.sharpness = float(sharpness)
        if self.centers.ndim != 2 or self.centers.shape[1] != 2:
            raise ValueError("obstacle centers must have shape (count, 2)")
        if self.radius <= 0.0 or self.sharpness <= 0.0:
            raise ValueError("radius and sharpness must be positive")

    def __call__(self, x):
        x = jnp.asarray(x)
        if x.shape[-1] != 6:
            raise ValueError("two-unicycle obstacles require final dimension 6")
        positions = jnp.stack((x[..., 1:3], x[..., 4:6]), axis=-2)
        distances = jnp.linalg.norm(
            positions[..., :, None, :] - self.centers,
            axis=-1,
        )
        return jnp.sum(
            nn.softplus((self.radius - distances) * self.sharpness),
            axis=(-2, -1),
        )

    def grad(self, x):
        return jax.grad(lambda value: jnp.sum(self(value)))(jnp.asarray(x))


class TwoUnicycleGaussianRepulsion:
    """Nonnegative proximity bump between randomly coupled robot batches.

    The first robot in each sample is paired with a keyed random permutation
    of the second robot batch. A negative composition coefficient makes
    proximity costly in the action; ``grad`` differentiates the same bump with
    respect to both robot positions.
    """

    def __init__(self, sigma: float = 0.35):
        self.sigma = float(sigma)
        if self.sigma <= 0.0:
            raise ValueError("interaction sigma must be positive")

    def __call__(self, x, *, key):
        x = jnp.asarray(x)
        if x.shape[-1] != 6:
            raise ValueError("two-unicycle repulsion requires final dimension 6")
        paired = x[random.permutation(key, x.shape[0])]
        delta = x[..., 1:3] - paired[..., 4:6]
        return jnp.exp(-0.5 * jnp.sum(delta**2, axis=-1) / self.sigma**2)

    def grad(self, x, *, key):
        return jax.grad(lambda value: jnp.sum(self(value, key=key)))(jnp.asarray(x))
