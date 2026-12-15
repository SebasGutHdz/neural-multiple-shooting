"""State-wise (linear-in-density) potential energies."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import nn

from .two_unicycle import TwoUnicycleGaussianObstacle


class DifferentiablePotential:
    def grad(self, x):
        return jax.grad(lambda value: jnp.sum(self(value)))(jnp.asarray(x))


class ZeroPotential(DifferentiablePotential):
    def __call__(self, x):
        x = jnp.asarray(x)
        return jnp.zeros(x.shape[:-1], dtype=x.dtype)


class STunnelObstacle(DifferentiablePotential):
    def __init__(
        self,
        a: float = 20.0,
        b: float = 1.0,
        c: float = 90.0,
        centers: Sequence[Sequence[float]] = ((5.0, 6.0), (-5.0, -6.0)),
    ):
        self.a, self.b, self.c = float(a), float(b), float(c)
        self.centers = jnp.asarray(centers)

    def __call__(self, x):
        x = jnp.asarray(x)
        if x.shape[-1] != 2:
            raise ValueError("S-tunnel potential requires two-dimensional states")
        dx = x[..., None, 0] - self.centers[:, 0]
        dy = x[..., None, 1] - self.centers[:, 1]
        return jnp.sum(nn.softplus(self.c - self.a * dx**2 - self.b * dy**2), axis=-1)


class VNeckObstacle(DifferentiablePotential):
    def __init__(self, c_squared: float = 0.36, x_coefficient: float = 2.0):
        self.c_squared = float(c_squared)
        self.x_coefficient = float(x_coefficient)

    def __call__(self, x):
        x = jnp.asarray(x)
        if x.shape[-1] != 2:
            raise ValueError("V-neck potential requires two-dimensional states")
        margin = self.x_coefficient * x[..., 0] ** 2 - x[..., 1] ** 2 + self.c_squared
        return nn.softplus(-margin)


class GMMObstacle(DifferentiablePotential):
    def __init__(
        self,
        centers: Sequence[Sequence[float]] = ((6.0, 6.0), (6.0, -6.0), (-6.0, -6.0)),
        radius: float = 1.5,
        sharpness: float = 100.0,
    ):
        self.centers = jnp.asarray(centers)
        self.radius = float(radius)
        self.sharpness = float(sharpness)

    def __call__(self, x):
        distances = jnp.linalg.norm(jnp.asarray(x)[..., None, :] - self.centers, axis=-1)
        return jnp.sum(nn.softplus((self.radius - distances) * self.sharpness), axis=-1)


class GaussianMixtureObstacle(DifferentiablePotential):
    """Unnormalized Gaussian obstacle bumps centered at fixed states."""

    def __init__(
        self,
        centers: Sequence[Sequence[float]],
        sigma: float = 0.75,
        amplitude: float = 1.0,
    ):
        centers = jnp.asarray(centers)
        if centers.ndim != 2 or centers.shape[0] == 0 or centers.shape[1] == 0:
            raise ValueError("Gaussian-mixture centers must have shape (count, dim)")
        if sigma <= 0.0:
            raise ValueError("Gaussian-mixture sigma must be positive")
        if amplitude < 0.0:
            raise ValueError("Gaussian-mixture amplitude must be nonnegative")
        self.centers = centers
        self.sigma = float(sigma)
        self.amplitude = float(amplitude)

    def __call__(self, x):
        x = jnp.asarray(x)
        if x.ndim == 0 or x.shape[-1] != self.centers.shape[-1]:
            raise ValueError(
                "Gaussian-mixture states must have final dimension "
                f"{self.centers.shape[-1]}"
            )
        centers = self.centers.astype(x.dtype)
        squared_distance = jnp.sum((x[..., None, :] - centers) ** 2, axis=-1)
        return self.amplitude * jnp.sum(
            jnp.exp(-0.5 * squared_distance / self.sigma**2), axis=-1
        )


class SmoothCoulombPotential(DifferentiablePotential):
    def __init__(
        self,
        charges: Sequence[float],
        softening_epsilon: float = 0.01,
        coulomb_constant: float = 1.0,
        particle_dim: int = 2,
    ):
        self.charges = jnp.asarray(charges)
        self.softening_epsilon = float(softening_epsilon)
        self.coulomb_constant = float(coulomb_constant)
        self.particle_dim = int(particle_dim)

    def __call__(self, x):
        x = jnp.asarray(x)
        count = int(self.charges.shape[0])
        particles = x.reshape(x.shape[:-1] + (count, self.particle_dim))
        value = jnp.zeros(x.shape[:-1], dtype=x.dtype)
        for i in range(count):
            for j in range(i + 1, count):
                distance = jnp.sqrt(
                    jnp.sum((particles[..., i, :] - particles[..., j, :]) ** 2, axis=-1)
                    + self.softening_epsilon**2
                )
                value += self.coulomb_constant * self.charges[i] * self.charges[j] / distance
        return value


class FixedCenterThreeBodyPotential(DifferentiablePotential):
    def __init__(
        self,
        gravitational_constant: float = 100.0,
        center_mass: float = 100.0,
        moving_mass: float = 1.0,
        fixed_position: Sequence[float] = (0.0, 0.0),
        softening_epsilon: float = 0.01,
    ):
        self.gravitational_constant = float(gravitational_constant)
        self.center_mass = float(center_mass)
        self.moving_mass = float(moving_mass)
        self.fixed_position = jnp.asarray(fixed_position)
        self.softening_epsilon = float(softening_epsilon)

    def __call__(self, x):
        x = jnp.asarray(x)
        if x.shape[-1] != 4:
            raise ValueError("fixed-center three-body states must flatten two 2D particles")
        particles = x.reshape(x.shape[:-1] + (2, 2))
        q1, q2 = particles[..., 0, :], particles[..., 1, :]
        eps2 = self.softening_epsilon**2
        coefficient = -self.gravitational_constant * self.center_mass
        center_1 = coefficient / jnp.sqrt(jnp.sum((q1 - self.fixed_position) ** 2, axis=-1) + eps2)
        center_2 = coefficient / jnp.sqrt(jnp.sum((q2 - self.fixed_position) ** 2, axis=-1) + eps2)
        pair = (
            -self.gravitational_constant
            * self.moving_mass
            / jnp.sqrt(jnp.sum((q1 - q2) ** 2, axis=-1) + eps2)
        )
        return center_1 + center_2 + pair


LINEAR_POTENTIALS = {
    "zero": ZeroPotential,
    "stunnel": STunnelObstacle,
    "vneck": VNeckObstacle,
    "gmm_obstacle": GMMObstacle,
    "gaussian_mixture_obstacle": GaussianMixtureObstacle,
    "two_unicycle_gaussian_obstacle": TwoUnicycleGaussianObstacle,
    "coulomb": SmoothCoulombPotential,
    "fixed_center_three_body": FixedCenterThreeBodyPotential,
}


def build_linear_potential(name: str, **kwargs):
    try:
        constructor = LINEAR_POTENTIALS[name]
    except KeyError as error:
        raise ValueError(f"unknown linear potential {name!r}") from error
    return constructor(**kwargs)
