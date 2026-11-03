"""Independent neural momenta for multiple shooting."""

from __future__ import annotations

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax import random


class MomentumMLP(nnx.Module):
    def __init__(self, dim: int, width: int, depth: int, *, rngs: nnx.Rngs):
        self.layers = nnx.List()
        in_dim = int(dim)
        for _ in range(int(depth)):
            self.layers.append(
                nnx.Linear(
                    in_dim,
                    int(width),
                    rngs=rngs,
                    kernel_init=nnx.initializers.xavier_normal(),
                )
            )
            in_dim = int(width)
        self.output = nnx.Linear(
            in_dim,
            int(dim),
            rngs=rngs,
            kernel_init=nnx.initializers.xavier_normal(),
        )

    def __call__(self, x):
        value = x
        for layer in self.layers:
            value = jax.nn.selu(layer(value))
        return self.output(value)


class SegmentedMomentumMLP(nnx.Module):
    """One independently parameterized momentum network per shooting interval."""

    def __init__(
        self, dim: int, width: int, depth: int, num_segments: int, *, rngs: nnx.Rngs
    ):
        self.dim = int(dim)
        self.num_segments = int(num_segments)
        keys = random.split(rngs(), self.num_segments)
        self.segment_nets = nnx.List(
            [
                MomentumMLP(dim, width, depth, rngs=nnx.Rngs(keys[index]))
                for index in range(self.num_segments)
            ]
        )

    @staticmethod
    def _normalize_time(t, batch_size: int, dtype):
        t = jnp.asarray(t, dtype=dtype)
        if t.ndim == 0:
            t = jnp.full((batch_size,), t, dtype=dtype)
        elif t.ndim == 2 and t.shape[-1] == 1:
            t = t[:, 0]
        if t.ndim != 1 or t.shape[0] != batch_size:
            raise ValueError("time must be scalar, (B,), or (B, 1)")
        return jnp.clip(t, 0.0, 1.0)

    def momentum_for_segment(self, x, segment: int):
        return self.segment_nets[int(segment)](x)

    def momentum_at(self, x, t):
        t = self._normalize_time(t, x.shape[0], x.dtype)
        indices = jnp.minimum(
            jnp.floor(t * self.num_segments).astype(jnp.int32), self.num_segments - 1
        )
        branches = tuple(
            lambda x_i, index=index: self.segment_nets[index](x_i[None])[0]
            for index in range(self.num_segments)
        )
        return jax.vmap(lambda x_i, i: jax.lax.switch(i, branches, x_i))(x, indices)

    def __call__(self, x, t):
        return self.momentum_at(x, t)


class MomentumBodyMLP(nnx.Module):
    """Shared state encoder for the multi-head momentum architecture."""

    def __init__(self, dim: int, width: int, depth: int, *, rngs: nnx.Rngs):
        self.layers = nnx.List()
        in_dim = int(dim)
        for _ in range(int(depth)):
            self.layers.append(
                nnx.Linear(
                    in_dim,
                    int(width),
                    rngs=rngs,
                    kernel_init=nnx.initializers.xavier_normal(),
                )
            )
            in_dim = int(width)

    def __call__(self, x):
        value = x
        for layer in self.layers:
            value = jax.nn.silu(layer(value))
        return value


class MomentumHeadMLP(nnx.Module):
    """One shooting-interval head operating on a shared latent representation."""

    def __init__(
        self,
        latent_dim: int,
        width: int,
        depth: int,
        output_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        self.layers = nnx.List()
        in_dim = int(latent_dim)
        for _ in range(int(depth)):
            self.layers.append(
                nnx.Linear(
                    in_dim,
                    int(width),
                    rngs=rngs,
                    kernel_init=nnx.initializers.xavier_normal(),
                )
            )
            in_dim = int(width)
        self.output = nnx.Linear(
            in_dim,
            int(output_dim),
            rngs=rngs,
            kernel_init=nnx.initializers.xavier_normal(),
        )

    def __call__(self, latent):
        value = latent
        for layer in self.layers:
            value = jax.nn.silu(layer(value))
        return self.output(value)


class MultiHeadMomentumMLP(nnx.Module):
    """A shared state encoder followed by one momentum head per shooting interval."""

    def __init__(
        self,
        dim: int,
        body_width: int,
        body_depth: int,
        head_width: int,
        head_depth: int,
        num_segments: int,
        *,
        rngs: nnx.Rngs,
    ):
        self.dim = int(dim)
        self.num_segments = int(num_segments)
        keys = random.split(rngs(), self.num_segments + 1)
        self.body = MomentumBodyMLP(
            dim,
            body_width,
            body_depth,
            rngs=nnx.Rngs(keys[0]),
        )
        self.heads = nnx.List(
            [
                MomentumHeadMLP(
                    body_width,
                    head_width,
                    head_depth,
                    dim,
                    rngs=nnx.Rngs(keys[index + 1]),
                )
                for index in range(self.num_segments)
            ]
        )

    @staticmethod
    def _normalize_time(t, batch_size: int, dtype):
        return SegmentedMomentumMLP._normalize_time(t, batch_size, dtype)

    def momentum_for_segment(self, x, segment: int):
        return self.heads[int(segment)](self.body(x))

    def momentum_at(self, x, t):
        t = self._normalize_time(t, x.shape[0], x.dtype)
        indices = jnp.minimum(
            jnp.floor(t * self.num_segments).astype(jnp.int32), self.num_segments - 1
        )
        latent = self.body(x)
        branches = tuple(
            lambda latent_i, index=index: self.heads[index](latent_i[None])[0]
            for index in range(self.num_segments)
        )
        return jax.vmap(lambda latent_i, i: jax.lax.switch(i, branches, latent_i))(
            latent, indices
        )

    def __call__(self, x, t):
        return self.momentum_at(x, t)
