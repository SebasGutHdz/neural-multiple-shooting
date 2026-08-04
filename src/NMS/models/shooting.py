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
