"""Side-effect-free Matplotlib plotting functions."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def _project(values, projection):
    values = np.asarray(values)
    if projection is None:
        if values.shape[-1] != 1:
            raise ValueError("projection is required unless dim == 1")
        return values[..., 0]
    return values[..., list(projection)]


def plot_endpoints(source, target, *, projection=(0, 1), ax=None):
    if ax is None:
        _, ax = plt.subplots()
    source, target = _project(source, projection), _project(target, projection)
    if projection is None:
        ax.hist(source, bins=50, density=True, alpha=0.5, label="source")
        ax.hist(target, bins=50, density=True, alpha=0.5, label="target")
    else:
        ax.scatter(source[:, 0], source[:, 1], s=8, alpha=0.35, label="source")
        ax.scatter(target[:, 0], target[:, 1], s=8, alpha=0.35, label="target")
        ax.set_aspect("equal")
    ax.legend()
    return ax.figure, ax


def plot_flow(trajectory, *, target=None, projection=(0, 1), n_times=5, ax=None):
    if ax is None:
        _, ax = plt.subplots()
    positions = _project(trajectory.positions, projection)
    indices = np.linspace(0, positions.shape[0] - 1, n_times, dtype=int)
    if projection is None:
        for index in indices:
            ax.hist(positions[index], bins=40, density=True, histtype="step", label=f"t={float(trajectory.times[index]):.2f}")
    else:
        for index in indices:
            ax.scatter(positions[index, :, 0], positions[index, :, 1], s=7, alpha=0.25)
        if target is not None:
            projected_target = _project(target, projection)
            ax.scatter(projected_target[:, 0], projected_target[:, 1], s=8, alpha=0.35, label="target")
        ax.set_aspect("equal")
    return ax.figure, ax


def plot_history(history, names=None, *, log_scale=False, ax=None):
    if ax is None:
        _, ax = plt.subplots()
    names = tuple(history) if names is None else tuple(names)
    for name in names:
        if history.get(name):
            ax.plot(history[name], label=name)
    if log_scale:
        ax.set_yscale("log")
    ax.legend()
    return ax.figure, ax
