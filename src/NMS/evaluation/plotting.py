"""Publication-quality plotting for JAX steering evaluations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from NMS.SteeringFunctions.linear_potentials import (
    FixedCenterThreeBodyPotential,
    SmoothCoulombPotential,
    ZeroPotential,
)

TIME_COLORMAP = "autumn"
POTENTIAL_COLORMAP = "viridis"
PUBLICATION_FIGSIZE = (7.2, 5.8)
PUBLICATION_HIST_FIGSIZE = (7.2, 4.8)
PUBLICATION_GIF_FIGSIZE = (8.6, 8.6)
PUBLICATION_DPI = 300
PUBLICATION_TITLE_SIZE = 18
PUBLICATION_TRAJECTORY_MARKER_SIZE = 5
PUBLICATION_TERMINAL_MARKER_SIZE = 10
PUBLICATION_GIF_STATIC_MARKER_SIZE = 10
PUBLICATION_GIF_CURRENT_MARKER_SIZE = 5
PUBLICATION_STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 15,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 14,
    "axes.linewidth": 1.25,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "lines.linewidth": 1.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


@dataclass(frozen=True)
class _ParticlePlotDescriptor:
    n_particles: int
    particle_dim: int


def _as_numpy(value):
    return np.asarray(jax.device_get(value))


def _style_axis(ax, title=None):
    if title:
        ax.set_title(title, pad=10)
    ax.tick_params(axis="both", which="major", width=1.2, length=5.5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.25)


def _style_legend(ax, **kwargs):
    legend = ax.legend(frameon=True, framealpha=0.92, **kwargs)
    if legend:
        legend.get_frame().set_linewidth(0.8)
    return legend


def _projection_indices(projection, dim):
    if projection is None or len(projection) != 2:
        raise ValueError("projection must contain two indices")
    i, j = map(int, projection)
    if i == j or min(i, j) < 0 or max(i, j) >= dim:
        raise ValueError(f"projection {tuple(projection)} is invalid for dim={dim}")
    return i, j


def _project(value, projection):
    value = jnp.asarray(value)
    if projection is None:
        if value.shape[-1] != 1:
            raise ValueError("projection is required unless dim == 1")
        return value[..., 0]
    i, j = _projection_indices(projection, value.shape[-1])
    return value[..., jnp.asarray((i, j))]


def _particle_plot_descriptor(potential, dim=None):
    layouts = []
    for term in getattr(potential, "linear", ()):
        component = getattr(term, "potential", term)
        if isinstance(component, SmoothCoulombPotential):
            layouts.append((int(component.charges.shape[0]), int(component.particle_dim)))
        elif isinstance(component, FixedCenterThreeBodyPotential):
            layouts.append((2, 2))
    if not layouts:
        return None
    if any(layout != layouts[0] for layout in layouts[1:]):
        raise ValueError("linear potential terms define conflicting particle layouts")
    descriptor = _ParticlePlotDescriptor(*layouts[0])
    expected = descriptor.n_particles * descriptor.particle_dim
    if descriptor.particle_dim != 2:
        raise ValueError("particle plotting requires two-dimensional particles")
    if dim is not None and expected != int(dim):
        raise ValueError(f"particle layout requires state dimension {expected}, got {dim}")
    return descriptor


def _reshape_particle_positions(value, descriptor):
    value = jnp.asarray(value)
    expected = descriptor.n_particles * descriptor.particle_dim
    if value.shape[-1] != expected:
        raise ValueError(f"particle plotting expected final dimension {expected}")
    return value.reshape(value.shape[:-1] + (descriptor.n_particles, descriptor.particle_dim))


def _plot_positions(value, projection, descriptor):
    return (
        _reshape_particle_positions(value, descriptor)
        if descriptor
        else _project(value, projection)
    )


def _particle_slot_colors(descriptor, batch_size):
    if descriptor is None:
        return None
    if batch_size < 0:
        raise ValueError("batch_size must be nonnegative")
    palette = np.asarray(plt.get_cmap("tab10").colors)
    colors = palette[np.arange(descriptor.n_particles) % len(palette)]
    return np.tile(colors, (batch_size, 1))


def _particle_color(slot):
    return np.asarray(plt.get_cmap("tab10").colors)[slot % 10]


def _set_labels(ax, projection, descriptor):
    if descriptor:
        ax.set(xlabel="x", ylabel="y")
    elif projection is None:
        ax.set(xlabel="x", ylabel="density")
    else:
        ax.set(xlabel=f"x{projection[0]}", ylabel=f"x{projection[1]}")


def _meaningful_potential(potential):
    return any(
        float(getattr(term, "coefficient", 1.0)) != 0.0
        and not isinstance(getattr(term, "potential", term), ZeroPotential)
        for term in getattr(potential, "linear", ())
    )


def _projected_domain(tensors, projection, dim, descriptor=None):
    arrays = []
    for tensor in tensors:
        if tensor is None or jnp.asarray(tensor).size == 0:
            continue
        value = jnp.asarray(tensor)
        if value.shape[-1] != dim:
            raise ValueError("plot-domain tensors must share a final dimension")
        if descriptor:
            value = _reshape_particle_positions(value, descriptor).reshape((-1, 2))
        else:
            i, j = _projection_indices(projection, dim)
            value = value.reshape((-1, dim))[:, jnp.asarray((i, j))]
        arrays.append(value)
    if not arrays:
        raise ValueError("plot domain requires nonempty data")
    points = jnp.concatenate(arrays)
    low, high = points.min(0), points.max(0)
    pad = jnp.maximum((high - low) * 0.1, 1.0)
    return low - pad, high + pad


def _linear_contour_values(potential, reference, projection, grid_x, grid_y, descriptor):
    reference = jnp.asarray(reference)
    dim = reference.shape[-1]
    center = reference.mean(0)
    grid = jnp.stack((grid_x.ravel(), grid_y.ravel()), -1)
    if not descriptor:
        i, j = _projection_indices(projection, dim)
        points = jnp.broadcast_to(center, (grid.shape[0], dim))
        points = points.at[:, i].set(grid[:, 0]).at[:, j].set(grid[:, 1])
        return potential.external_value(points).reshape(grid_x.shape)
    center = _reshape_particle_positions(center, descriptor)
    values = []
    for slot in range(descriptor.n_particles):
        points = jnp.broadcast_to(
            center, (grid.shape[0], descriptor.n_particles, descriptor.particle_dim)
        )
        points = points.at[:, slot].set(grid)
        values.append(potential.external_value(points.reshape((grid.shape[0], dim))))
    return jnp.stack(values).mean(0).reshape(grid_x.shape)


def _contour_data(potential, reference, projection, tensors, descriptor):
    if not _meaningful_potential(potential):
        return None
    dim = reference.shape[-1]
    low, high = _projected_domain(tensors, projection, dim, descriptor)
    x, y = jnp.linspace(low[0], high[0], 80), jnp.linspace(low[1], high[1], 80)
    grid_x, grid_y = jnp.meshgrid(x, y, indexing="xy")
    values = _as_numpy(
        _linear_contour_values(potential, reference, projection, grid_x, grid_y, descriptor)
    )
    finite = values[np.isfinite(values)]
    if not finite.size or np.allclose(finite, finite[0]):
        return None
    lo, hi = np.percentile(finite, (2, 98))
    return _as_numpy(grid_x), _as_numpy(grid_y), values, np.linspace(lo, hi, 35), low, high


def _draw_contour(ax, data, alpha=0.16):
    if data is None:
        return False
    x, y, values, levels, _, _ = data
    ax.contourf(x, y, values, levels=levels, alpha=alpha, cmap=POTENTIAL_COLORMAP, extend="both")
    ax.contour(x, y, values, levels=levels, colors="0.25", linewidths=0.6, alpha=0.7)
    return True


def _validate(trajectory, reference, n_trajectories, n_times, dpi):
    positions, times, reference = map(
        jnp.asarray, (trajectory.positions, trajectory.times, reference)
    )
    if positions.ndim != 3 or not positions.shape[0] or not positions.shape[1]:
        raise ValueError("trajectory.positions must be nonempty (time, batch, dim)")
    if times.ndim != 1 or len(times) != len(positions):
        raise ValueError("trajectory.times must match trajectory frames")
    if reference.ndim != 2 or reference.shape[-1] != positions.shape[-1]:
        raise ValueError("reference must have shape (batch, trajectory_dim)")
    if jnp.asarray(trajectory.x_initial).shape != positions.shape[1:]:
        raise ValueError("trajectory.x_initial shape does not match positions")
    if jnp.asarray(trajectory.x_final).shape != positions.shape[1:]:
        raise ValueError("trajectory.x_final shape does not match positions")
    if min(int(n_trajectories), int(n_times), int(dpi)) <= 0:
        raise ValueError("n_trajectories, n_times, and dpi must be positive")
    return positions, times, reference


def plot_endpoints(source, target, *, projection=(0, 1), ax=None):
    """Plot endpoint samples and return the figure and axes."""

    with plt.rc_context(PUBLICATION_STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=PUBLICATION_FIGSIZE, constrained_layout=True)
        source, target = map(_as_numpy, (_project(source, projection), _project(target, projection)))
        if projection is None:
            ax.hist(source, bins=50, density=True, alpha=0.5, label=r"$\mu$")
            ax.hist(target, bins=50, density=True, alpha=0.5, label=r"$\nu$")
        else:
            ax.scatter(*source.T, s=8, alpha=0.35, label=r"$\mu$")
            ax.scatter(*target.T, s=8, alpha=0.35, label=r"$\nu$")
            ax.set_aspect("equal", adjustable="datalim")
        _set_labels(ax, projection, None)
        _style_axis(ax)
        _style_legend(ax)
        return ax.figure, ax


def plot_flow(trajectory, *, target=None, projection=(0, 1), n_times=5, ax=None):
    """Plot selected trajectory frames and return the figure and axes."""

    if n_times <= 0:
        raise ValueError("n_times must be positive")
    with plt.rc_context(PUBLICATION_STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=PUBLICATION_FIGSIZE, constrained_layout=True)
        positions = _as_numpy(_project(trajectory.positions, projection))
        times = _as_numpy(trajectory.times)
        indices = np.unique(np.linspace(0, len(positions) - 1, n_times, dtype=int))
        colors = plt.get_cmap(TIME_COLORMAP)(np.linspace(0.15, 0.9, len(indices)))
        for color, index in zip(colors, indices, strict=True):
            label = f"t={times[index]:.2f}"
            if projection is None:
                ax.hist(positions[index], bins=40, density=True, histtype="step", color=color, label=label)
            else:
                ax.scatter(*positions[index].T, s=7, alpha=0.3, color=color, label=label)
        if target is not None and projection is not None:
            ax.scatter(*_as_numpy(_project(target, projection)).T, s=10, alpha=0.45, label=r"$\nu$")
        _set_labels(ax, projection, None)
        _style_axis(ax)
        _style_legend(ax)
        return ax.figure, ax


def plot_history(history, names=None, *, log_scale=False, ax=None):
    """Plot training history and return the figure and axes."""

    with plt.rc_context(PUBLICATION_STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=PUBLICATION_FIGSIZE, constrained_layout=True)
        for name in tuple(history) if names is None else tuple(names):
            if history.get(name):
                ax.plot(history[name], label=name)
        if log_scale:
            ax.set_yscale("log")
        ax.set_xlabel("step")
        _style_axis(ax)
        _style_legend(ax)
        return ax.figure, ax


def save_evaluation_plots(
    trajectory,
    reference,
    *,
    potential,
    projection,
    figures_dir,
    tag="evaluation",
    n_trajectories=40,
    n_times=5,
    dpi=PUBLICATION_DPI,
):
    """Save publication plots for a JAX trajectory and return their paths."""

    positions, times, reference = _validate(
        trajectory, reference, n_trajectories, n_times, dpi
    )
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    count = min(n_trajectories, positions.shape[1])
    positions = positions[:, :count]
    source = jnp.asarray(trajectory.x_initial)[:count]
    generated = jnp.asarray(trajectory.x_final)[:count]
    reference = reference[: min(n_trajectories, len(reference))]
    descriptor = _particle_plot_descriptor(potential, positions.shape[-1])
    plotted = _as_numpy(_plot_positions(positions, projection, descriptor))
    generated_plot = _as_numpy(_plot_positions(generated, projection, descriptor))
    reference_plot = _as_numpy(_plot_positions(reference, projection, descriptor))
    times_np = _as_numpy(times)
    one_dimensional = projection is None and descriptor is None
    paths = {}

    def particle_paths(ax):
        for slot in range(descriptor.n_particles):
            ax.plot(
                plotted[..., slot, 0],
                plotted[..., slot, 1],
                color=_particle_color(slot),
                linewidth=0.75,
                alpha=0.22,
            )

    def endpoints(ax):
        if not descriptor:
            ax.scatter(*generated_plot.T, s=10, alpha=0.75, label=r"$\tilde{\nu}$")
            ax.scatter(*reference_plot.T, s=10, alpha=0.75, label=r"$\nu$")
        else:
            for slot in range(descriptor.n_particles):
                color = _particle_color(slot)
                ax.scatter(*generated_plot[:, slot].T, color=color, s=10, alpha=0.75,
                           label=r"$\tilde{\nu}$" if slot == 0 else None)
                ax.scatter(*reference_plot[:, slot].T, facecolors="none", edgecolors=[color],
                           s=10, alpha=0.9, label=r"$\nu$" if slot == 0 else None)
        _style_legend(ax, ncols=2)

    with plt.rc_context(PUBLICATION_STYLE):
        size = PUBLICATION_HIST_FIGSIZE if one_dimensional else PUBLICATION_FIGSIZE
        fig, ax = plt.subplots(figsize=size, constrained_layout=True)
        if one_dimensional:
            indices = np.unique(np.linspace(0, len(plotted) - 1, n_times, dtype=int))
            colors = plt.get_cmap(TIME_COLORMAP)(np.linspace(0.15, 0.9, len(indices)))
            for color, index in zip(colors, indices, strict=True):
                ax.hist(plotted[index], bins=40, density=True, histtype="step",
                        color=color, label=f"t={times_np[index]:.2f}")
            _style_legend(ax)
        elif descriptor:
            particle_paths(ax)
            endpoints(ax)
        else:
            cmap = plt.get_cmap(TIME_COLORMAP)
            norm = plt.Normalize(float(times_np[0]), float(times_np[-1]))
            ax.scatter(*plotted.reshape((-1, 2)).T,
                       c=np.repeat(times_np, plotted.shape[1]), cmap=cmap, norm=norm,
                       s=PUBLICATION_TRAJECTORY_MARKER_SIZE, alpha=0.55, linewidths=0)
            endpoints(ax)
            fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="t")
        _set_labels(ax, projection, descriptor)
        _style_axis(ax)
        trajectory_path = figures_dir / f"{tag}_trajectories.png"
        fig.savefig(trajectory_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["trajectory_plot"] = trajectory_path

        fig, ax = plt.subplots(figsize=size, constrained_layout=True)
        if one_dimensional:
            ax.hist(generated_plot, bins=50, density=True, alpha=0.55, label=r"$\tilde{\nu}$")
            ax.hist(reference_plot, bins=50, density=True, alpha=0.55, label=r"$\nu$")
            _style_legend(ax)
        else:
            endpoints(ax)
        _set_labels(ax, projection, descriptor)
        _style_axis(ax)
        terminal_path = figures_dir / f"{tag}_terminal.png"
        fig.savefig(terminal_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["terminal_plot"] = terminal_path

        if _meaningful_potential(potential):
            fig, ax = plt.subplots(figsize=size, constrained_layout=True)
            if one_dimensional:
                values = jnp.concatenate((positions.ravel(), reference.ravel()))
                low, high = values.min(), values.max()
                pad = jnp.maximum((high - low) * 0.1, 0.25)
                grid = jnp.linspace(low - pad, high + pad, 400).reshape((-1, 1))
                energy = _as_numpy(potential.external_value(grid))
                useful = np.all(np.isfinite(energy)) and not np.allclose(energy, energy[0])
                if useful:
                    ax.plot(_as_numpy(grid[:, 0]), energy)
                    ax.set(xlabel="x", ylabel="external potential")
            else:
                data = _contour_data(
                    potential, source, projection, (positions, source, generated, reference), descriptor
                )
                useful = _draw_contour(ax, data)
                if useful:
                    particle_paths(ax) if descriptor else ax.scatter(
                        *plotted.reshape((-1, 2)).T, s=5, alpha=0.3, linewidths=0
                    )
                    endpoints(ax)
                    _set_labels(ax, projection, descriptor)
            if useful:
                _style_axis(ax)
                path = figures_dir / f"{tag}_linear_potential.png"
                fig.savefig(path, dpi=dpi, bbox_inches="tight")
                paths["linear_potential_plot"] = path
            plt.close(fig)
    return paths
