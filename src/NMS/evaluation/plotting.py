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


@dataclass(frozen=True)
class _ShootingFieldData:
    grid_x: np.ndarray
    grid_y: np.ndarray
    velocity_x: np.ndarray
    velocity_y: np.ndarray
    speed: np.ndarray
    potential: np.ndarray
    particles: np.ndarray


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
    if not np.isfinite(lo) or not np.isfinite(hi) or np.isclose(lo, hi):
        lo, hi = finite.min(), finite.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or not hi > lo:
        return None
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


def plot_training_loss(history):
    """Plot the total training loss and its weighted objective components."""

    names = ("loss", "action", "terminal_penalty", "momentum_penalty")
    values = {name: np.asarray(history.get(name, ()), dtype=float) for name in names}
    lengths = {name: len(series) for name, series in values.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"training loss histories must have matching lengths; got {lengths}")

    steps = np.arange(1, lengths["loss"] + 1)
    with plt.rc_context(PUBLICATION_STYLE):
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(PUBLICATION_FIGSIZE[0], 1.45 * PUBLICATION_FIGSIZE[1]),
            constrained_layout=True,
            sharex=True,
        )
        total_ax, component_ax = axes
        total_ax.plot(steps, values["loss"], color="black", label="total loss")
        total_ax.set_ylabel("loss")
        _style_axis(total_ax, title="Training objective")
        _style_legend(total_ax)

        component_ax.plot(steps, values["action"], label="action")
        component_ax.plot(
            steps,
            values["terminal_penalty"],
            label="weighted Sinkhorn penalty",
        )
        component_ax.plot(
            steps,
            values["momentum_penalty"],
            label="weighted momentum penalty",
        )
        component_ax.axhline(0.0, color="0.35", linewidth=0.8, alpha=0.6)
        component_ax.set_xlabel("optimizer step")
        component_ax.set_ylabel("objective contribution")
        _style_axis(component_ax)
        _style_legend(component_ax)
        return fig, axes


def _normalize_field_projections(projections, default, dim):
    if projections is None:
        if default is None:
            raise ValueError("projections are required when steering.projection is None")
        projections = (default,)
    elif len(projections) == 2 and all(np.isscalar(index) for index in projections):
        projections = (projections,)
    projections = tuple(tuple(int(index) for index in projection) for projection in projections)
    for projection in projections:
        _projection_indices(projection, dim)
    if not projections:
        raise ValueError("projections must be nonempty")
    return projections


def _field_contexts(states, max_contexts):
    states = jnp.asarray(states)
    count = states.shape[0]
    if count <= max_contexts:
        return states
    indices = np.linspace(0, count - 1, max_contexts, dtype=int)
    return states[jnp.asarray(indices)]


def _shared_field_domain(segment_positions, projections):
    boundary_states = jnp.asarray(segment_positions)[:, 0]
    points = jnp.concatenate(
        [
            boundary_states[..., jnp.asarray(projection)].reshape((-1, 2))
            for projection in projections
        ],
        axis=0,
    )
    low, high = points.min(axis=0), points.max(axis=0)
    padding = jnp.maximum((high - low) * 0.1, 1.0)
    return low - padding, high + padding


def _shooting_field_data(
    steering,
    states,
    time,
    segment,
    projection,
    *,
    grid_size,
    max_contexts,
    bounds=None,
):
    """Evaluate one segment's physical velocity over one projected grid."""

    states = jnp.asarray(states)
    if states.ndim != 2 or not states.shape[0]:
        raise ValueError("shooting-boundary states must be nonempty (batch, dim)")
    dim = states.shape[-1]
    i, j = _projection_indices(projection, dim)
    low, high = (
        _projected_domain((states,), projection, dim)
        if bounds is None
        else tuple(jnp.asarray(bound) for bound in bounds)
    )
    grid_x, grid_y = jnp.meshgrid(
        jnp.linspace(low[0], high[0], grid_size),
        jnp.linspace(low[1], high[1], grid_size),
        indexing="xy",
    )
    grid = jnp.stack((grid_x.ravel(), grid_y.ravel()), axis=-1)

    if dim == 2 and {i, j} == {0, 1}:
        inputs = jnp.zeros((grid.shape[0], dim), dtype=states.dtype)
        inputs = inputs.at[:, i].set(grid[:, 0]).at[:, j].set(grid[:, 1])
        context_count = 1
    else:
        contexts = _field_contexts(states, max_contexts)
        inputs = jnp.broadcast_to(
            contexts[None, :, :], (grid.shape[0], contexts.shape[0], dim)
        )
        inputs = inputs.at[:, :, i].set(grid[:, None, 0])
        inputs = inputs.at[:, :, j].set(grid[:, None, 1])
        context_count = contexts.shape[0]
        inputs = inputs.reshape((-1, dim))

    momentum = steering.model.momentum_for_segment(inputs, segment)
    velocity = steering.drift(time, inputs) + jnp.einsum(
        "...ij,...j->...i", steering.controlled_metric(time, inputs), momentum
    )
    potential = steering.potential.external_value(inputs)
    velocity = velocity.reshape((grid.shape[0], context_count, dim)).mean(axis=1)
    potential = potential.reshape((grid.shape[0], context_count)).mean(axis=1)
    projected_velocity = velocity[:, jnp.asarray((i, j))]
    speed = jnp.linalg.norm(projected_velocity, axis=-1)
    grid_shape = grid_x.shape
    particles = states[:, jnp.asarray((i, j))]
    return _ShootingFieldData(
        grid_x=_as_numpy(grid_x),
        grid_y=_as_numpy(grid_y),
        velocity_x=_as_numpy(projected_velocity[:, 0].reshape(grid_shape)),
        velocity_y=_as_numpy(projected_velocity[:, 1].reshape(grid_shape)),
        speed=_as_numpy(speed.reshape(grid_shape)),
        potential=_as_numpy(potential.reshape(grid_shape)),
        particles=_as_numpy(particles),
    )


def _draw_field_potential(ax, field):
    finite = field.potential[np.isfinite(field.potential)]
    if not finite.size or np.allclose(finite, finite[0]):
        return False
    low, high = np.percentile(finite, (2, 98))
    if not np.isfinite(low) or not np.isfinite(high) or np.isclose(low, high):
        low, high = finite.min(), finite.max()
    if not np.isfinite(low) or not np.isfinite(high) or not high > low:
        return False
    ax.contour(
        field.grid_x,
        field.grid_y,
        field.potential,
        levels=np.linspace(low, high, 8),
        colors="0.35",
        linewidths=0.7,
        alpha=0.8,
    )
    return True


def _momentum_comparison_data(trajectory, n_particles=None):
    left = jnp.asarray(trajectory.boundary_momentum_left)
    right = jnp.asarray(trajectory.boundary_momentum_right)
    positions = jnp.asarray(trajectory.segment_positions)[1:, 0]
    times = jnp.asarray(trajectory.segment_times)[1:, 0]
    if left.shape != right.shape:
        raise ValueError("boundary momentum arrays must have matching shapes")
    if left.ndim != 3 or positions.ndim != 3 or times.ndim != 1:
        raise ValueError("trajectory boundary arrays have invalid shapes")
    if left.shape[0] != positions.shape[0] or times.shape[0] != left.shape[0]:
        raise ValueError("trajectory boundary arrays do not match internal segments")
    if left.shape[1:] != positions.shape[1:]:
        raise ValueError("boundary momentum and position shapes do not match")
    count = left.shape[1]
    if n_particles is None:
        resolved = count
    else:
        resolved = min(int(n_particles), count)
        if resolved <= 0:
            raise ValueError("n_particles must be positive")
    indices = jnp.asarray(np.linspace(0, count - 1, resolved, dtype=int))
    return times, positions[:, indices], left[:, indices], right[:, indices], indices


def _momentum_comparison_domain(positions, projections):
    points = jnp.concatenate(
        [
            positions[..., jnp.asarray(projection)].reshape((-1, 2))
            for projection in projections
        ],
        axis=0,
    )
    low, high = points.min(axis=0), points.max(axis=0)
    padding = jnp.maximum((high - low) * 0.1, 1.0)
    return low - padding, high + padding


def plot_momentum_comparisons(
    trajectory,
    *,
    projections,
    projection_labels=None,
    n_particles=None,
):
    """Overlay ODE-arrival and predicted momentum at internal boundaries."""

    times, positions, ode_momentum, predicted_momentum, _ = _momentum_comparison_data(
        trajectory, n_particles
    )
    projections = _normalize_field_projections(projections, None, positions.shape[-1])
    if projection_labels is None:
        projection_labels = (None,) * len(projections)
    else:
        projection_labels = tuple(str(label) for label in projection_labels)
        if len(projection_labels) != len(projections):
            raise ValueError("projection_labels must match projections")
    if not len(times):
        return {}

    low, high = _momentum_comparison_domain(positions, projections)
    extent = float(jnp.max(high - low))
    maximum = float(
        jnp.max(
            jnp.linalg.norm(
                jnp.concatenate((ode_momentum, predicted_momentum), axis=1), axis=-1
            )
        )
    )
    scale = maximum / max(0.18 * extent, 1e-6) if maximum > 0.0 else 1.0
    figures = {}
    with plt.rc_context(PUBLICATION_STYLE):
        for boundary, _time in enumerate(times):
            panel_count = len(projections)
            fig, axes = plt.subplots(
                1,
                panel_count,
                figsize=(PUBLICATION_FIGSIZE[0] * panel_count, PUBLICATION_FIGSIZE[1]),
                constrained_layout=True,
                squeeze=True,
            )
            axes_array = np.atleast_1d(axes)
            for axis, projection, label in zip(
                axes_array, projections, projection_labels, strict=True
            ):
                i, j = projection
                points = _as_numpy(positions[boundary][:, (i, j)])
                ode = _as_numpy(ode_momentum[boundary][:, (i, j)])
                predicted = _as_numpy(predicted_momentum[boundary][:, (i, j)])
                # Quiver does not draw zero-length vectors and dense particle
                # ensembles can make coincident arrows visually indistinguishable.
                # Keep every selected particle visible at its exact position,
                # while translucent arrows reveal overlapping momenta.
                axis.scatter(
                    points[:, 0],
                    points[:, 1],
                    s=5.0,
                    color="0.2",
                    alpha=0.28,
                    linewidths=0.0,
                    label="particles",
                    zorder=1,
                )
                axis.quiver(
                    points[:, 0],
                    points[:, 1],
                    ode[:, 0],
                    ode[:, 1],
                    color="tab:blue",
                    alpha=0.58,
                    angles="xy",
                    scale_units="xy",
                    scale=scale,
                    pivot="tail",
                    label="ODE momentum",
                    zorder=2,
                )
                axis.quiver(
                    points[:, 0],
                    points[:, 1],
                    predicted[:, 0],
                    predicted[:, 1],
                    color="tab:orange",
                    alpha=0.58,
                    angles="xy",
                    scale_units="xy",
                    scale=scale,
                    pivot="tail",
                    label="predicted momentum",
                    zorder=3,
                )
                axis.set_xlim(float(low[0]), float(high[0]))
                axis.set_ylim(float(low[1]), float(high[1]))
                axis.set_aspect("equal", adjustable="box")
                _set_labels(axis, projection, None)
                _style_axis(axis, title=label)
                _style_legend(axis)
            boundary_number = boundary + 1
            fig.suptitle(
                f"Momentum comparison at shooting boundary {boundary_number} "
                f"(n={points.shape[0]})"
            )
            figures[boundary_number] = (fig, axes)
    return figures


def plot_momentum_discrepancy(trajectory, *, n_particles=None, ax=None):
    """Plot mean full-state momentum discrepancy at internal boundaries."""

    times, _, ode_momentum, predicted_momentum, _ = _momentum_comparison_data(
        trajectory, n_particles
    )
    discrepancy = jnp.linalg.norm(ode_momentum - predicted_momentum, axis=-1).mean(axis=1)
    with plt.rc_context(PUBLICATION_STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=PUBLICATION_FIGSIZE, constrained_layout=True)
        ax.plot(
            _as_numpy(times),
            _as_numpy(discrepancy),
            marker="o",
            label=r"$E\|\delta_k\|$",
        )
        ax.set_xlabel("shooting boundary time")
        ax.set_ylabel(r"$E\|\delta_k\|$")
        _style_axis(ax)
        if len(times):
            _style_legend(ax)
        else:
            ax.text(
                0.5,
                0.5,
                "no internal shooting boundaries",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        return ax.figure, ax


def plot_shooting_network_fields(
    steering,
    trajectory,
    *,
    projections=None,
    projection_labels=None,
    grid_size=25,
    max_contexts=128,
):
    """Plot each shooting network's physical velocity on projected state grids.

    Omitted state coordinates are retained from shooting-boundary particle
    contexts, and their resulting velocities are averaged at every grid point.
    The returned mapping is ordered by shooting-segment index and never saves or
    displays figures.
    """

    grid_size, max_contexts = int(grid_size), int(max_contexts)
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")
    if max_contexts <= 0:
        raise ValueError("max_contexts must be positive")

    segment_positions = jnp.asarray(trajectory.segment_positions)
    segment_times = jnp.asarray(trajectory.segment_times)
    if segment_positions.ndim != 4 or not all(segment_positions.shape[:3]):
        raise ValueError(
            "trajectory.segment_positions must be nonempty "
            "(segment, time, batch, dim)"
        )
    if segment_times.ndim != 2 or segment_times.shape[:2] != segment_positions.shape[:2]:
        raise ValueError("trajectory.segment_times must match segment positions")
    segment_count = segment_positions.shape[0]
    if segment_count != int(steering.model.num_segments):
        raise ValueError("trajectory segments do not match the shooting model")

    dim = segment_positions.shape[-1]
    projections = _normalize_field_projections(
        projections, getattr(steering, "projection", None), dim
    )
    if projection_labels is None:
        projection_labels = (None,) * len(projections)
    else:
        projection_labels = tuple(str(label) for label in projection_labels)
        if len(projection_labels) != len(projections):
            raise ValueError("projection_labels must match projections")

    shared_bounds = _shared_field_domain(segment_positions, projections)
    fields = {}
    for segment in range(segment_count):
        states = segment_positions[segment, 0]
        time = segment_times[segment, 0]
        fields[segment] = tuple(
            _shooting_field_data(
                steering,
                states,
                time,
                segment,
                projection,
                grid_size=grid_size,
                max_contexts=max_contexts,
                bounds=shared_bounds,
            )
            for projection in projections
        )

    finite_speeds = np.concatenate(
        [field.speed[np.isfinite(field.speed)] for group in fields.values() for field in group]
    )
    speed_max = float(finite_speeds.max()) if finite_speeds.size else 0.0
    norm = plt.Normalize(0.0, speed_max if speed_max > 0.0 else 1.0)
    cmap = plt.get_cmap(TIME_COLORMAP)
    figures = {}
    with plt.rc_context(PUBLICATION_STYLE):
        for segment, group in fields.items():
            panel_count = len(group)
            fig, axes = plt.subplots(
                1,
                panel_count,
                figsize=(PUBLICATION_FIGSIZE[0] * panel_count, PUBLICATION_FIGSIZE[1]),
                constrained_layout=True,
                squeeze=True,
            )
            axes_array = np.atleast_1d(axes)
            for ax, field, projection, label in zip(
                axes_array, group, projections, projection_labels, strict=True
            ):
                denominator = np.where(field.speed > 0.0, field.speed, 1.0)
                ax.quiver(
                    field.grid_x,
                    field.grid_y,
                    field.velocity_x / denominator,
                    field.velocity_y / denominator,
                    field.speed,
                    cmap=cmap,
                    norm=norm,
                    angles="xy",
                    scale_units="xy",
                    pivot="tail",
                )
                _draw_field_potential(ax, field)
                ax.scatter(
                    *field.particles.T,
                    s=PUBLICATION_TRAJECTORY_MARKER_SIZE,
                    c="black",
                    alpha=0.45,
                    linewidths=0,
                    label="particles",
                )
                _set_labels(ax, projection, None)
                _style_axis(ax, title=label)
                ax.set_aspect("equal", adjustable="datalim")
            scalar_mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            scalar_mappable.set_array([])
            fig.colorbar(scalar_mappable, ax=list(axes_array), label="speed")
            time = float(_as_numpy(segment_times[segment, 0]))
            fig.suptitle(f"Shooting network {segment} at t={time:.3f}")
            figures[segment] = (fig, axes)
    return figures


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
