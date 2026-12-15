"""JAX-native particle evolution GIF and snapshot rendering."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection

from .plotting import (
    POTENTIAL_COLORMAP,
    PUBLICATION_GIF_CURRENT_MARKER_SIZE,
    PUBLICATION_GIF_FIGSIZE,
    PUBLICATION_GIF_STATIC_MARKER_SIZE,
    PUBLICATION_STYLE,
    TIME_COLORMAP,
    _as_numpy,
    _contour_data,
    _particle_plot_descriptor,
    _particle_slot_colors,
    _plot_positions,
    _projected_domain,
    _set_labels,
    _style_axis,
    _style_legend,
    _validate,
)


def _snapshot_indices(times):
    times = _as_numpy(times)
    targets = np.linspace(float(times[0]), float(times[-1]), 5)
    return [int(np.argmin(np.abs(times - target))) for target in targets]


def _flatten(value):
    return np.asarray(value).reshape((-1, 2))


def _set_projected_limits(ax, low, high):
    ax.set(
        xlim=(low[0], high[0]),
        ylim=(low[1], high[1]),
    )


def _draw_background(ax, data):
    if data is None:
        return []
    x, y, values, levels, _, _ = data
    fill = ax.contourf(
        x, y, values, levels=levels, alpha=0.25, cmap=POTENTIAL_COLORMAP,
        extend="both", zorder=0,
    )
    lines = ax.contour(
        x, y, values, levels=levels, colors="0.20", linewidths=0.8,
        alpha=0.85, zorder=1,
    )
    return [fill, lines]


def save_particle_transition(
    trajectory,
    reference,
    *,
    potential,
    projection,
    output_dir,
    tag="evaluation",
    n_snapshot_trajectories=None,
    n_path_trajectories=100,
    dpi=160,
    potential_background=True,
):
    """Save five time-colored particle clouds and a smaller set of paths."""

    path_request = int(n_path_trajectories)
    snapshot_request = (
        None
        if n_snapshot_trajectories is None
        else int(n_snapshot_trajectories)
    )
    if path_request <= 0 or (snapshot_request is not None and snapshot_request <= 0):
        raise ValueError(
            "n_path_trajectories and n_snapshot_trajectories must be positive"
        )
    positions, times, reference = _validate(
        trajectory,
        reference,
        max(path_request, snapshot_request or 1),
        5,
        dpi,
    )
    descriptor = _particle_plot_descriptor(potential, positions.shape[-1])
    if projection is None and descriptor is None:
        raise ValueError("particle transition plotting requires a 2D projection")

    available = int(positions.shape[1])
    snapshot_count = min(snapshot_request or available, available)
    path_count = min(path_request, available)
    snapshot_positions = positions[:, :snapshot_count]
    path_positions = positions[:, :path_count]
    source = jnp.asarray(trajectory.x_initial)[:snapshot_count]
    generated = jnp.asarray(trajectory.x_final)[:snapshot_count]
    reference = reference[: min(snapshot_count, len(reference))]
    snapshot_plotted = _as_numpy(
        _plot_positions(snapshot_positions, projection, descriptor)
    )
    path_plotted = _as_numpy(_plot_positions(path_positions, projection, descriptor))
    times_np = _as_numpy(times)
    frames = _snapshot_indices(times)
    low, high = _projected_domain(
        (snapshot_positions, source, generated, reference),
        projection,
        snapshot_positions.shape[-1],
        descriptor=descriptor,
    )
    low, high = _as_numpy(low), _as_numpy(high)
    cmap = plt.get_cmap(TIME_COLORMAP)
    norm = plt.Normalize(float(times_np[0]), float(times_np[-1]))
    marker_size = (
        1 if snapshot_count > 1_000 else PUBLICATION_GIF_CURRENT_MARKER_SIZE
    )
    marker_alpha = 0.35 if snapshot_count > 1_000 else 0.9
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    transition_path = output_dir / f"{tag}_transition.png"

    with plt.rc_context(PUBLICATION_STYLE):
        fig, ax = plt.subplots(
            figsize=PUBLICATION_GIF_FIGSIZE,
            constrained_layout=True,
        )
        if potential_background:
            middle_frame = frames[len(frames) // 2]
            data = _contour_data(
                potential,
                snapshot_positions[middle_frame],
                projection,
                (snapshot_positions, source, generated, reference),
                descriptor,
            )
            _draw_background(ax, data)

        path_points = path_plotted.reshape((len(times_np), -1, 2))
        segments = np.stack((path_points[:-1], path_points[1:]), axis=2)
        segment_times = np.repeat(
            0.5 * (times_np[:-1] + times_np[1:]),
            path_points.shape[1],
        )
        paths = LineCollection(
            segments.reshape((-1, 2, 2)),
            cmap=cmap,
            norm=norm,
            linewidths=0.65,
            alpha=0.45,
            zorder=3,
        )
        paths.set_array(segment_times)
        ax.add_collection(paths)

        for frame in frames:
            points = _flatten(snapshot_plotted[frame])
            ax.scatter(
                *points.T,
                color=cmap(norm(float(times_np[frame]))),
                s=marker_size,
                alpha=marker_alpha,
                linewidths=0,
                zorder=5,
            )

        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=ax,
            label="t",
        )
        _set_projected_limits(ax, low, high)
        _set_labels(ax, projection, descriptor)
        _style_axis(ax, "Particle transition")
        try:
            fig.savefig(transition_path, dpi=dpi, bbox_inches="tight")
        except Exception as exc:
            raise RuntimeError(f"failed to write particle transition: {exc}") from exc
        finally:
            plt.close(fig)

    return transition_path


def save_particle_evolution(
    trajectory,
    reference,
    *,
    potential,
    projection,
    output_dir,
    tag="evaluation",
    n_trajectories=40,
    n_snapshot_trajectories=None,
    fps=12,
    dpi=160,
    potential_background=True,
    animate=True,
):
    """Save five publication-style snapshots and optionally a trajectory GIF."""

    if animate and int(fps) <= 0:
        raise ValueError("fps must be positive")
    snapshot_request = (
        int(n_trajectories)
        if n_snapshot_trajectories is None
        else int(n_snapshot_trajectories)
    )
    if min(int(n_trajectories), snapshot_request) <= 0:
        raise ValueError(
            "n_trajectories and n_snapshot_trajectories must be positive"
        )
    positions_all, times, reference_all = _validate(
        trajectory,
        reference,
        max(int(n_trajectories), snapshot_request),
        5,
        dpi,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    available = int(positions_all.shape[1])
    snapshot_count = min(snapshot_request, available)
    animation_count = min(int(n_trajectories), available)
    descriptor = _particle_plot_descriptor(potential, positions_all.shape[-1])
    one_dimensional = projection is None and descriptor is None
    times_np = _as_numpy(times)
    frames = _snapshot_indices(times)
    snapshot_path = output_dir / f"{tag}_snapshots.png"
    gif_path = output_dir / f"{tag}_evolution.gif"

    def selected(count):
        positions = positions_all[:, :count]
        source = jnp.asarray(trajectory.x_initial)[:count]
        generated = jnp.asarray(trajectory.x_final)[:count]
        reference = reference_all[: min(count, len(reference_all))]
        return (
            positions,
            source,
            generated,
            reference,
            _as_numpy(_plot_positions(positions, projection, descriptor)),
            _as_numpy(_plot_positions(source, projection, descriptor)),
            _as_numpy(_plot_positions(generated, projection, descriptor)),
            _as_numpy(_plot_positions(reference, projection, descriptor)),
        )

    (
        snapshot_positions,
        snapshot_source,
        snapshot_generated,
        snapshot_reference,
        snapshot_plotted,
        snapshot_source_plot,
        snapshot_generated_plot,
        snapshot_reference_plot,
    ) = selected(snapshot_count)
    large_snapshot = snapshot_count > 1_000
    snapshot_marker_size = 1 if large_snapshot else PUBLICATION_GIF_CURRENT_MARKER_SIZE
    snapshot_alpha = 0.35 if large_snapshot else 0.9

    with plt.rc_context(PUBLICATION_STYLE):
        fig, axes = plt.subplots(
            1, 5, figsize=(24.0, 5.2), constrained_layout=True, sharex=True, sharey=True
        )
        if one_dimensional:
            low = min(
                snapshot_plotted.min(),
                snapshot_source_plot.min(),
                snapshot_generated_plot.min(),
                snapshot_reference_plot.min(),
            )
            high = max(
                snapshot_plotted.max(),
                snapshot_source_plot.max(),
                snapshot_generated_plot.max(),
                snapshot_reference_plot.max(),
            )
            pad = max((high - low) * 0.1, 0.25)
            bins = np.linspace(low - pad, high + pad, 41)
            for ax, frame in zip(axes, frames, strict=True):
                ax.hist(
                    snapshot_plotted[frame],
                    bins=bins,
                    density=True,
                    alpha=0.8,
                )
                ax.set(xlabel="x", ylabel="density")
                _style_axis(
                    ax,
                    f"t={times_np[frame]:.3f}",
                )
        else:
            low, high = _projected_domain(
                (
                    snapshot_positions,
                    snapshot_source,
                    snapshot_generated,
                    snapshot_reference,
                ),
                projection,
                snapshot_positions.shape[-1],
                descriptor=descriptor,
            )
            low, high = _as_numpy(low), _as_numpy(high)
            colors = _particle_slot_colors(descriptor, snapshot_plotted.shape[1])
            for ax, frame in zip(axes, frames, strict=True):
                if potential_background:
                    data = _contour_data(
                        potential,
                        snapshot_positions[frame],
                        projection,
                        (
                            snapshot_positions,
                            snapshot_source,
                            snapshot_generated,
                            snapshot_reference,
                        ),
                        descriptor,
                    )
                    _draw_background(ax, data)
                points = _flatten(snapshot_plotted[frame])
                ax.scatter(
                    *points.T,
                    c=colors,
                    s=snapshot_marker_size,
                    alpha=snapshot_alpha,
                    zorder=5,
                )
                _set_projected_limits(ax, low, high)
                _set_labels(ax, projection, descriptor)
                _style_axis(
                    ax,
                    f"t={times_np[frame]:.3f}",
                )
        try:
            fig.savefig(snapshot_path, dpi=dpi, bbox_inches="tight")
        except Exception as exc:
            raise RuntimeError(f"failed to write particle snapshots: {exc}") from exc
        finally:
            plt.close(fig)

        if not animate:
            return {"snapshots": snapshot_path}

        (
            positions,
            source,
            generated,
            reference,
            plotted,
            source_plot,
            generated_plot,
            reference_plot,
        ) = selected(animation_count)
        fig, ax = plt.subplots(figsize=PUBLICATION_GIF_FIGSIZE, constrained_layout=True)
        if one_dimensional:
            low = min(
                plotted.min(),
                source_plot.min(),
                generated_plot.min(),
                reference_plot.min(),
            )
            high = max(
                plotted.max(),
                source_plot.max(),
                generated_plot.max(),
                reference_plot.max(),
            )
            pad = max((high - low) * 0.1, 0.25)
            bins = np.linspace(low - pad, high + pad, 41)
            centers = 0.5 * (bins[:-1] + bins[1:])
            widths = np.diff(bins)
            heights, _ = np.histogram(plotted[0], bins=bins, density=True)
            bars = ax.bar(
                centers,
                heights,
                width=widths,
                alpha=0.75,
                label=r"$Z_t$",
            )
            ax.hist(
                source_plot,
                bins=bins,
                density=True,
                histtype="step",
                alpha=0.45,
                label=r"$\mu$",
            )
            ax.hist(
                reference_plot,
                bins=bins,
                density=True,
                histtype="step",
                alpha=0.45,
                label=r"$\nu$",
            )
            text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top")
            ax.set(xlim=(low - pad, high + pad), xlabel="x", ylabel="density")
            _style_axis(ax, "Particle evolution")
            _style_legend(ax)

            def update(frame):
                heights, _ = np.histogram(plotted[frame], bins=bins, density=True)
                for bar, height in zip(bars, heights, strict=True):
                    bar.set_height(height)
                text.set_text(f"t={times_np[frame]:.3f}")
                return (*bars, text)

        else:
            low, high = _projected_domain(
                (positions, source, generated, reference),
                projection,
                positions.shape[-1],
                descriptor=descriptor,
            )
            low, high = _as_numpy(low), _as_numpy(high)
            source_colors = _particle_slot_colors(descriptor, source_plot.shape[0])
            target_colors = _particle_slot_colors(descriptor, reference_plot.shape[0])
            generated_colors = _particle_slot_colors(
                descriptor, generated_plot.shape[0]
            )
            current_colors = _particle_slot_colors(descriptor, plotted.shape[1])
            contours = []
            if potential_background:
                contours.extend(
                    _draw_background(
                        ax,
                        _contour_data(
                            potential,
                            positions[0],
                            projection,
                            (positions, source, generated, reference),
                            descriptor,
                        ),
                    )
                )
            ax.scatter(
                *_flatten(source_plot).T,
                c=source_colors,
                s=PUBLICATION_GIF_STATIC_MARKER_SIZE,
                alpha=0.25,
                zorder=4,
                label=r"$\mu$",
            )
            ax.scatter(
                *_flatten(reference_plot).T,
                c=target_colors,
                s=PUBLICATION_GIF_STATIC_MARKER_SIZE,
                alpha=0.35,
                zorder=4,
                label=r"$\nu$",
            )
            ax.scatter(
                *_flatten(generated_plot).T,
                c=generated_colors,
                s=PUBLICATION_GIF_STATIC_MARKER_SIZE,
                alpha=0.35,
                zorder=4,
                label=r"$\tilde{\nu}$",
            )
            current = ax.scatter(
                *_flatten(plotted[0]).T,
                c=current_colors,
                s=PUBLICATION_GIF_CURRENT_MARKER_SIZE,
                alpha=0.9,
                zorder=5,
                label=r"$Z_t$",
            )
            text = ax.text(
                0.02,
                0.98,
                "",
                transform=ax.transAxes,
                va="top",
                zorder=6,
            )
            _set_projected_limits(ax, low, high)
            _set_labels(ax, projection, descriptor)
            _style_axis(ax, "Particle evolution")
            _style_legend(ax)

            def update(frame):
                if potential_background:
                    for contour in contours:
                        contour.remove()
                    contours.clear()
                    contours.extend(
                        _draw_background(
                            ax,
                            _contour_data(
                                potential,
                                positions[frame],
                                projection,
                                (positions, source, generated, reference),
                                descriptor,
                            ),
                        )
                    )
                current.set_offsets(_flatten(plotted[frame]))
                text.set_text(f"t={times_np[frame]:.3f}")
                return current, text

        animation = FuncAnimation(
            fig,
            update,
            frames=len(plotted),
            interval=1000.0 / fps,
            blit=False,
        )
        try:
            animation.save(gif_path, writer=PillowWriter(fps=fps), dpi=dpi)
        except Exception as exc:
            raise RuntimeError(f"failed to write GIF with Pillow: {exc}") from exc
        finally:
            plt.close(fig)

    return {"animation": gif_path, "snapshots": snapshot_path}
