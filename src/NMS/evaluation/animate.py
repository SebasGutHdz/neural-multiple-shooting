"""JAX-native particle evolution GIF and snapshot rendering."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from .plotting import (
    POTENTIAL_COLORMAP,
    PUBLICATION_GIF_CURRENT_MARKER_SIZE,
    PUBLICATION_GIF_FIGSIZE,
    PUBLICATION_GIF_STATIC_MARKER_SIZE,
    PUBLICATION_STYLE,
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


def save_particle_evolution(
    trajectory,
    reference,
    *,
    potential,
    projection,
    output_dir,
    tag="evaluation",
    n_trajectories=40,
    fps=12,
    dpi=160,
    potential_background=True,
):
    """Save a trajectory GIF and five publication-style snapshots."""

    if int(fps) <= 0:
        raise ValueError("fps must be positive")
    positions, times, reference = _validate(
        trajectory, reference, n_trajectories, 5, dpi
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    count = min(int(n_trajectories), positions.shape[1])
    positions = positions[:, :count]
    source = jnp.asarray(trajectory.x_initial)[:count]
    generated = jnp.asarray(trajectory.x_final)[:count]
    reference = reference[: min(int(n_trajectories), len(reference))]
    descriptor = _particle_plot_descriptor(potential, positions.shape[-1])
    one_dimensional = projection is None and descriptor is None
    plotted = _as_numpy(_plot_positions(positions, projection, descriptor))
    source_plot = _as_numpy(_plot_positions(source, projection, descriptor))
    generated_plot = _as_numpy(_plot_positions(generated, projection, descriptor))
    reference_plot = _as_numpy(_plot_positions(reference, projection, descriptor))
    times_np = _as_numpy(times)
    frames = _snapshot_indices(times)
    snapshot_path = output_dir / f"{tag}_snapshots.png"
    gif_path = output_dir / f"{tag}_evolution.gif"

    with plt.rc_context(PUBLICATION_STYLE):
        fig, axes = plt.subplots(
            1, 5, figsize=(24.0, 5.2), constrained_layout=True, sharex=True, sharey=True
        )
        if one_dimensional:
            low = min(plotted.min(), source_plot.min(), generated_plot.min(), reference_plot.min())
            high = max(plotted.max(), source_plot.max(), generated_plot.max(), reference_plot.max())
            pad = max((high - low) * 0.1, 0.25)
            bins = np.linspace(low - pad, high + pad, 41)
            for ax, frame in zip(axes, frames, strict=True):
                ax.hist(plotted[frame], bins=bins, density=True, alpha=0.8)
                ax.set(xlabel="x", ylabel="density")
                _style_axis(ax, f"t={times_np[frame]:.3f}")
        else:
            low, high = _projected_domain(
                (positions, source, generated, reference),
                projection,
                positions.shape[-1],
                descriptor=descriptor,
            )
            low, high = _as_numpy(low), _as_numpy(high)
            colors = _particle_slot_colors(descriptor, plotted.shape[1])
            for ax, frame in zip(axes, frames, strict=True):
                if potential_background:
                    data = _contour_data(
                        potential,
                        positions[frame],
                        projection,
                        (positions, source, generated, reference),
                        descriptor,
                    )
                    _draw_background(ax, data)
                points = _flatten(plotted[frame])
                ax.scatter(*points.T, c=colors, s=PUBLICATION_GIF_CURRENT_MARKER_SIZE,
                           alpha=0.9, zorder=5)
                _set_projected_limits(ax, low, high)
                _set_labels(ax, projection, descriptor)
                _style_axis(ax, f"t={times_np[frame]:.3f}")
        try:
            fig.savefig(snapshot_path, dpi=dpi, bbox_inches="tight")
        except Exception as exc:
            raise RuntimeError(f"failed to write particle snapshots: {exc}") from exc
        finally:
            plt.close(fig)

        fig, ax = plt.subplots(figsize=PUBLICATION_GIF_FIGSIZE, constrained_layout=True)
        if one_dimensional:
            low = min(plotted.min(), source_plot.min(), generated_plot.min(), reference_plot.min())
            high = max(plotted.max(), source_plot.max(), generated_plot.max(), reference_plot.max())
            pad = max((high - low) * 0.1, 0.25)
            bins = np.linspace(low - pad, high + pad, 41)
            centers = 0.5 * (bins[:-1] + bins[1:])
            widths = np.diff(bins)
            heights, _ = np.histogram(plotted[0], bins=bins, density=True)
            bars = ax.bar(centers, heights, width=widths, alpha=0.75, label=r"$Z_t$")
            ax.hist(source_plot, bins=bins, density=True, histtype="step",
                    alpha=0.45, label=r"$\mu$")
            ax.hist(reference_plot, bins=bins, density=True, histtype="step",
                    alpha=0.45, label=r"$\nu$")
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
            generated_colors = _particle_slot_colors(descriptor, generated_plot.shape[0])
            current_colors = _particle_slot_colors(descriptor, plotted.shape[1])
            contours = []
            if potential_background:
                contours.extend(
                    _draw_background(
                        ax,
                        _contour_data(
                            potential, positions[0], projection,
                            (positions, source, generated, reference), descriptor,
                        ),
                    )
                )
            ax.scatter(*_flatten(source_plot).T, c=source_colors,
                       s=PUBLICATION_GIF_STATIC_MARKER_SIZE, alpha=0.25,
                       zorder=4, label=r"$\mu$")
            ax.scatter(*_flatten(reference_plot).T, c=target_colors,
                       s=PUBLICATION_GIF_STATIC_MARKER_SIZE, alpha=0.35,
                       zorder=4, label=r"$\nu$")
            ax.scatter(*_flatten(generated_plot).T, c=generated_colors,
                       s=PUBLICATION_GIF_STATIC_MARKER_SIZE, alpha=0.35,
                       zorder=4, label=r"$\tilde{\nu}$")
            current = ax.scatter(*_flatten(plotted[0]).T, c=current_colors,
                                 s=PUBLICATION_GIF_CURRENT_MARKER_SIZE, alpha=0.9,
                                 zorder=5, label=r"$Z_t$")
            text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", zorder=6)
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
                                potential, positions[frame], projection,
                                (positions, source, generated, reference), descriptor,
                            ),
                        )
                    )
                current.set_offsets(_flatten(plotted[frame]))
                text.set_text(f"t={times_np[frame]:.3f}")
                return current, text

        animation = FuncAnimation(
            fig, update, frames=len(plotted), interval=1000.0 / fps, blit=False
        )
        try:
            animation.save(gif_path, writer=PillowWriter(fps=fps), dpi=dpi)
        except Exception as exc:
            raise RuntimeError(f"failed to write GIF with Pillow: {exc}") from exc
        finally:
            plt.close(fig)

    return {"animation": gif_path, "snapshots": snapshot_path}
