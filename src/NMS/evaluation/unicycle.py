"""Controller-distribution diagnostics and plots for unicycle rollouts."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from .plotting import PUBLICATION_STYLE


def unicycle_controls(steering, trajectory):
    frame_controls = jax.vmap(steering.optimal_control, in_axes=(None, 0, 0))
    return jax.vmap(frame_controls)(trajectory.times, trajectory.positions, trajectory.momenta)


def controller_distribution(steering, trajectory, *, control_indices=(0, 1)):
    controls = unicycle_controls(steering, trajectory)[..., control_indices]
    return {"times": jnp.asarray(trajectory.times), "controls": controls,
            "median": jnp.quantile(controls, 0.5, axis=1),
            "q25": jnp.quantile(controls, 0.25, axis=1), "q75": jnp.quantile(controls, 0.75, axis=1),
            "q10": jnp.quantile(controls, 0.10, axis=1), "q90": jnp.quantile(controls, 0.90, axis=1)}


def _heatmap(ax, times, values, title, ylabel, bins=48):
    values = np.asarray(values)
    lo, hi = np.nanpercentile(values, (1, 99))
    if not hi > lo:
        lo, hi = float(values.min()) - 0.5, float(values.max()) + 0.5
    edges = np.linspace(lo, hi, bins + 1)
    density = np.zeros((bins, len(times)))
    for index in range(len(times)):
        density[:, index], _ = np.histogram(values[index], bins=edges, density=True)
    times = np.asarray(times)
    if len(times) > 1:
        time_edges = np.empty(len(times) + 1)
        time_edges[1:-1] = 0.5 * (times[:-1] + times[1:])
        time_edges[0] = times[0] - (time_edges[1] - times[0])
        time_edges[-1] = times[-1] + (times[-1] - time_edges[-2])
    else:
        time_edges = np.asarray([times[0] - 0.5, times[0] + 0.5])
    image = ax.pcolormesh(time_edges, edges, density, shading="auto", cmap="viridis")
    ax.set(xlabel="t", ylabel=ylabel, title=title)
    ax.figure.colorbar(image, ax=ax, label="empirical density")


def plot_controller_distributions(distribution, *, labels=("v", "ω"), n_trajectories=20, axes=None):
    with plt.rc_context(PUBLICATION_STYLE):
        if axes is None:
            _, axes = plt.subplots(1, len(labels), figsize=(7.5 * len(labels), 4.8), constrained_layout=True)
        axes = np.atleast_1d(axes)
        times = np.asarray(distribution["times"])
        controls = np.asarray(distribution["controls"])
        count = min(int(n_trajectories), controls.shape[1])
        for index, (axis, label) in enumerate(zip(axes, labels, strict=True)):
            axis.fill_between(times, distribution["q10"][:, index], distribution["q90"][:, index], alpha=0.18, label="10–90%")
            axis.fill_between(times, distribution["q25"][:, index], distribution["q75"][:, index], alpha=0.30, label="25–75%")
            axis.plot(times, distribution["median"][:, index], color="black", linewidth=2, label="median")
            axis.plot(times, controls[:, :count, index], color="tab:blue", alpha=0.20, linewidth=0.7)
            axis.set(xlabel="t", ylabel=label, title=f"{label} controller distribution")
            axis.legend()
        return axes[0].figure, axes


def plot_controller_heatmaps(distribution, *, labels=("v", "ω"), axes=None):
    with plt.rc_context(PUBLICATION_STYLE):
        if axes is None:
            _, axes = plt.subplots(1, len(labels), figsize=(7.5 * len(labels), 4.8), constrained_layout=True)
        axes = np.atleast_1d(axes)
        for index, (axis, label) in enumerate(zip(axes, labels, strict=True)):
            _heatmap(axis, distribution["times"], distribution["controls"][..., index], f"{label} density", label)
        return axes[0].figure, axes


def mode_metrics(final, target, centers, endpoint_geometry):
    """Mass per target mode and within-mode W2 for multimodal targets.

    Each terminal and target sample is assigned to its nearest mode center
    under ``endpoint_geometry``. The overall empirical W2 of a bimodal target
    is dominated by fluctuations in how many samples fall in each mode, so
    terminal accuracy is reported as the mass fractions and the exact W2
    within each mode instead.
    """

    from NMS.training.transport import empirical_w2_exact

    centers = jnp.asarray(centers)
    final, target = jnp.asarray(final), jnp.asarray(target)

    def labels(samples):
        return np.asarray(jnp.argmin(endpoint_geometry.cost_matrix(samples, centers), axis=1))

    final_labels, target_labels = labels(final), labels(target)
    result = {"mass": [], "target_mass": [], "w2": []}
    for mode in range(centers.shape[0]):
        in_final = final[final_labels == mode]
        in_target = target[target_labels == mode]
        result["mass"].append(float(np.mean(final_labels == mode)))
        result["target_mass"].append(float(np.mean(target_labels == mode)))
        result["w2"].append(
            empirical_w2_exact(in_final, in_target, endpoint_geometry=endpoint_geometry)[1]
            if len(in_final) and len(in_target)
            else float("nan")
        )
    return result
