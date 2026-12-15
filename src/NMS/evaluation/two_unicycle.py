"""Diagnostics and side-effect-free figures for the paired-unicycle experiment."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from NMS.training.transport import sinkhorn_divergence

from .diagnostics import solver_diagnostics
from .plotting import PUBLICATION_STYLE
from .unicycle import controller_distribution, plot_controller_distributions

AGENT_COLORS = ("tab:blue", "tab:orange")
BRANCH_NAMES = ("lower_outer", "lower_inner", "upper_inner", "upper_outer")


def _wrapped(value):
    return jnp.arctan2(jnp.sin(value), jnp.cos(value))


def _circular_mean(value, axis=None):
    return jnp.arctan2(
        jnp.mean(jnp.sin(value), axis=axis), jnp.mean(jnp.cos(value), axis=axis)
    )


def _state_mean_and_residuals(states):
    mean = jnp.mean(states, axis=0)
    for index in (0, 3):
        mean = mean.at[index].set(_circular_mean(states[:, index]))
    residuals = states - mean
    for index in (0, 3):
        residuals = residuals.at[:, index].set(_wrapped(residuals[:, index]))
    return mean, residuals


def _crossing_coordinate(states, agent, midpoint):
    x_index, y_index = ((1, 2), (4, 5))[agent]
    x, y = states[..., x_index], states[..., y_index]
    left, right = x[:-1] - midpoint, x[1:] - midpoint
    crossings = left * right <= 0.0
    has_crossing = jnp.any(crossings, axis=0)
    first = jnp.argmax(crossings, axis=0)
    batch = jnp.arange(x.shape[1])
    x0, x1 = x[first, batch], x[first + 1, batch]
    y0, y1 = y[first, batch], y[first + 1, batch]
    fraction = (midpoint - x0) / jnp.where(jnp.abs(x1 - x0) > 1e-8, x1 - x0, 1.0)
    interpolated = y0 + jnp.clip(fraction, 0.0, 1.0) * (y1 - y0)
    closest = jnp.argmin(jnp.abs(x - midpoint), axis=0)
    fallback = y[closest, batch]
    return jnp.where(has_crossing, interpolated, fallback), has_crossing


def _component_integrals(steering, trajectory):
    shape = trajectory.segment_positions.shape
    flat = trajectory.segment_positions.reshape((-1,) + shape[2:])
    components = jax.vmap(steering.potential.components)(flat)
    values = []
    for component in components:
        mean = jnp.mean(component, axis=-1).reshape(shape[:2])
        values.append(jnp.sum(jax.vmap(jnp.trapezoid)(mean, trajectory.segment_times)))
    return tuple(values)


def _cumulative_segment_integral(values, times):
    increments = 0.5 * (values[:, 1:] + values[:, :-1]) * jnp.diff(times, axis=1)
    return jnp.concatenate(
        (jnp.zeros((1,), dtype=increments.dtype), jnp.cumsum(increments.reshape(-1)))
    )


def two_unicycle_diagnostics(
    steering,
    trajectory,
    target_samples,
    *,
    d_safe=0.5,
    midpoint=3.5,
    low_center=0.0,
    high_center=2.0,
):
    """Return summaries for a rollout with full dynamics and potential scales.

    Branch fractions count actual midpoint crossings over the entire batch;
    each agent's two fractions sum to its crossing coverage. Terminal means
    use circular headings and covariances use wrapped residuals around each
    distribution's circular mean. Cumulative control action integrates each
    shooting interval separately, retaining both sides of momentum jumps.
    """

    positions = jnp.asarray(trajectory.positions)
    target = jnp.asarray(target_samples)
    if positions.shape[-1] != 6 or target.shape[-1] != 6:
        raise ValueError("two-unicycle diagnostics require six-dimensional states")
    generated = positions[-1]
    distance = jnp.linalg.norm(positions[..., 1:3] - positions[..., 4:6], axis=-1)
    # Solve each robot-pair control vector separately: batched matrix/vector
    # solves can interpret a (batch, control_dim) RHS as a matrix RHS.
    frame_controls = jax.vmap(steering.optimal_control, in_axes=(None, 0, 0))
    controls = jax.vmap(frame_controls)(trajectory.times, positions, trajectory.momenta)
    control_squared_mean = jnp.mean(controls**2, axis=1)
    velocity_components = jnp.stack(
        (
            jnp.stack(
                (
                    controls[..., 0] * jnp.cos(positions[..., 0]),
                    controls[..., 0] * jnp.sin(positions[..., 0]),
                    controls[..., 1],
                ),
                axis=-1,
            ),
            jnp.stack(
                (
                    controls[..., 2] * jnp.cos(positions[..., 3]),
                    controls[..., 2] * jnp.sin(positions[..., 3]),
                    controls[..., 3],
                ),
                axis=-1,
            ),
        ),
        axis=2,
    )
    velocity_abs_mean = jnp.mean(jnp.abs(velocity_components), axis=1)

    def control_action(t, x, p):
        u = frame_controls(t, x, p)
        return 0.5 * jnp.mean(jnp.einsum("bi,bij,bj->b", u, steering.R_matrix(t, x), u))

    segment_action = jax.vmap(jax.vmap(control_action))(
        trajectory.segment_times, trajectory.segment_positions, trajectory.segment_momenta
    )
    cumulative_action = _cumulative_segment_integral(
        segment_action, trajectory.segment_times
    )

    def potential_energy(x):
        return jnp.mean(steering.potential(x))

    segment_potential = jax.vmap(jax.vmap(potential_energy))(
        trajectory.segment_positions
    )
    cumulative_potential = _cumulative_segment_integral(
        segment_potential, trajectory.segment_times
    )
    cumulative_total_action = cumulative_action - cumulative_potential

    lower_y, lower_crossed = _crossing_coordinate(positions, 0, midpoint)
    upper_y, upper_crossed = _crossing_coordinate(positions, 1, midpoint)
    branch_fractions = jnp.asarray(
        (
            jnp.mean(lower_crossed & (lower_y < low_center)),
            jnp.mean(lower_crossed & (lower_y >= low_center)),
            jnp.mean(upper_crossed & (upper_y < high_center)),
            jnp.mean(upper_crossed & (upper_y >= high_center)),
        )
    )

    summary = {
        "joint_sinkhorn": sinkhorn_divergence(
            generated,
            target,
            steering.train_config.sinkhorn,
            endpoint_geometry=steering.endpoint_geometry,
        )
    }
    for agent, indices in enumerate(((0, 1, 2), (3, 4, 5)), start=1):
        theta, x1, x2 = indices
        summary[f"agent{agent}_position_sinkhorn"] = sinkhorn_divergence(
            generated[:, (x1, x2)],
            target[:, (x1, x2)],
            steering.train_config.sinkhorn,
        )
        summary[f"agent{agent}_heading_discrepancy"] = jnp.abs(
            _wrapped(_circular_mean(generated[:, theta]) - _circular_mean(target[:, theta]))
        )
    generated_mean, generated_residuals = _state_mean_and_residuals(generated)
    target_mean, target_residuals = _state_mean_and_residuals(target)
    mean_delta = generated_mean - target_mean
    mean_delta = mean_delta.at[0].set(_wrapped(mean_delta[0]))
    mean_delta = mean_delta.at[3].set(_wrapped(mean_delta[3]))
    summary.update(
        {
            "terminal_mean_error": jnp.linalg.norm(mean_delta),
            "terminal_covariance_error": jnp.linalg.norm(
                jnp.cov(generated_residuals, rowvar=False)
                - jnp.cov(target_residuals, rowvar=False)
            ),
            "mean_pair_distance": jnp.mean(distance),
            "minimum_pair_distance": jnp.min(distance),
            "pair_distance_p05": jnp.quantile(distance, 0.05),
            "unsafe_pair_fraction": jnp.mean(distance < d_safe),
            "lower_crossing_coverage": jnp.mean(lower_crossed),
            "upper_crossing_coverage": jnp.mean(upper_crossed),
            **{
                f"branch_{name}": branch_fractions[index]
                for index, name in enumerate(BRANCH_NAMES)
            },
        }
    )
    left, right = trajectory.boundary_momentum_left, trajectory.boundary_momentum_right
    summary["momentum_interface_max"] = (
        jnp.max(jnp.linalg.norm(left - right, axis=-1))
        if left.shape[0]
        else jnp.asarray(0.0)
    )
    state_jump = (
        trajectory.segment_positions[:-1, -1] - trajectory.segment_positions[1:, 0]
    )
    summary["state_interface_error"] = (
        jnp.max(jnp.linalg.norm(state_jump, axis=-1))
        if state_jump.shape[0]
        else jnp.asarray(0.0)
    )
    summary.update(solver_diagnostics(steering, trajectory))
    linear, internal, interaction = _component_integrals(steering, trajectory)
    kinetic, potential, action = steering.trajectory_action(trajectory)
    summary.update(
        {
            "control_action": kinetic,
            "obstacle_penalty": -linear,
            "interaction_penalty": -interaction,
            "entropy_penalty": -internal,
            "signed_potential_integral": potential,
            "action": action,
        }
    )
    distributions = (
        controller_distribution(steering, trajectory, control_indices=(0, 1)),
        controller_distribution(steering, trajectory, control_indices=(2, 3)),
    )
    return {
        "summary": summary,
        "controller_times": distributions[0]["times"],
        **{f"controller_agent{agent}_{key}": distributions[agent - 1][key] for agent in (1, 2) for key in ("controls", "median", "q25", "q75", "q10", "q90")},
        "times": trajectory.times,
        "distance_mean": jnp.mean(distance, axis=1),
        "distance_p10": jnp.quantile(distance, 0.10, axis=1),
        "distance_p90": jnp.quantile(distance, 0.90, axis=1),
        "distance_min": jnp.min(distance, axis=1),
        "controls": controls,
        "controller_distribution": distributions[0],
        "controller_agent2_distribution": distributions[1],
        "control_squared_mean": control_squared_mean,
        "velocity_abs_mean": velocity_abs_mean,
        "cumulative_action": cumulative_action,
        "cumulative_potential": cumulative_potential,
        "cumulative_total_action": cumulative_total_action,
        "branch_names": BRANCH_NAMES,
        "branch_fractions": branch_fractions,
        "crossing_coverage": jnp.asarray(
            (jnp.mean(lower_crossed), jnp.mean(upper_crossed))
        ),
    }


def _obstacle_contours(ax, centers, radius, sharpness):
    x = np.linspace(-0.8, 7.8, 180)
    y = np.linspace(-1.2, 3.2, 120)
    grid_x, grid_y = np.meshgrid(x, y)
    value = np.zeros_like(grid_x)
    for center in np.asarray(centers):
        distance = np.sqrt((grid_x - center[0]) ** 2 + (grid_y - center[1]) ** 2)
        value += np.logaddexp(0.0, (radius - distance) * sharpness)
    finite = value[np.isfinite(value)]
    if not finite.size or np.allclose(finite, finite[0]):
        return False
    lo, hi = np.percentile(finite, (2, 98))
    if not np.isfinite(lo) or not np.isfinite(hi) or np.isclose(lo, hi):
        lo, hi = finite.min(), finite.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or not hi > lo:
        return False
    ax.contourf(
        grid_x, grid_y, value, levels=np.linspace(lo, hi, 24), cmap="Greys", alpha=0.22
    )
    ax.contour(
        grid_x,
        grid_y,
        value,
        levels=np.linspace(lo, hi, 8),
        colors="0.35",
        linewidths=0.6,
    )
    return True


def plot_two_unicycle_trajectories(
    trajectory,
    target_samples=None,
    *,
    obstacle_centers=((3.0, -1.0), (3.0, 3.0)),
    obstacle_radius=1.5,
    obstacle_sharpness=100.0,
    n_trajectories=100,
    ax=None,
):
    with plt.rc_context(PUBLICATION_STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=(8.2, 5.6), constrained_layout=True)
        states = np.asarray(jax.device_get(trajectory.positions))
        count = min(int(n_trajectories), states.shape[1])
        _obstacle_contours(ax, obstacle_centers, obstacle_radius, obstacle_sharpness)
        for agent, indices in enumerate(((1, 2), (4, 5))):
            color = AGENT_COLORS[agent]
            xy = states[:, :count, indices]
            ax.plot(xy[..., 0], xy[..., 1], color=color, alpha=0.16, linewidth=0.7)
            ax.scatter(
                xy[0, :, 0], xy[0, :, 1], color=color, marker="o", s=12,
                label=f"agent {agent + 1} source",
            )
            ax.scatter(
                xy[-1, :, 0], xy[-1, :, 1], color=color, marker="^", s=14,
                label=f"agent {agent + 1} generated",
            )
            if target_samples is not None:
                target = np.asarray(jax.device_get(target_samples))[:, indices]
                ax.scatter(
                    target[:, 0], target[:, 1], facecolors="none", edgecolors=color,
                    marker="s", s=14, alpha=0.65,
                    label=f"agent {agent + 1} target",
                )
        ax.set(xlabel="x1", ylabel="x2", title="Two-unicycle marginal trajectories")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(ncols=2)
        return ax.figure, ax


def plot_two_unicycle_snapshots(
    trajectory,
    *,
    obstacle_centers=((3.0, -1.0), (3.0, 3.0)),
    obstacle_radius=1.5,
    obstacle_sharpness=100.0,
    axes=None,
):
    with plt.rc_context(PUBLICATION_STYLE):
        if axes is None:
            _, axes = plt.subplots(
                1, 5, figsize=(22, 4.5), sharex=True, sharey=True, constrained_layout=True
            )
        states = np.asarray(jax.device_get(trajectory.positions))
        times = np.asarray(jax.device_get(trajectory.times))
        targets = np.linspace(times[0], times[-1], 5)
        frames = [int(np.argmin(np.abs(times - value))) for value in targets]
        for axis, frame in zip(np.ravel(axes), frames, strict=True):
            _obstacle_contours(axis, obstacle_centers, obstacle_radius, obstacle_sharpness)
            for agent, indices in enumerate(((1, 2), (4, 5))):
                xy = states[frame][:, indices]
                axis.scatter(*xy.T, color=AGENT_COLORS[agent], s=6, alpha=0.55)
            axis.set(title=f"t={times[frame]:.2f}", xlabel="x1")
            axis.set_aspect("equal", adjustable="box")
        np.ravel(axes)[0].set_ylabel("x2")
        return np.ravel(axes)[0].figure, axes


def plot_inter_agent_distance(diagnostics, ax=None):
    with plt.rc_context(PUBLICATION_STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
        times = np.asarray(diagnostics["times"])
        mean = np.asarray(diagnostics["distance_mean"])
        low = np.asarray(diagnostics["distance_p10"])
        high = np.asarray(diagnostics["distance_p90"])
        ax.fill_between(times, low, high, alpha=0.22, label="10-90%")
        ax.plot(times, mean, label="mean")
        ax.plot(times, np.asarray(diagnostics["distance_min"]), linestyle="--", label="minimum")
        ax.set(xlabel="t", ylabel="distance", title="Inter-agent distance")
        ax.legend()
        return ax.figure, ax


def plot_branch_occupancy(diagnostics, ax=None):
    with plt.rc_context(PUBLICATION_STYLE):
        if ax is None:
            _, ax = plt.subplots(figsize=(7.6, 4.8), constrained_layout=True)
        names = [name.replace("_", " ") for name in diagnostics["branch_names"]]
        values = np.asarray(diagnostics["branch_fractions"])
        ax.bar(names, values, color=(AGENT_COLORS[0], AGENT_COLORS[0], AGENT_COLORS[1], AGENT_COLORS[1]))
        ax.set(ylabel="fraction of all samples", ylim=(0.0, 1.0), title="Midpoint crossing occupancy")
        ax.tick_params(axis="x", rotation=18)
        return ax.figure, ax


def plot_two_unicycle_controls(trajectory, diagnostics, axes=None):
    del trajectory
    distributions = (
        diagnostics["controller_agent1_distribution"],
        diagnostics["controller_agent2_distribution"],
    ) if "controller_agent1_distribution" in diagnostics else (
        diagnostics["controller_distribution"],
        controller_distribution_from_diagnostics(diagnostics, 2),
    )
    if axes is None:
        _, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for agent, distribution in enumerate(distributions):
        plot_controller_distributions(distribution, axes=axes[agent])
    return axes[0, 0].figure, axes


def controller_distribution_from_diagnostics(diagnostics, agent):
    prefix = f"controller_agent{agent}_"
    return {"times": diagnostics["controller_times"], **{key: diagnostics[prefix + key] for key in ("controls", "median", "q25", "q75", "q10", "q90")}}


def plot_two_unicycle_heatmaps(diagnostics, axes=None):
    distributions = (diagnostics["controller_distribution"], diagnostics["controller_agent2_distribution"])
    if axes is None:
        _, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    from .unicycle import _heatmap
    for agent, distribution in enumerate(distributions):
        for index, label in enumerate(("v", "ω")):
            _heatmap(axes[agent, index], distribution["times"], distribution["controls"][..., index], f"agent {agent + 1} {label} density", label)
    return axes[0, 0].figure, axes


def plot_two_unicycle_ablation(
    results,
    *,
    obstacle_centers=((3.0, -1.0), (3.0, 3.0)),
    obstacle_radius=1.5,
    obstacle_sharpness=100.0,
    n_trajectories=80,
):
    with plt.rc_context(PUBLICATION_STYLE):
        labels = tuple(results)
        figure, axes = plt.subplots(
            1, len(labels), figsize=(7.2 * len(labels), 5.4),
            sharex=True, sharey=True, constrained_layout=True,
        )
        axes = np.atleast_1d(axes)
        for axis, label in zip(axes, labels, strict=True):
            item = results[label]
            plot_two_unicycle_trajectories(
                item["trajectory"],
                item.get("target_samples"),
                obstacle_centers=obstacle_centers,
                obstacle_radius=obstacle_radius,
                obstacle_sharpness=obstacle_sharpness,
                n_trajectories=n_trajectories,
                ax=axis,
            )
            axis.set_title(label)
        return figure, axes
