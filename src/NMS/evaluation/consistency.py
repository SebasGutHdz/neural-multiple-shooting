"""Interface-consistency diagnostics for trained multiple-shooting models.

All functions evaluate a trained model; none of them trains. They answer:

* replay: how far is the rollout that disables interior momentum resets from the
  ordinary rollout (``replay_comparison``, ``greedy_interface_removal``)?
* conditioning: how sensitive are the terminal positions to a momentum
  perturbation at a shooting time, with and without the downstream resets
  (``momentum_sensitivity``)?
* gradient structure: how far is each momentum network from a gradient field
  (``curl_ratio``)?

Plotting helpers return ``(figure, axes)`` and never show or save.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from NMS.training.objectives import relative_momentum_interface_defect
from NMS.training.transport import sinkhorn_divergence

from .diagnostics import potential_component_integrals, solver_diagnostics


def full_reset_mask(num_segments):
    """Reset at every interface: the ordinary multiple-shooting rollout."""

    return (True,) * int(num_segments)


def replay_mask(num_segments):
    """Use only the initial momentum network: single shooting with the learned field."""

    return (True,) + (False,) * (int(num_segments) - 1)


def _as_float(value):
    return None if value is None else float(np.asarray(value))


def rollout_metrics(
    steering,
    trajectory,
    target,
    *,
    sinkhorn_config,
    online_sinkhorn_batch_size=1_024,
):
    """Action, potential components, terminal discrepancy, and defects of one rollout."""

    kinetic, potential, action = steering.trajectory_action(trajectory)
    components = potential_component_integrals(steering, trajectory)
    terminal_sinkhorn = sinkhorn_divergence(
        trajectory.x_final,
        target,
        sinkhorn_config,
        endpoint_geometry=steering.endpoint_geometry,
        online_batch_size=online_sinkhorn_batch_size,
    )
    solver = solver_diagnostics(steering, trajectory)
    metrics = {
        "action": action,
        "kinetic_integral": kinetic,
        "potential_integral": potential,
        "linear_potential_integral": components.linear,
        "internal_potential_integral": components.internal,
        "interaction_potential_integral": components.interaction,
        "terminal_sinkhorn": terminal_sinkhorn,
        "terminal_discrepancy": jnp.sqrt(jnp.maximum(terminal_sinkhorn, 0.0)),
        "relative_interface_defect": relative_momentum_interface_defect(trajectory),
        "boundary_momentum_jump_rms": solver["boundary_momentum_jump_rms"],
        "relative_hamiltonian_drift_max": solver["relative_hamiltonian_drift_max"],
    }
    problem_diagnostics = getattr(steering, "problem_diagnostics", None)
    if problem_diagnostics is not None:
        metrics.update(problem_diagnostics(trajectory.positions))
    return {key: _as_float(value) for key, value in metrics.items()}


def path_deviation(reference, other):
    """Pathwise deviation between two rollouts of the same source particles.

    Particles are paired through their common source sample, so this bounds the
    empirical Wasserstein distance between the two laws at every time.
    """

    if reference.positions.shape != other.positions.shape:
        raise ValueError("rollouts must share particles and time grid")
    squared = jnp.sum((reference.positions - other.positions) ** 2, axis=-1)
    rms_t = jnp.sqrt(jnp.mean(squared, axis=-1))
    return {
        "path_rms": float(jnp.sqrt(jnp.mean(squared))),
        "terminal_rms": float(rms_t[-1]),
        "max_rms_over_time": float(jnp.max(rms_t)),
        "rms_over_time": np.asarray(rms_t),
        "times": np.asarray(reference.times),
    }


def replay_comparison(
    steering,
    source,
    target,
    *,
    reset_mask=None,
    key,
    n_sub_steps=None,
    sinkhorn_config=None,
    online_sinkhorn_batch_size=1_024,
):
    """Compare the ordinary rollout with a rollout using only some interfaces.

    ``reset_mask`` defaults to the full replay (initial network only). Both rollouts
    start from the same source particles and use the same key, so the only
    difference is which interfaces reinitialize momentum. Population forces are
    recomputed along each rollout.
    """

    num_segments = int(steering.model.num_segments)
    reset_mask = replay_mask(num_segments) if reset_mask is None else tuple(reset_mask)
    sinkhorn_config = (
        steering.train_config.sinkhorn if sinkhorn_config is None else sinkhorn_config
    )
    ordinary = steering.rollout(source, n_sub_steps=n_sub_steps, key=key)
    masked = steering.rollout(
        source, n_sub_steps=n_sub_steps, key=key, reset_mask=reset_mask
    )
    kwargs = {
        "sinkhorn_config": sinkhorn_config,
        "online_sinkhorn_batch_size": online_sinkhorn_batch_size,
    }
    return {
        "reset_mask": list(reset_mask),
        "active_interfaces": int(sum(reset_mask[1:])),
        "ordinary": rollout_metrics(steering, ordinary, target, **kwargs),
        "masked": rollout_metrics(steering, masked, target, **kwargs),
        "deviation": path_deviation(ordinary, masked),
        "trajectories": (ordinary, masked),
    }


def _jitted_masked_rollout(steering, key, n_sub_steps):
    """One compiled rollout taking the reset mask as a traced boolean array."""

    @jax.jit
    def rollout(source, mask):
        return steering.rollout(
            source, n_sub_steps=n_sub_steps, key=key, reset_mask=mask
        )

    return rollout


def greedy_interface_removal(
    steering,
    source,
    target,
    *,
    key,
    n_sub_steps=None,
    sinkhorn_config=None,
    online_sinkhorn_batch_size=1_024,
):
    """Remove interior interfaces one at a time, cheapest first (zero-shot).

    All rollouts here, including the full-reset reference, use one jitted rollout
    with a traced mask (compiled once). At each step every still-active interior
    interface is tentatively disabled and
    the one whose removal gives the smallest terminal discrepancy is dropped. The
    path ends at the replay (initial network only). No network is retrained.
    Returns one record per number of active interfaces, starting from all of them.
    """

    num_segments = int(steering.model.num_segments)
    sinkhorn_config = (
        steering.train_config.sinkhorn if sinkhorn_config is None else sinkhorn_config
    )
    kwargs = {
        "sinkhorn_config": sinkhorn_config,
        "online_sinkhorn_batch_size": online_sinkhorn_batch_size,
    }
    rollout = _jitted_masked_rollout(steering, key, n_sub_steps)
    ordinary = rollout(source, jnp.ones((num_segments,), dtype=bool))
    mask = list(full_reset_mask(num_segments))
    records = [
        {
            "reset_mask": list(mask),
            "removed": None,
            "active_interfaces": num_segments - 1,
            **rollout_metrics(steering, ordinary, target, **kwargs),
            "path_rms": 0.0,
            "terminal_rms": 0.0,
        }
    ]
    while any(mask[1:]):
        best = None
        for interface in range(1, num_segments):
            if not mask[interface]:
                continue
            candidate = list(mask)
            candidate[interface] = False
            trajectory = rollout(source, jnp.asarray(candidate, dtype=bool))
            metrics = rollout_metrics(steering, trajectory, target, **kwargs)
            if best is None or metrics["terminal_discrepancy"] < best[1]["terminal_discrepancy"]:
                best = (interface, metrics, trajectory)
        interface, metrics, trajectory = best
        mask[interface] = False
        deviation = path_deviation(ordinary, trajectory)
        records.append(
            {
                "reset_mask": list(mask),
                "removed": interface,
                "active_interfaces": int(sum(mask[1:])),
                **metrics,
                "path_rms": deviation["path_rms"],
                "terminal_rms": deviation["terminal_rms"],
            }
        )
    return records


class _MomentumOffsetModel:
    """Model view adding ``offset`` to the momentum issued at segment ``segment``.

    ``segment`` may be a traced integer, so one compiled function covers all segments.
    """

    def __init__(self, model, segment, offset):
        self.model = model
        self.segment = segment
        self.offset = offset
        self.num_segments = int(model.num_segments)

    def momentum_for_segment(self, x, segment):
        momentum = self.model.momentum_for_segment(x, segment)
        selected = jnp.asarray(int(segment) == self.segment, dtype=momentum.dtype)
        return momentum + selected * self.offset


def _spectral_norms(columns):
    # columns: (dim_in, n_probes, dim_out) -> per-probe Jacobian (dim_out, dim_in)
    jacobians = jnp.transpose(columns, (1, 2, 0))
    return jnp.linalg.norm(jacobians, ord=2, axis=(-2, -1))


def momentum_sensitivity(
    steering,
    source,
    *,
    probe_indices,
    key,
    segments=None,
    n_sub_steps=None,
):
    """Terminal-position sensitivity to a momentum perturbation at shooting times.

    For each requested segment ``k`` this returns the spectral norm, per probe
    particle, of ``dQ_T / dP(t_k^+)``: the derivative of the probe's terminal
    position with respect to the momentum issued to that same probe at ``t_k``.

    * ``closed_loop[k]``: ordinary rollout; downstream interfaces reset momentum
      from position, so the perturbation travels only through positions after
      ``t_{k+1}`` (the network Jacobians act as feedback gains).
    * ``open_loop_replay``: segment 0 under the replay (no downstream resets):
      the single-shooting sensitivity of the same learned initial field.

    Derivatives are exact forward-mode JVPs through the full ensemble rollout
    (population forces included); one JVP per probe and momentum direction.
    """

    num_segments = int(steering.model.num_segments)
    segments = tuple(range(num_segments)) if segments is None else tuple(segments)
    probe_indices = jnp.asarray(probe_indices, dtype=jnp.int32)
    source = jnp.asarray(source)
    n_particles, dim = source.shape
    zeros = jnp.zeros_like(source)

    def terminal(offset, segment, mask):
        model = _MomentumOffsetModel(steering.model, segment, offset)
        trajectory = steering.rollout(
            source, model=model, n_sub_steps=n_sub_steps, key=key, reset_mask=mask
        )
        return trajectory.x_final

    @jax.jit
    def column(probe, direction, segment, mask):
        tangent = zeros.at[probe, direction].set(1.0)
        _, out = jax.jvp(lambda o: terminal(o, segment, mask), (zeros,), (tangent,))
        return out[probe]

    def norms(segment, mask):
        mask = jnp.asarray(mask, dtype=bool)
        segment = jnp.asarray(segment, dtype=jnp.int32)
        values = []
        for direction in range(dim):
            values.append(
                jnp.stack(
                    [column(p, jnp.int32(direction), segment, mask) for p in probe_indices]
                )
            )
        return np.asarray(_spectral_norms(jnp.stack(values)))

    closed = {
        int(segment): norms(segment, full_reset_mask(num_segments))
        for segment in segments
    }
    open_loop = norms(0, replay_mask(num_segments))
    return {
        "probe_indices": np.asarray(probe_indices),
        "n_particles": int(n_particles),
        "closed_loop": closed,
        "open_loop_replay": open_loop,
    }


def summarize_sensitivity(sensitivity):
    """Median and 90th percentile of the per-probe spectral norms."""

    def stats(values):
        values = np.asarray(values)
        return {
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.9)),
        }

    closed = {str(k): stats(v) for k, v in sensitivity["closed_loop"].items()}
    open_loop = stats(sensitivity["open_loop_replay"])
    ratio = None
    if 0 in sensitivity["closed_loop"]:
        ratio = float(
            np.median(
                np.asarray(sensitivity["open_loop_replay"])
                / np.maximum(np.asarray(sensitivity["closed_loop"][0]), 1e-30)
            )
        )
    return {
        "closed_loop": closed,
        "open_loop_replay": open_loop,
        "median_open_over_closed_segment0": ratio,
    }


def curl_ratio(model, positions_by_segment):
    """Relative antisymmetric part of each momentum network's Jacobian.

    ``positions_by_segment[k]`` are the particles at ``t_k`` (shape ``(batch, dim)``).
    Returns, per segment, the per-particle ratio ``||skew(J)||_F / ||J||_F`` with
    ``J = dN_k/dx``. A gradient field (``N_k = grad psi_k``) has ratio zero.
    """

    ratios = []
    for segment, positions in enumerate(positions_by_segment):
        positions = jnp.asarray(positions)

        def single(x, segment=segment):
            return model.momentum_for_segment(x[None], segment)[0]

        jacobian = jax.vmap(jax.jacfwd(single))(positions)
        skew = 0.5 * (jacobian - jnp.swapaxes(jacobian, -1, -2))
        numerator = jnp.linalg.norm(skew, axis=(-2, -1))
        denominator = jnp.maximum(jnp.linalg.norm(jacobian, axis=(-2, -1)), 1e-30)
        ratios.append(np.asarray(numerator / denominator))
    return ratios


def summarize_curl(ratios):
    return [
        {
            "segment": segment,
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.9)),
        }
        for segment, values in enumerate(ratios)
    ]


def plot_replay_deviation(comparison, ax=None):
    """Pathwise RMS deviation between ordinary and masked rollouts over time."""

    if ax is None:
        figure, ax = plt.subplots(figsize=(5, 3.5))
    else:
        figure = ax.figure
    deviation = comparison["deviation"]
    ax.plot(deviation["times"], deviation["rms_over_time"], color="C0")
    ax.set_xlabel("time")
    ax.set_ylabel("RMS position deviation")
    ax.set_title(f"{comparison['active_interfaces']} active interior interfaces")
    return figure, ax


def plot_greedy_removal(records, axes=None):
    """Terminal discrepancy, action, and path RMS against active interfaces."""

    if axes is None:
        figure, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    else:
        figure = np.ravel(axes)[0].figure
    active = [record["active_interfaces"] for record in records]
    for ax, key, label in zip(
        np.ravel(axes),
        ("terminal_discrepancy", "action", "path_rms"),
        ("terminal discrepancy", "action", "path RMS vs ordinary"),
        strict=True,
    ):
        ax.plot(active, [record[key] for record in records], marker="o")
        ax.set_xlabel("active interior interfaces")
        ax.set_ylabel(label)
        ax.invert_xaxis()
    return figure, axes


def _snapshot_frames(times):
    times = np.asarray(times)
    targets = np.linspace(float(times[0]), float(times[-1]), 5)
    return [int(np.argmin(np.abs(times - target))) for target in targets]


def plot_replay_snapshots(
    ordinary,
    replay,
    target,
    *,
    potential,
    projection,
    n_particles=1_000,
):
    """Ordinary (top) vs replay (bottom) particle snapshots at five times.

    Uses the publication snapshot style of ``save_particle_evolution`` (potential
    background, marker size, frames). Both rows share axis limits taken from the
    ordinary rollout and the target, so replay particles that leave that domain are
    clipped; each replay panel title reports the fraction outside the view.
    Returns ``(figure, axes)``.
    """

    from .animate import _draw_background
    from .plotting import (
        PUBLICATION_GIF_CURRENT_MARKER_SIZE,
        PUBLICATION_STYLE,
        _as_numpy,
        _contour_data,
        _particle_plot_descriptor,
        _particle_slot_colors,
        _plot_positions,
        _projected_domain,
        _set_labels,
        _style_axis,
    )

    count = min(int(n_particles), int(ordinary.positions.shape[1]))
    descriptor = _particle_plot_descriptor(potential, ordinary.positions.shape[-1])
    target = jnp.asarray(target)[:count]
    frames = _snapshot_frames(ordinary.times)
    times = np.asarray(ordinary.times)
    ordinary_positions = jnp.asarray(ordinary.positions)[:, :count]
    replay_positions = jnp.asarray(replay.positions)[:, :count]
    domain_tensors = (
        ordinary_positions,
        jnp.asarray(ordinary.x_initial)[:count],
        jnp.asarray(ordinary.x_final)[:count],
        target,
    )
    low, high = _projected_domain(
        domain_tensors, projection, ordinary_positions.shape[-1], descriptor=descriptor
    )
    low, high = _as_numpy(low), _as_numpy(high)
    colors = _particle_slot_colors(descriptor, count)
    marker = 1 if count > 1_000 else PUBLICATION_GIF_CURRENT_MARKER_SIZE
    alpha = 0.35 if count > 1_000 else 0.9

    with plt.rc_context(PUBLICATION_STYLE):
        figure, axes = plt.subplots(
            2, 5, figsize=(24.0, 10.0), constrained_layout=True, sharex=True, sharey=True
        )
        for row, (label, positions) in enumerate(
            (("ordinary", ordinary_positions), ("replay", replay_positions))
        ):
            plotted = _as_numpy(_plot_positions(positions, projection, descriptor))
            for column, frame in enumerate(frames):
                ax = axes[row, column]
                _draw_background(
                    ax,
                    _contour_data(
                        potential,
                        ordinary_positions[frame],
                        projection,
                        domain_tensors,
                        descriptor,
                    ),
                )
                points = plotted[frame].reshape((-1, 2))
                ax.scatter(*points.T, c=colors, s=marker, alpha=alpha, zorder=5)
                ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
                _set_labels(ax, projection, descriptor)
                title = f"{label}, t={times[frame]:.3f}"
                if row == 1:
                    outside = np.mean(
                        (points[:, 0] < low[0]) | (points[:, 0] > high[0])
                        | (points[:, 1] < low[1]) | (points[:, 1] > high[1])
                    )
                    if outside > 0:
                        title += f" ({100 * outside:.0f}% outside)"
                _style_axis(ax, title)
    return figure, axes


def plot_two_unicycle_replay_snapshots(ordinary, replay, **obstacle_kwargs):
    """Two-unicycle snapshots, ordinary (top) vs replay (bottom), shared limits.

    Reuses ``plot_two_unicycle_snapshots`` per row; limits are fixed to the ordinary row.
    """

    from .two_unicycle import plot_two_unicycle_snapshots

    figure, axes = plt.subplots(
        2, 5, figsize=(22, 6), sharex=True, sharey=True, constrained_layout=True
    )
    plot_two_unicycle_snapshots(ordinary, axes=axes[0], **obstacle_kwargs)
    xlim, ylim = axes[0, 0].get_xlim(), axes[0, 0].get_ylim()
    plot_two_unicycle_snapshots(replay, axes=axes[1], **obstacle_kwargs)
    for row, label in enumerate(("ordinary", "replay")):
        for ax in axes[row]:
            ax.set(xlim=xlim, ylim=ylim)
            ax.set_title(f"{label}, {ax.get_title()}")
    return figure, axes


def plot_sensitivity(sensitivity, ax=None):
    """Per-segment closed-loop sensitivity with the open-loop replay reference."""

    if ax is None:
        figure, ax = plt.subplots(figsize=(5, 3.5))
    else:
        figure = ax.figure
    segments = sorted(sensitivity["closed_loop"])
    medians = [np.median(sensitivity["closed_loop"][k]) for k in segments]
    ax.semilogy(segments, medians, marker="o", label="closed loop (resets on)")
    ax.axhline(
        np.median(sensitivity["open_loop_replay"]),
        color="C3",
        linestyle="--",
        label="open loop, segment 0 (replay)",
    )
    ax.set_xlabel("perturbed segment k")
    ax.set_ylabel(r"median $\|\partial Q_T/\partial P(t_k^+)\|_2$")
    ax.legend()
    return figure, ax
