"""Interface-consistency diagnostics for a completed training run.

Evaluates the trained model only: replay without interior resets, optional greedy
interface removal, momentum sensitivity with and without resets, and the curl of
each momentum network. Results go to RUN/consistency/ (JSON and figures).

The default sampling key follows ``NMS.cli.evaluate_obs_avoid``, so the ordinary
rollout reproduces that evaluator's action and terminal Sinkhorn for the same
number of samples and ODE steps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import matplotlib
import numpy as np
from jax import random
from omegaconf import OmegaConf

from NMS.cli.evaluate_obs_avoid import (
    DEFAULT_N_SAMPLES,
    EVALUATION_SINKHORN_MIN_ITERATIONS,
    ONLINE_SINKHORN_BATCH_SIZE,
    _positive_int,
    _run_paths,
)
from NMS.config import SinkhornConfig
from NMS.evaluation.consistency import (
    curl_ratio,
    greedy_interface_removal,
    momentum_sensitivity,
    plot_greedy_removal,
    plot_replay_deviation,
    plot_replay_snapshots,
    plot_sensitivity,
    plot_two_unicycle_replay_snapshots,
    replay_comparison,
    replay_mask,
    summarize_curl,
    summarize_sensitivity,
)
from NMS.problems import build_steering

matplotlib.use("Agg")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--n-samples", type=_positive_int, default=DEFAULT_N_SAMPLES)
    parser.add_argument("--n-ode-steps", type=_positive_int, default=None)
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="remove interior interfaces one at a time (zero-shot)",
    )
    parser.add_argument(
        "--greedy-n-samples",
        type=_positive_int,
        default=2_048,
        help="particles used by the greedy search (first ones of the evaluation set)",
    )
    parser.add_argument(
        "--sensitivity",
        type=int,
        default=0,
        help="number of probe particles for momentum sensitivity (0 skips)",
    )
    parser.add_argument(
        "--sensitivity-ensemble",
        type=_positive_int,
        default=1_024,
        help="ensemble size for the sensitivity rollouts",
    )
    parser.add_argument("--curl", action="store_true", help="curl ratio of each network")
    parser.add_argument(
        "--curl-n-samples", type=_positive_int, default=2_000
    )
    parser.add_argument(
        "--snapshots",
        action="store_true",
        help="ordinary vs replay particle snapshots (shared limits)",
    )
    parser.add_argument(
        "--snapshots-only",
        action="store_true",
        help="only the replay snapshot figure: skip metrics and all other diagnostics",
    )
    parser.add_argument("--snapshot-particles", type=_positive_int, default=1_000)
    parser.add_argument(
        "--tag", default="consistency", help="output file stem inside RUN/consistency/"
    )
    return parser


def _json_ready(value):
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (np.ndarray, jnp.ndarray)):
        return np.asarray(value).tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def normalize_legacy_config(config):
    """Accept run configs written before the model-architecture option was removed.

    ``problem.model.architecture`` is dropped only when it names the independent
    per-segment networks (the only architecture this code implements); a top-level
    ``model`` override block is dropped only when all its entries are null.
    Checkpoint loading still validates dimensions and model structure.
    """

    problem_model = config.problem.get("model")
    if problem_model is not None and "architecture" in problem_model:
        architecture = problem_model.architecture
        if architecture not in (None, "independent"):
            raise ValueError(f"unsupported legacy model architecture: {architecture!r}")
        problem_model.pop("architecture")
    override = config.get("model")
    if override is not None:
        if any(value is not None for value in override.values()):
            raise ValueError(
                f"unsupported legacy top-level model override: {dict(override)}"
            )
        config.pop("model")
    return config


def _replay_snapshot_figure(config, steering, ordinary, replay, target, n_particles):
    if config.problem.name == "two_unicycle":
        obstacle = dict(config.problem.potential.linear[0].kwargs)
        figure, _ = plot_two_unicycle_replay_snapshots(
            ordinary,
            replay,
            obstacle_centers=tuple(tuple(c) for c in obstacle["centers"]),
            obstacle_radius=float(obstacle["radius"]),
            obstacle_sharpness=float(obstacle["sharpness"]),
        )
    else:
        figure, _ = plot_replay_snapshots(
            ordinary,
            replay,
            target,
            potential=steering.potential,
            projection=steering.projection,
            n_particles=n_particles,
        )
    return figure


def evaluate_consistency(
    run_directory,
    *,
    n_samples=DEFAULT_N_SAMPLES,
    n_ode_steps=None,
    greedy=False,
    greedy_n_samples=2_048,
    sensitivity=0,
    sensitivity_ensemble=1_024,
    curl=False,
    curl_n_samples=2_000,
    snapshots=False,
    snapshots_only=False,
    snapshot_particles=1_000,
    tag="consistency",
):
    run_directory, config_path, checkpoint_path = _run_paths(run_directory)
    config = normalize_legacy_config(OmegaConf.load(config_path))
    if n_ode_steps is None:
        n_ode_steps = int(config.train.solver.n_sub_steps)
    steering = build_steering(config)
    steering.load_checkpoint(checkpoint_path)
    saved = steering.train_config.sinkhorn
    sinkhorn_config = SinkhornConfig(
        epsilon=saved.epsilon,
        max_iterations=max(saved.max_iterations, EVALUATION_SINKHORN_MIN_ITERATIONS),
        terminal_weight=saved.terminal_weight,
    )
    # Same key derivation as evaluate_obstacle_avoidance.
    steering.key, key = random.split(steering.key)
    key_source, key_target, key_rollout = random.split(key, 3)
    source = steering.sample_mu(key_source, n_samples)
    target = steering.sample_nu(key_target, n_samples)

    output_dir = run_directory / "consistency"
    output_dir.mkdir(parents=True, exist_ok=True)
    num_segments = int(steering.model.num_segments)
    result = {
        "run_directory": str(run_directory),
        "num_segments": num_segments,
        "n_samples": int(n_samples),
        "n_ode_steps": int(n_ode_steps),
        "solver": steering.solver.name,
        "sinkhorn_epsilon": float(sinkhorn_config.epsilon),
        "sinkhorn_max_iterations": int(sinkhorn_config.max_iterations),
    }
    figures = {}

    if snapshots_only:
        # Figures only: same source, target and key as the full evaluation, so the
        # rollouts are identical; metrics (Sinkhorn, pairwise diagnostics) are skipped.
        if num_segments < 2:
            raise ValueError("replay snapshots need at least two segments")
        ordinary = steering.rollout(source, n_sub_steps=n_ode_steps, key=key_rollout)
        replay = steering.rollout(
            source,
            n_sub_steps=n_ode_steps,
            key=key_rollout,
            reset_mask=replay_mask(num_segments),
        )
        figure = _replay_snapshot_figure(
            config, steering, ordinary, replay, target, snapshot_particles
        )
        path = output_dir / f"{tag}_replay_snapshots.png"
        figure.savefig(path, dpi=200, bbox_inches="tight")
        return result, None, {"replay_snapshots": path}

    if num_segments > 1:
        comparison = replay_comparison(
            steering,
            source,
            target,
            key=key_rollout,
            n_sub_steps=n_ode_steps,
            sinkhorn_config=sinkhorn_config,
            online_sinkhorn_batch_size=ONLINE_SINKHORN_BATCH_SIZE,
        )
        ordinary, _ = comparison["trajectories"]
        deviation = dict(comparison["deviation"])
        result["replay"] = {
            "ordinary": comparison["ordinary"],
            "replay": comparison["masked"],
            "path_rms": deviation["path_rms"],
            "terminal_rms": deviation["terminal_rms"],
            "max_rms_over_time": deviation["max_rms_over_time"],
            "rms_over_time": deviation["rms_over_time"],
            "times": deviation["times"],
        }
        figure, _ = plot_replay_deviation(comparison)
        figures["replay_deviation"] = output_dir / f"{tag}_replay_deviation.png"
        figure.savefig(figures["replay_deviation"], dpi=150, bbox_inches="tight")
        if snapshots:
            ordinary, replay = comparison["trajectories"]
            figure = _replay_snapshot_figure(
                config, steering, ordinary, replay, target, snapshot_particles
            )
            figures["replay_snapshots"] = output_dir / f"{tag}_replay_snapshots.png"
            figure.savefig(figures["replay_snapshots"], dpi=200, bbox_inches="tight")
    else:
        ordinary = steering.rollout(source, n_sub_steps=n_ode_steps, key=key_rollout)
        result["replay"] = None

    if greedy and num_segments > 1:
        count = min(int(greedy_n_samples), int(n_samples))
        records = greedy_interface_removal(
            steering,
            source[:count],
            target[:count],
            key=key_rollout,
            n_sub_steps=n_ode_steps,
            sinkhorn_config=sinkhorn_config,
            online_sinkhorn_batch_size=min(ONLINE_SINKHORN_BATCH_SIZE, count),
        )
        result["greedy"] = {"n_samples": count, "records": records}
        figure, _ = plot_greedy_removal(records)
        figures["greedy"] = output_dir / f"{tag}_greedy.png"
        figure.savefig(figures["greedy"], dpi=150, bbox_inches="tight")

    if sensitivity > 0:
        count = min(int(sensitivity_ensemble), int(n_samples))
        probes = np.arange(min(int(sensitivity), count))
        values = momentum_sensitivity(
            steering,
            source[:count],
            probe_indices=probes,
            key=key_rollout,
            n_sub_steps=n_ode_steps,
        )
        result["sensitivity"] = {
            "ensemble": count,
            "n_probes": int(probes.size),
            "summary": summarize_sensitivity(values),
            "closed_loop": values["closed_loop"],
            "open_loop_replay": values["open_loop_replay"],
        }
        figure, _ = plot_sensitivity(values)
        figures["sensitivity"] = output_dir / f"{tag}_sensitivity.png"
        figure.savefig(figures["sensitivity"], dpi=150, bbox_inches="tight")

    if curl:
        count = min(int(curl_n_samples), int(n_samples))
        positions = [ordinary.segment_positions[k, 0, :count] for k in range(num_segments)]
        result["curl"] = summarize_curl(curl_ratio(steering.model, positions))

    output = output_dir / f"{tag}.json"
    output.write_text(json.dumps(_json_ready(result), indent=2) + "\n")
    return result, output, figures


def main(argv=None):
    args = build_parser().parse_args(argv)
    result, output, figures = evaluate_consistency(
        args.run_directory,
        n_samples=args.n_samples,
        n_ode_steps=args.n_ode_steps,
        greedy=args.greedy,
        greedy_n_samples=args.greedy_n_samples,
        sensitivity=args.sensitivity,
        sensitivity_ensemble=args.sensitivity_ensemble,
        curl=args.curl,
        curl_n_samples=args.curl_n_samples,
        snapshots=args.snapshots,
        snapshots_only=args.snapshots_only,
        snapshot_particles=args.snapshot_particles,
        tag=args.tag,
    )
    summary = {"output": str(output), "figures": {k: str(v) for k, v in figures.items()}}
    if result.get("replay"):
        summary["ordinary"] = result["replay"]["ordinary"]
        summary["replay"] = result["replay"]["replay"]
        summary["replay_path_rms"] = result["replay"]["path_rms"]
    if "sensitivity" in result:
        summary["sensitivity"] = result["sensitivity"]["summary"]
    if "curl" in result:
        summary["curl"] = result["curl"]
    print(json.dumps(_json_ready(summary), indent=2))


if __name__ == "__main__":
    main()
