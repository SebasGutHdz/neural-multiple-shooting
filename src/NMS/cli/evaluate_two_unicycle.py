"""Evaluate two-unicycle diagnostics from a completed training run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from jax import random
from omegaconf import OmegaConf

from NMS.cli._common import json_value
from NMS.evaluation import (
    plot_branch_occupancy,
    plot_inter_agent_distance,
     plot_two_unicycle_controls,
    plot_two_unicycle_heatmaps,
    plot_two_unicycle_snapshots,
    plot_two_unicycle_trajectories,
    two_unicycle_diagnostics,
)
from NMS.problems import build_steering

DEFAULT_N_SAMPLES = 1_024
DEFAULT_SEED = 123
TIME_RESOLVED_NAMES = (
    "times",
    "distance_mean",
    "distance_p10",
    "distance_p90",
    "distance_min",
    "control_squared_mean",
    "velocity_abs_mean",
    "cumulative_action",
    "cumulative_potential",
    "cumulative_total_action",
    "branch_fractions",
    "crossing_coverage",
    "controller_times",
    "controller_agent1_controls",
    "controller_agent2_controls",
    "controller_agent1_median",
    "controller_agent2_median",
    "controller_agent1_q25",
    "controller_agent2_q25",
    "controller_agent1_q75",
    "controller_agent2_q75",
    "controller_agent1_q10",
    "controller_agent2_q10",
    "controller_agent1_q90",
    "controller_agent2_q90",
)


def _positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return value


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained two-unicycle run directory."
    )
    parser.add_argument(
        "run_directory",
        type=Path,
        help="run directory containing resolved_config.yaml and checkpoints/final",
    )
    parser.add_argument(
        "--n-samples",
        type=_positive_int,
        default=DEFAULT_N_SAMPLES,
        help=f"number of evaluation particles (default: {DEFAULT_N_SAMPLES})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"evaluation PRNG seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="figure/report directory (default: run/figures/two_unicycle_evaluation)",
    )
    return parser


def _run_paths(run_directory):
    run_directory = Path(run_directory).expanduser().resolve()
    if not run_directory.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {run_directory}")
    config_path = run_directory / "resolved_config.yaml"
    checkpoint_path = run_directory / "checkpoints" / "final"
    if not config_path.is_file():
        raise FileNotFoundError(f"run configuration does not exist: {config_path}")
    if not checkpoint_path.is_dir():
        raise FileNotFoundError(f"final checkpoint does not exist: {checkpoint_path}")
    for filename in ("metadata.json", "params.msgpack"):
        candidate = checkpoint_path / filename
        if not candidate.is_file():
            raise FileNotFoundError(f"final checkpoint is missing: {candidate}")
    return run_directory, config_path, checkpoint_path


def _save_figure(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    return path


def obstacle_plot_kwargs(config):
    """Obstacle geometry of the run, for the plotting functions' obstacle_* arguments.

    Returns an empty dict (plotting defaults) when the run config has no
    obstacle term, including configs without a ``problem.potential`` section.
    """

    for term in OmegaConf.select(config, "problem.potential.linear", default=None) or ():
        if term.name == "two_unicycle_gaussian_obstacle":
            kwargs = OmegaConf.to_container(term.get("kwargs", {}) or {}, resolve=True)
            out = {}
            if "centers" in kwargs:
                out["obstacle_centers"] = tuple(tuple(map(float, c)) for c in kwargs["centers"])
            if "radius" in kwargs:
                out["obstacle_radius"] = float(kwargs["radius"])
            if "sharpness" in kwargs:
                out["obstacle_sharpness"] = float(kwargs["sharpness"])
            return out
    return {}


def evaluate_run(
    run_directory,
    *,
    n_samples=DEFAULT_N_SAMPLES,
    seed=DEFAULT_SEED,
    output_dir=None,
):
    n_samples = int(n_samples)
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    seed = int(seed)

    run_directory, config_path, checkpoint_path = _run_paths(run_directory)
    output_dir = (
        run_directory / "figures" / "two_unicycle_evaluation"
        if output_dir is None
        else Path(output_dir).expanduser().resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    config = OmegaConf.load(config_path)
    steering = build_steering(config)
    steering.load_checkpoint(checkpoint_path)
    result = steering.evaluate(n_samples=n_samples, key=random.PRNGKey(seed))
    diagnostics = two_unicycle_diagnostics(
        steering,
        result["trajectory"],
        result["target_samples"],
        d_safe=0.5,
    )
    obstacles = obstacle_plot_kwargs(config)
    summary = dict(diagnostics["summary"])
    if "w2" in result:
        summary["joint_w2"] = result["w2"]

    figures = {
        "trajectories": plot_two_unicycle_trajectories(
            result["trajectory"], result["target_samples"], **obstacles
        )[0],
        "snapshots": plot_two_unicycle_snapshots(result["trajectory"], **obstacles)[0],
        "inter_agent_distance": plot_inter_agent_distance(diagnostics)[0],
        "branch_occupancy": plot_branch_occupancy(diagnostics)[0],
        "controls": plot_two_unicycle_controls(result["trajectory"], diagnostics)[0],
    }
    if "controller_distribution" in diagnostics:
        figures["controller_heatmaps"] = plot_two_unicycle_heatmaps(diagnostics)[0]
    figure_paths = {
        name: _save_figure(figure, output_dir / f"{name}.png")
        for name, figure in figures.items()
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(json_value(summary), indent=2) + "\n")

    arrays = {
        name: np.asarray(jax.device_get(diagnostics[name]))
        for name in TIME_RESOLVED_NAMES
        if name in diagnostics
    }
    diagnostics_path = output_dir / "time_resolved_diagnostics.npz"
    np.savez(diagnostics_path, **arrays)

    return {
        "summary": summary,
        "summary_path": summary_path,
        "diagnostics_path": diagnostics_path,
        "figures": figure_paths,
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    result = evaluate_run(
        args.run_directory,
        n_samples=args.n_samples,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    output = {
        "summary_json": str(result["summary_path"]),
        "time_resolved_diagnostics": str(result["diagnostics_path"]),
        "figures": {key: str(value) for key, value in result["figures"].items()},
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
