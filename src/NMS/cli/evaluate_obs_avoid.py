"""Evaluate obstacle-avoidance quantities from a completed training run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from omegaconf import OmegaConf

from NMS.config import SinkhornConfig
from NMS.evaluation import (
    evaluate_obstacle_avoidance,
    save_particle_evolution,
    save_particle_transition,
)
from NMS.problems import build_steering

DEFAULT_N_SAMPLES = 10_000
ONLINE_SINKHORN_BATCH_SIZE = 1_024
EVALUATION_SINKHORN_MIN_ITERATIONS = 2_000
RESULT_COLUMNS = (
    "n_samples",
    "n_ode_steps",
    "animate",
    "action",
    "kinetic_integral",
    "linear_potential_integral",
    "internal_potential_integral",
    "interaction_potential_integral",
    "terminal_sinkhorn",
    "relative_interface_defect",
    "sinkhorn_epsilon",
    "sinkhorn_max_iterations",
    "sinkhorn_batch_size",
    "sinkhorn_converged",
)


def _positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return value


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate action, signed potential components, terminal Sinkhorn, "
            "and shooting-interface defects for an obstacle-avoidance run."
        )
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
        "--n-ode-steps",
        type=_positive_int,
        default=None,
        help="ODE steps per shooting interval (default: saved solver setting)",
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help="also save figures/evaluation/evaluation_evolution.gif",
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


def _append_results(path, row):
    path = Path(path)
    write_header = not path.exists() or path.stat().st_size == 0
    if not write_header:
        with path.open(newline="") as handle:
            existing_header = next(csv.reader(handle), [])
        if tuple(existing_header) != RESULT_COLUMNS:
            raise ValueError(
                f"existing results file has incompatible columns: {path}"
            )
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return path


def evaluate_run(
    run_directory,
    *,
    n_samples=DEFAULT_N_SAMPLES,
    n_ode_steps=None,
    animate=False,
):
    n_samples = int(n_samples)
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if n_ode_steps is not None:
        n_ode_steps = int(n_ode_steps)
        if n_ode_steps <= 0:
            raise ValueError("n_ode_steps must be positive")

    run_directory, config_path, checkpoint_path = _run_paths(run_directory)
    config = OmegaConf.load(config_path)
    if n_ode_steps is None:
        n_ode_steps = int(config.train.solver.n_sub_steps)
    if n_ode_steps <= 0:
        raise ValueError("saved train.solver.n_sub_steps must be positive")

    steering = build_steering(config)
    steering.load_checkpoint(checkpoint_path)
    saved_sinkhorn = steering.train_config.sinkhorn
    evaluation_sinkhorn = SinkhornConfig(
        epsilon=saved_sinkhorn.epsilon,
        max_iterations=max(
            saved_sinkhorn.max_iterations,
            EVALUATION_SINKHORN_MIN_ITERATIONS,
        ),
        terminal_weight=saved_sinkhorn.terminal_weight,
    )
    result = evaluate_obstacle_avoidance(
        steering,
        n_samples=n_samples,
        n_sub_steps=n_ode_steps,
        online_sinkhorn_batch_size=ONLINE_SINKHORN_BATCH_SIZE,
        sinkhorn_config=evaluation_sinkhorn,
    )
    artifacts = save_particle_evolution(
        result["trajectory"],
        result["target_samples"],
        potential=steering.potential,
        projection=steering.projection,
        output_dir=run_directory / "figures" / "evaluation",
        tag="evaluation",
        n_trajectories=n_samples,
        n_snapshot_trajectories=n_samples,
        animate=bool(animate),
    )
    artifacts["transition"] = save_particle_transition(
        result["trajectory"],
        result["target_samples"],
        potential=steering.potential,
        projection=steering.projection,
        output_dir=run_directory / "figures" / "evaluation",
        tag="evaluation",
        n_snapshot_trajectories=n_samples,
        n_path_trajectories=min(100, n_samples),
    )

    relative_defect = result["relative_interface_defect"]
    row = {
        "n_samples": n_samples,
        "n_ode_steps": n_ode_steps,
        "animate": bool(animate),
        "action": float(result["action"]),
        "kinetic_integral": float(result["kinetic_integral"]),
        "linear_potential_integral": float(result["linear_potential_integral"]),
        "internal_potential_integral": float(result["internal_potential_integral"]),
        "interaction_potential_integral": float(
            result["interaction_potential_integral"]
        ),
        "terminal_sinkhorn": float(result["terminal_sinkhorn"]),
        "relative_interface_defect": (
            None if relative_defect is None else float(relative_defect)
        ),
        "sinkhorn_epsilon": float(evaluation_sinkhorn.epsilon),
        "sinkhorn_max_iterations": int(evaluation_sinkhorn.max_iterations),
        "sinkhorn_batch_size": ONLINE_SINKHORN_BATCH_SIZE,
        "sinkhorn_converged": bool(result["sinkhorn_converged"]),
    }
    results_path = _append_results(run_directory / "results.csv", row)
    return row, artifacts, results_path


def main(argv=None):
    args = build_parser().parse_args(argv)
    row, artifacts, results_path = evaluate_run(
        args.run_directory,
        n_samples=args.n_samples,
        n_ode_steps=args.n_ode_steps,
        animate=args.animate,
    )
    output = {
        "metrics": {
            key: ("N/A" if key == "relative_interface_defect" and value is None else value)
            for key, value in row.items()
        },
        "results_csv": str(results_path),
        "figures": {key: str(value) for key, value in artifacts.items()},
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
