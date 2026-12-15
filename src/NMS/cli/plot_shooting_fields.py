"""Plot shooting-network velocity fields from a completed training run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax import random
from omegaconf import OmegaConf

from NMS.evaluation import (
    plot_momentum_comparisons,
    plot_momentum_discrepancy,
    plot_shooting_network_fields,
)
from NMS.evaluation.plotting import _momentum_comparison_data
from NMS.problems import build_steering

DEFAULT_CHECKPOINT = "final"


def _positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return value


def _checkpoint_name(value):
    value = str(value)
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or Path(value).is_absolute()
    ):
        raise argparse.ArgumentTypeError(
            "checkpoint must be a directory name under the run's checkpoints folder"
        )
    return value


def build_parser():
    parser = argparse.ArgumentParser(
        description="Plot every shooting network's physical velocity field."
    )
    parser.add_argument(
        "run_directory",
        type=Path,
        help="run directory containing resolved_config.yaml and checkpoints/",
    )
    parser.add_argument(
        "--n-particles",
        type=_positive_int,
        default=None,
        help="source particles (default: saved evaluation.n_samples)",
    )
    parser.add_argument(
        "--n-ode-steps",
        type=_positive_int,
        default=None,
        help="ODE steps per shooting interval (default: saved train.solver.n_sub_steps)",
    )
    parser.add_argument(
        "--n-particle-comp",
        type=_positive_int,
        default=None,
        help="particles for momentum comparison plots (default: comparison plots disabled)",
    )
    parser.add_argument(
        "--checkpoint",
        type=_checkpoint_name,
        default=DEFAULT_CHECKPOINT,
        help="checkpoint directory name under the run (default: final)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "figure directory "
            "(default: run/figures/shooting_network_fields/<checkpoint>)"
        ),
    )
    return parser


def _run_paths(run_directory, checkpoint):
    run_directory = Path(run_directory).expanduser().resolve()
    if not run_directory.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {run_directory}")
    checkpoint = _checkpoint_name(checkpoint)
    config_path = run_directory / "resolved_config.yaml"
    checkpoint_path = run_directory / "checkpoints" / checkpoint
    if not config_path.is_file():
        raise FileNotFoundError(f"run configuration does not exist: {config_path}")
    if not checkpoint_path.is_dir():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint_path}")
    for filename in ("metadata.json", "params.msgpack"):
        candidate = checkpoint_path / filename
        if not candidate.is_file():
            raise FileNotFoundError(f"checkpoint is missing: {candidate}")
    return run_directory, config_path, checkpoint_path


def _resolved_positive(value, fallback, name):
    resolved = int(fallback if value is None else value)
    if resolved <= 0:
        raise ValueError(f"{name} must be positive")
    return resolved


def _plot_projections(problem_name, configured_projection):
    if problem_name == "two_unicycle":
        return ((1, 2), (4, 5)), ("agent 1", "agent 2")
    if configured_projection is None:
        raise ValueError("the stored problem does not define a two-dimensional projection")
    return (tuple(configured_projection),), None


def evaluate_run(
    run_directory,
    *,
    n_particles=None,
    n_ode_steps=None,
    n_particle_comp=None,
    checkpoint=DEFAULT_CHECKPOINT,
    output_dir=None,
):
    checkpoint = _checkpoint_name(checkpoint)
    run_directory, config_path, checkpoint_path = _run_paths(
        run_directory, checkpoint
    )
    config = OmegaConf.load(config_path)
    n_particles = _resolved_positive(
        n_particles, config.evaluation.n_samples, "n_particles"
    )
    n_ode_steps = _resolved_positive(
        n_ode_steps, config.train.solver.n_sub_steps, "n_ode_steps"
    )
    seed = int(config.get("seed", 0))
    problem_name = str(config.problem.name)

    steering = build_steering(config)
    steering.load_checkpoint(checkpoint_path)
    source_key, rollout_key = random.split(random.PRNGKey(seed))
    source = steering.sample_mu(source_key, n_particles)
    trajectory = steering.rollout(
        source,
        n_sub_steps=n_ode_steps,
        key=rollout_key,
    )
    projections, projection_labels = _plot_projections(
        problem_name, steering.projection
    )
    figures = plot_shooting_network_fields(
        steering,
        trajectory,
        projections=projections,
        projection_labels=projection_labels,
    )
    comparison_particles = (
        n_particles if n_particle_comp is None else n_particle_comp
    )
    discrepancy_data = _momentum_comparison_data(trajectory, comparison_particles)
    discrepancy_figure, _ = plot_momentum_discrepancy(
        trajectory, n_particles=comparison_particles
    )

    output_dir = (
        run_directory / "figures" / "shooting_network_fields" / checkpoint
        if output_dir is None
        else Path(output_dir).expanduser().resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_paths = []
    for segment, (figure, _) in figures.items():
        path = output_dir / f"shooting_network_{segment:03d}.png"
        figure.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(figure)
        figure_paths.append(path)

    discrepancy_path = output_dir / "momentum_discrepancy.png"
    discrepancy_figure.savefig(discrepancy_path, dpi=300, bbox_inches="tight")
    plt.close(discrepancy_figure)

    comparison_paths = []
    if n_particle_comp is not None:
        comparison_figures = plot_momentum_comparisons(
            trajectory,
            projections=projections,
            projection_labels=projection_labels,
            n_particles=n_particle_comp,
        )
        for boundary, (figure, _) in comparison_figures.items():
            path = output_dir / f"momentum_comparison_{boundary:03d}.png"
            figure.savefig(path, dpi=300, bbox_inches="tight")
            plt.close(figure)
            comparison_paths.append(path)

    discrepancy_times, _, discrepancy_left, discrepancy_right, discrepancy_indices = (
        discrepancy_data
    )
    discrepancy_values = jnp.linalg.norm(
        discrepancy_left - discrepancy_right, axis=-1
    ).mean(axis=1)

    manifest = {
        "run_directory": str(run_directory),
        "problem": problem_name,
        "checkpoint": checkpoint,
        "checkpoint_path": str(checkpoint_path),
        "n_particles": n_particles,
        "n_ode_steps": n_ode_steps,
        "seed": seed,
        "projections": [list(projection) for projection in projections],
        "output_directory": str(output_dir),
        "figures": [str(path) for path in figure_paths],
        "momentum_discrepancy_figure": str(discrepancy_path),
        "momentum_comparison_figures": [str(path) for path in comparison_paths],
        "n_particle_comp": n_particle_comp,
        "resolved_comparison_particles": int(discrepancy_indices.shape[0]),
        "momentum_boundary_times": [
            float(value) for value in discrepancy_times
        ],
        "momentum_discrepancy": [
            float(value) for value in discrepancy_values
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest["manifest"] = str(manifest_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None):
    args = build_parser().parse_args(argv)
    manifest = evaluate_run(
        args.run_directory,
        n_particles=args.n_particles,
        n_ode_steps=args.n_ode_steps,
        n_particle_comp=args.n_particle_comp,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
