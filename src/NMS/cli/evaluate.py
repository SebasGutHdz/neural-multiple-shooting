"""Hydra entrypoint for checkpoint evaluation."""

import argparse
import json

import jax
import numpy as np

from NMS.cli._common import (
    compose_cli_config,
    create_run_directory,
    json_value,
    resolve_problem_config,
    write_run_metadata,
)
from NMS.evaluation import (
    controller_distribution,
    plot_controller_distributions,
    plot_controller_heatmaps,
    save_particle_evolution,
)
from NMS.problems import build_steering


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--animate",
        action="store_true",
        help="also save a particle-evolution GIF",
    )
    args, overrides = parser.parse_known_args()
    config = compose_cli_config(overrides=overrides)
    if args.animate:
        config.evaluation.animate = True
    if not config.checkpoint_path:
        raise ValueError("set checkpoint_path=/path/to/checkpoint")
    config = resolve_problem_config(config)
    output = create_run_directory()
    write_run_metadata(output, config)
    steering = build_steering(config)
    steering.load_checkpoint(config.checkpoint_path)
    result = steering.evaluate(n_samples=int(config.evaluation.n_samples))
    serializable = {
        key: value
        for key, value in result.items()
        if key not in {"trajectory", "target_samples"}
    }
    (output / "metrics.json").write_text(
        json.dumps(json_value(serializable), indent=2) + "\n"
    )
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    control_indices = tuple(range(min(2, steering.control_dim)))
    labels = (
        ("v", "ω")
        if config.problem.name == "unicycle"
        else tuple(f"$v_{index}$" for index in control_indices)
    )
    distribution = controller_distribution(
        steering, result["trajectory"], control_indices=control_indices
    )
    figures = {
        "controller_distributions": plot_controller_distributions(
            distribution, labels=labels
        )[0],
        "controller_heatmaps": plot_controller_heatmaps(
            distribution, labels=labels
        )[0],
    }
    for name, figure in figures.items():
        figure.savefig(figure_dir / f"{name}.png", dpi=300, bbox_inches="tight")
        figure.clf()
    save_particle_evolution(
        result["trajectory"],
        result["target_samples"],
        potential=steering.potential,
        projection=steering.projection,
        output_dir=figure_dir,
        tag=str(config.problem.name),
        n_trajectories=int(config.evaluation.n_samples),
        n_snapshot_trajectories=int(config.evaluation.n_samples),
        animate=bool(config.evaluation.animate),
    )
    np.savez(figure_dir / "controller_distribution.npz", **{
        key: np.asarray(jax.device_get(value)) for key, value in distribution.items()
    })
    print(json.dumps(json_value(serializable), indent=2))


if __name__ == "__main__":
    main()
