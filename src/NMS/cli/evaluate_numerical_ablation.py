"""Evaluate and visualize a completed numerical ablation study."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from jax import random
from omegaconf import OmegaConf

from NMS.cli._common import json_value
from NMS.cli.numerical_ablation_study import study_configurations
from NMS.evaluation import (
    evaluate_obstacle_avoidance,
    plot_branch_occupancy,
    plot_inter_agent_distance,
    plot_two_unicycle_controls,
    plot_two_unicycle_snapshots,
    plot_two_unicycle_trajectories,
    save_particle_evolution,
    save_particle_transition,
    two_unicycle_diagnostics,
)
from NMS.problems import build_steering
from NMS.training.transport import empirical_w2_exact

DEFAULT_SAMPLES = 5_000
DEFAULT_SEED = 123
RESULT_COLUMNS = (
    "problem", "run_directory", "num_shooting_nets", "euler_substeps",
    "sinkhorn_terminal_weight", "terminal_w2", "relative_interface_defect",
    "action", "runtime_seconds", "evaluation_samples", "evaluation_seed",
    "status", "artifacts", "error",
)


def _run_paths(run_directory):
    run_directory = Path(run_directory).resolve()
    config = run_directory / "resolved_config.yaml"
    checkpoint = run_directory / "checkpoints" / "final"
    if not config.is_file():
        raise FileNotFoundError(f"missing resolved config: {config}")
    if not (checkpoint / "metadata.json").is_file():
        raise FileNotFoundError(f"missing checkpoint metadata: {checkpoint}")
    if not (checkpoint / "params.msgpack").is_file():
        raise FileNotFoundError(f"missing checkpoint parameters: {checkpoint}")
    return run_directory, config, checkpoint


def _save_figure(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    return str(path)


def _common_metrics(result):
    return {
        "terminal_w2": float(result["w2"]),
        "relative_interface_defect": (
            None if result["relative_interface_defect"] is None
            else float(result["relative_interface_defect"])
        ),
        "action": float(result["action"]),
    }


def evaluate_run(run_directory, *, n_samples=DEFAULT_SAMPLES, seed=DEFAULT_SEED):
    run_directory, config_path, checkpoint_path = _run_paths(run_directory)
    config = OmegaConf.load(config_path)
    problem = str(config.problem.name)
    steering = build_steering(config)
    steering.load_checkpoint(checkpoint_path)
    key = random.PRNGKey(int(seed))
    output_dir = run_directory / "figures" / "evaluation"
    artifacts = {}

    if problem == "gmm":
        obstacle = evaluate_obstacle_avoidance(
            steering,
            n_samples=n_samples,
            n_sub_steps=int(config.train.solver.n_sub_steps),
            key=key,
        )
        w2_squared, w2 = empirical_w2_exact(
            obstacle["trajectory"].x_final,
            obstacle["target_samples"],
            endpoint_geometry=steering.endpoint_geometry,
        )
        result = {
            "w2": w2,
            "relative_interface_defect": obstacle["relative_interface_defect"],
            "action": obstacle["action"],
        }
        artifacts.update(save_particle_evolution(
            obstacle["trajectory"], obstacle["target_samples"],
            potential=steering.potential, projection=steering.projection,
            output_dir=output_dir, tag="evaluation", n_trajectories=n_samples,
            n_snapshot_trajectories=n_samples, animate=True,
        ))
        artifacts["transition"] = save_particle_transition(
            obstacle["trajectory"], obstacle["target_samples"],
            potential=steering.potential, projection=steering.projection,
            output_dir=output_dir, tag="evaluation",
            n_snapshot_trajectories=n_samples, n_path_trajectories=min(100, n_samples),
        )
        del w2_squared
    elif problem == "two_unicycle":
        result = steering.evaluate(n_samples=n_samples, key=key)
        diagnostics = two_unicycle_diagnostics(
            steering, result["trajectory"], result["target_samples"], d_safe=0.5
        )
        figures = {
            "trajectories": plot_two_unicycle_trajectories(
                result["trajectory"], result["target_samples"]
            )[0],
            "snapshots": plot_two_unicycle_snapshots(result["trajectory"])[0],
            "inter_agent_distance": plot_inter_agent_distance(diagnostics)[0],
            "branch_occupancy": plot_branch_occupancy(diagnostics)[0],
            "controls": plot_two_unicycle_controls(result["trajectory"], diagnostics)[0],
        }
        artifacts = {name: _save_figure(fig, output_dir / f"{name}.png")
                     for name, fig in figures.items()}
        (output_dir / "summary.json").write_text(json.dumps(json_value(diagnostics["summary"]), indent=2) + "\n")
    elif problem == "unicycle":
        result = steering.evaluate(n_samples=n_samples, key=key)
        artifacts.update(save_particle_evolution(
            result["trajectory"], result["target_samples"],
            potential=steering.potential, projection=steering.projection,
            output_dir=output_dir, tag="evaluation", n_trajectories=n_samples,
            n_snapshot_trajectories=n_samples, animate=True,
        ))
        artifacts["transition"] = save_particle_transition(
            result["trajectory"], result["target_samples"],
            potential=steering.potential, projection=steering.projection,
            output_dir=output_dir, tag="evaluation",
            n_snapshot_trajectories=n_samples, n_path_trajectories=min(100, n_samples),
        )
    else:
        raise ValueError(f"unsupported ablation problem: {problem}")

    metrics = _common_metrics(result)
    return problem, metrics, {name: str(path) for name, path in artifacts.items()}


def _run_metadata(run_directory):
    config = OmegaConf.load(Path(run_directory) / "resolved_config.yaml")
    training = {}
    metrics_path = Path(run_directory) / "metrics.json"
    if metrics_path.is_file():
        training = json.loads(metrics_path.read_text())
    return config, training


def evaluate_study(study_directory, *, n_samples=DEFAULT_SAMPLES, seed=DEFAULT_SEED):
    study_directory = Path(study_directory).resolve()
    runs_directory = study_directory / "runs"
    run_directories = sorted(path for path in runs_directory.iterdir() if path.is_dir())
    expected = {(p, n, s, w) for p, n, s, w in study_configurations()}
    seen = set()
    rows = []
    for run_directory in run_directories:
        row = {key: None for key in RESULT_COLUMNS}
        row.update({"run_directory": str(run_directory), "evaluation_samples": n_samples,
                    "evaluation_seed": seed, "status": "failed", "error": ""})
        try:
            config, training = _run_metadata(run_directory)
            problem = str(config.problem.name)
            nets = int(config.problem.model.num_shooting_nets)
            steps = int(config.train.solver.n_sub_steps)
            weight = float(config.train.sinkhorn.terminal_weight)
            seen.add((problem, nets, steps, weight))
            problem, metrics, artifacts = evaluate_run(
                run_directory, n_samples=n_samples, seed=seed
            )
            row.update({"problem": problem, "num_shooting_nets": nets,
                        "euler_substeps": steps, "sinkhorn_terminal_weight": weight,
                        **metrics, "runtime_seconds": training.get("runtime_seconds"),
                        "artifacts": json.dumps(artifacts), "status": "ok"})
            (run_directory / "evaluation_metrics.json").write_text(
                json.dumps(json_value(row), indent=2) + "\n"
            )
        except Exception as exc:  # Continue evaluating independent runs.
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    missing = sorted(expected - seen)
    duplicates = len(rows) - len(seen)
    if missing:
        rows.append({key: None for key in RESULT_COLUMNS} | {
            "status": "study_grid_error", "error": f"missing configurations: {missing}"
        })
    if duplicates:
        rows.append({key: None for key in RESULT_COLUMNS} | {
            "status": "study_grid_error", "error": f"duplicate run configurations: {duplicates}"
        })

    csv_path = study_directory / "evaluation_results.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (study_directory / "evaluation_results.json").write_text(
        json.dumps(json_value(rows), indent=2) + "\n"
    )
    report = ["# Numerical Ablation Evaluation", "", f"Samples: {n_samples}; seed: {seed}", "",
              "| Problem | Networks | Euler steps | Sinkhorn | W2 | Interface RMSE | Action | Status |", 
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        report.append("| {problem} | {num_shooting_nets} | {euler_substeps} | {sinkhorn_terminal_weight} | {terminal_w2} | {relative_interface_defect} | {action} | {status} |".format(**row))
    report_path = study_directory / "evaluation_report.md"
    report_path.write_text("\n".join(report) + "\n")
    return csv_path, study_directory / "evaluation_results.json", report_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_directory", type=Path)
    parser.add_argument("--n-samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    outputs = evaluate_study(args.study_directory, n_samples=args.n_samples, seed=args.seed)
    print(json.dumps({"csv": str(outputs[0]), "json": str(outputs[1]), "report": str(outputs[2])}, indent=2))


if __name__ == "__main__":
    main()
