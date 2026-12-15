"""Reproducible double-integrator-drag RK4 shooting study."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import flax.nnx as nnx
import jax
import numpy as np

from NMS.cli._common import write_run_metadata
from NMS.problems import build_steering, load_config

SOLVER_STEP_SWEEP = (
    (10, 1),
    (10, 5),
    (10, 10),
    (10, 15),
    (10, 20),
)
SEGMENT_SWEEP = (
    (1, 150),
    (2, 75),
    (5, 30),
    (10, 15),
    (15, 10),
)
RESULT_COLUMNS = (
    "sweep",
    "seed",
    "num_shooting_nets",
    "rk4_steps_per_segment",
    "total_rk4_steps",
    "w2_distance",
    "action",
    "interface_defect",
    "relative_interface_defect",
    "runtime_seconds",
    "parameter_count",
    "run_directory",
)


@dataclass(frozen=True)
class StudyBudget:
    warmup_steps: int = 500
    warmup_batch_size: int = 1_024
    epochs: int = 750
    total_data: int = 10_000
    batch_size: int = 1_024
    test_fraction: float = 0.2
    evaluation_samples: int = 1_024
    plot_every: int = 751


DEFAULT_STUDY_BUDGET = StudyBudget()


def study_configurations():
    """Return the nine unique configurations in deterministic execution order."""

    return tuple(dict.fromkeys((*SOLVER_STEP_SWEEP, *SEGMENT_SWEEP)))


def sweep_membership(configuration):
    labels = []
    if configuration in SOLVER_STEP_SWEEP:
        labels.append("solver_steps")
    if configuration in SEGMENT_SWEEP:
        labels.append("segments_fixed_total")
    return "+".join(labels)


def total_training_steps(budget: StudyBudget):
    train_count = int(budget.total_data * (1.0 - budget.test_fraction))
    return budget.epochs * (train_count // budget.batch_size)


def configure_study(num_segments, steps_per_segment, budget=DEFAULT_STUDY_BUDGET):
    if (num_segments, steps_per_segment) not in study_configurations():
        raise ValueError(
            f"configuration {(num_segments, steps_per_segment)} is not in the study matrix"
        )
    config = load_config("double_integrator_drag")
    config.seed = 0
    config.problem.model.num_shooting_nets = int(num_segments)
    config.problem.model.width = 32
    config.problem.model.depth = 3
    config.warmup.enabled = True
    config.warmup.steps = int(budget.warmup_steps)
    config.warmup.batch_size = int(budget.warmup_batch_size)
    config.train.epochs = int(budget.epochs)
    config.train.total_data = int(budget.total_data)
    config.train.batch_size = int(budget.batch_size)
    config.train.test_fraction = float(budget.test_fraction)
    config.train.solver.name = "rk4"
    config.train.solver.n_sub_steps = int(steps_per_segment)

    total_steps = total_training_steps(budget)
    if total_steps <= 0:
        raise ValueError("study budget must produce at least one training update")
    config.evaluation.n_samples = int(budget.evaluation_samples)
    config.evaluation.metrics_every = int(total_steps)
    config.evaluation.plot_every = int(budget.plot_every)
    config.checkpoint.save_every = int(total_steps + 1)
    return config, total_steps


def trainable_parameter_count(model):
    state = nnx.state(model, nnx.Param)
    return int(
        sum(np.prod(np.asarray(value).shape, dtype=np.int64) for value in jax.tree.leaves(state))
    )


def _last_metric_row(path):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"no metric rows were written to {path}")
    return rows[-1]


def _optional_float(value):
    return None if value in (None, "") else float(value)


def run_configuration(
    run_directory,
    num_segments,
    steps_per_segment,
    *,
    budget=DEFAULT_STUDY_BUDGET,
):
    """Run and record one configuration in the current fresh process."""

    run_directory = Path(run_directory)
    run_directory.mkdir(parents=True, exist_ok=False)
    config, total_steps = configure_study(num_segments, steps_per_segment, budget)
    write_run_metadata(run_directory, config)

    steering = build_steering(config)
    parameter_count = trainable_parameter_count(steering.model)

    started = time.perf_counter()
    steering.warm_start()
    steering.fit(
        output_dir=run_directory,
        evaluation_config=config.evaluation,
        checkpoint_config=config.checkpoint,
    )
    jax.block_until_ready(nnx.state(steering.model, nnx.Param))
    runtime_seconds = time.perf_counter() - started

    checkpoint = run_directory / "checkpoints" / f"step_{total_steps:06d}"
    if not checkpoint.is_dir():
        raise RuntimeError(f"final checkpoint was not written: {checkpoint}")
    loss_plot = run_directory / "figures" / "training_loss.png"
    if not loss_plot.is_file():
        raise RuntimeError(f"training loss plot was not written: {loss_plot}")
    unexpected_plots = [
        path
        for path in loss_plot.parent.rglob("*")
        if path.is_file() and path != loss_plot
    ]
    if unexpected_plots:
        raise RuntimeError(f"study unexpectedly generated plots: {unexpected_plots}")

    metric = _last_metric_row(run_directory / "metrics.csv")
    if int(metric["global_step"]) != total_steps:
        raise RuntimeError("final metric row does not match the configured training budget")

    configuration = (int(num_segments), int(steps_per_segment))
    result = {
        "sweep": sweep_membership(configuration),
        "seed": 0,
        "num_shooting_nets": configuration[0],
        "rk4_steps_per_segment": configuration[1],
        "total_rk4_steps": configuration[0] * configuration[1],
        "w2_distance": float(metric["w2_distance"]),
        "action": float(metric["action"]),
        "interface_defect": float(metric["interface_defect"]),
        "relative_interface_defect": _optional_float(
            metric["relative_interface_defect"]
        ),
        "runtime_seconds": float(runtime_seconds),
        "parameter_count": parameter_count,
        "run_directory": str(run_directory.resolve()),
    }
    (run_directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _format_float(value):
    return "N/A" if value is None else f"{value:.8g}"


def _report_table(title, configurations, by_configuration):
    lines = [
        f"## {title}",
        "",
        "| Networks | RK4 steps/segment | Total RK4 steps | W2 | Action | "
        "Relative interface defect | Runtime (s) | Parameters |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for configuration in configurations:
        result = by_configuration[configuration]
        lines.append(
            "| {num_shooting_nets} | {rk4_steps_per_segment} | "
            "{total_rk4_steps} | {w2_display} | {action_display} | "
            "{relative_display} | {runtime_seconds:.3f} | {parameter_count} |".format(
                **result,
                w2_display=_format_float(result["w2_distance"]),
                action_display=_format_float(result["action"]),
                relative_display=_format_float(
                    result["relative_interface_defect"]
                ),
            )
        )
    return lines


def write_study_outputs(study_directory, results):
    study_directory = Path(study_directory)
    by_configuration = {
        (row["num_shooting_nets"], row["rk4_steps_per_segment"]): row
        for row in results
    }
    expected = set(study_configurations())
    if set(by_configuration) != expected:
        raise ValueError("results do not cover the nine unique study configurations")

    json_path = study_directory / "study_results.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n")
    csv_path = study_directory / "study_results.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    report_lines = [
        "# Double-Integrator-Drag RK4 Shooting Study",
        "",
        "Seed 0; independent momentum MLPs with width 32 and depth 3; "
        "500 warmup steps; 750 training epochs; exact full-state empirical W2 "
        "on 1,024 held-out samples. Runtime includes warmup, JIT compilation, "
        "training, final evaluation, and final checkpoint writing. It excludes "
        "launcher setup and report aggregation. No uncertainty estimate is "
        "available from a single seed.",
        "",
        *_report_table(
            "Solver steps with 10 shooting networks",
            SOLVER_STEP_SWEEP,
            by_configuration,
        ),
        "",
        *_report_table(
            "Shooting networks with 150 total RK4 steps",
            SEGMENT_SWEEP,
            by_configuration,
        ),
        "",
    ]
    report_path = study_directory / "study_report.md"
    report_path.write_text("\n".join(report_lines))
    return csv_path, json_path, report_path


def default_output_directory():
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    return Path("outputs") / "double_integrator_drag_rk4_study" / stamp


def launch_study(output_directory=None):
    """Launch each timed configuration sequentially in a fresh subprocess."""

    output_directory = (
        default_output_directory() if output_directory is None else Path(output_directory)
    )
    output_directory.mkdir(parents=True, exist_ok=False)
    manifest = {
        "seed": 0,
        "configurations": [
            {
                "num_shooting_nets": segments,
                "rk4_steps_per_segment": steps,
                "total_rk4_steps": segments * steps,
            }
            for segments, steps in study_configurations()
        ],
    }
    (output_directory / "study_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    environment = os.environ.copy()
    source_root = str(Path(__file__).resolve().parents[2])
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        source_root
        if not existing_pythonpath
        else source_root + os.pathsep + existing_pythonpath
    )

    results = []
    for num_segments, steps_per_segment in study_configurations():
        run_directory = (
            output_directory
            / "runs"
            / f"segments_{num_segments:02d}_steps_{steps_per_segment:03d}"
        )
        command = [
            sys.executable,
            "-m",
            "NMS.cli.double_integrator_drag_study",
            "--worker",
            "--run-directory",
            str(run_directory),
            "--segments",
            str(num_segments),
            "--steps-per-segment",
            str(steps_per_segment),
        ]
        subprocess.run(command, check=True, env=environment)
        results.append(json.loads((run_directory / "result.json").read_text()))

    outputs = write_study_outputs(output_directory, results)
    print(f"study results: {outputs[0]}")
    print(f"study report: {outputs[2]}")
    return output_directory


def _parser():
    parser = argparse.ArgumentParser(
        description="Run the double-integrator-drag RK4 shooting study."
    )
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-directory", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--segments", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--steps-per-segment", type=int, help=argparse.SUPPRESS)
    return parser


def main():
    args = _parser().parse_args()
    if args.worker:
        if (
            args.run_directory is None
            or args.segments is None
            or args.steps_per_segment is None
        ):
            raise ValueError("worker mode requires a run directory and configuration")
        run_configuration(
            args.run_directory,
            args.segments,
            args.steps_per_segment,
        )
        return
    launch_study(args.output_directory)


if __name__ == "__main__":
    main()
