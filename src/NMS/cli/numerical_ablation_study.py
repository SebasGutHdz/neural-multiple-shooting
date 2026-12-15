"""CUDA numerical-parameter ablation study for the three transport problems."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import flax.nnx as nnx
import jax
import numpy as np

from NMS.cli._common import write_run_metadata
from NMS.problems import build_steering, load_config

PROBLEMS = ("gmm", "unicycle", "two_unicycle")
SHOOTING_NETWORKS = (5, 10, 15)
SINKHORN_WEIGHTS = (100.0, 250.0, 400.0)
WIDTH = 128
DEPTH = 3
SEED = 0
RESULT_COLUMNS = (
    "problem", "seed", "num_shooting_nets", "euler_substeps",
    "width", "depth", "sinkhorn_terminal_weight", "terminal_w2",
    "relative_interface_defect", "action", "runtime_seconds",
    "run_directory", "checkpoint",
)


def euler_substeps(num_shooting_nets: int) -> int:
    """Return ceil(300/K), where K is the number of shooting networks."""
    if int(num_shooting_nets) <= 0:
        raise ValueError("num_shooting_nets must be positive")
    return math.ceil(300 / int(num_shooting_nets))


def study_configurations():
    return tuple(
        (problem, nets, euler_substeps(nets), weight)
        for problem in PROBLEMS
        for nets in SHOOTING_NETWORKS
        for weight in SINKHORN_WEIGHTS
    )


def configure_study(problem: str, num_shooting_nets: int, sinkhorn_weight: float):
    if problem not in PROBLEMS:
        raise ValueError(f"unsupported problem: {problem}")
    if num_shooting_nets not in SHOOTING_NETWORKS:
        raise ValueError("num_shooting_nets is not in the study grid")
    if float(sinkhorn_weight) not in SINKHORN_WEIGHTS:
        raise ValueError("sinkhorn_weight is not in the study grid")
    config = load_config(problem)
    config.seed = SEED
    config.problem.model.num_shooting_nets = int(num_shooting_nets)
    config.problem.model.width = WIDTH
    config.problem.model.depth = DEPTH
    config.train.solver.name = "euler"
    config.train.solver.n_sub_steps = euler_substeps(num_shooting_nets)
    config.train.sinkhorn.terminal_weight = float(sinkhorn_weight)
    return config


def trainable_parameter_count(model):
    state = nnx.state(model, nnx.Param)
    return int(sum(np.prod(np.asarray(v).shape) for v in jax.tree.leaves(state)))


def run_configuration(run_directory, problem, num_shooting_nets, sinkhorn_weight):
    run_directory = Path(run_directory)
    run_directory.mkdir(parents=True, exist_ok=False)
    config = configure_study(problem, num_shooting_nets, sinkhorn_weight)
    write_run_metadata(run_directory, config)
    steering = build_steering(config)
    started = time.perf_counter()
    steering.warm_start()
    steering.fit(
        output_dir=run_directory,
        evaluation_config=config.evaluation,
        checkpoint_config=config.checkpoint,
    )
    checkpoint = steering.save_checkpoint(run_directory / "checkpoints" / "final")
    jax.block_until_ready(nnx.state(steering.model, nnx.Param))
    runtime_seconds = time.perf_counter() - started
    evaluation = steering.evaluate(n_samples=int(config.evaluation.n_samples))
    result = {
        "problem": problem,
        "seed": SEED,
        "num_shooting_nets": int(num_shooting_nets),
        "euler_substeps": euler_substeps(num_shooting_nets),
        "width": WIDTH,
        "depth": DEPTH,
        "sinkhorn_terminal_weight": float(sinkhorn_weight),
        "terminal_w2": float(evaluation["w2"]),
        "relative_interface_defect": (
            None if evaluation["relative_interface_defect"] is None
            else float(evaluation["relative_interface_defect"])
        ),
        "action": float(evaluation["action"]),
        "runtime_seconds": float(runtime_seconds),
        "run_directory": str(run_directory.resolve()),
        "checkpoint": str(Path(checkpoint).resolve()),
    }
    (run_directory / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _validate_results(results):
    expected = set(study_configurations())
    actual = {
        (r["problem"], r["num_shooting_nets"], r["euler_substeps"], r["sinkhorn_terminal_weight"])
        for r in results
    }
    if len(results) != 27 or actual != expected:
        raise ValueError("results do not cover the exact 27-run ablation grid")


def write_study_outputs(study_directory, results):
    study_directory = Path(study_directory)
    _validate_results(results)
    (study_directory / "study_results.json").write_text(json.dumps(results, indent=2) + "\n")
    with (study_directory / "study_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)
    lines = [
        "# CUDA-3 Numerical Ablation Study", "",
        "Seed 0; independent networks with width 128 and depth 3; "
        "Euler substeps are ceil(300 / shooting networks). Runtime includes "
        "warm start, training, and final checkpoint save, but excludes evaluation.", "",
        "| Problem | Networks | Euler steps | Sinkhorn weight | Terminal W2 | "
        "Relative interface RMSE | Action | Runtime (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        values = [
            row["problem"], row["num_shooting_nets"], row["euler_substeps"],
            f'{row["sinkhorn_terminal_weight"]:g}', f'{row["terminal_w2"]:.8g}',
            "N/A" if row["relative_interface_defect"] is None else f'{row["relative_interface_defect"]:.8g}',
            f'{row["action"]:.8g}', f'{row["runtime_seconds"]:.3f}',
        ]
        lines.append("| " + " | ".join(map(str, values)) + " |")
    report = study_directory / "study_report.md"
    report.write_text("\n".join(lines) + "\n")
    return (
        study_directory / "study_results.csv",
        study_directory / "study_results.json",
        report,
    )


def default_output_directory():
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    return Path("outputs") / "cuda3_numerical_ablation" / stamp


def launch_study(output_directory=None):
    output_directory = Path(output_directory or default_output_directory())
    output_directory.mkdir(parents=True, exist_ok=False)
    manifest = {
        "seed": SEED, "cuda_device": 3, "width": WIDTH, "depth": DEPTH,
        "configurations": [
            {"problem": p, "num_shooting_nets": n, "euler_substeps": s,
             "sinkhorn_terminal_weight": w}
            for p, n, s, w in study_configurations()
        ],
    }
    (output_directory / "study_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = "3"
    source_root = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = source_root + os.pathsep + environment.get("PYTHONPATH", "")
    results = []
    for problem, nets, _steps, weight in study_configurations():
        run_directory = output_directory / "runs" / f"{problem}_nets{nets}_sinkhorn{weight:g}"
        command = [sys.executable, "-m", "NMS.cli.numerical_ablation_study", "--worker",
                   "--run-directory", str(run_directory), "--problem", problem,
                   "--num-shooting-nets", str(nets), "--sinkhorn-weight", str(weight)]
        subprocess.run(command, check=True, env=environment)
        results.append(json.loads((run_directory / "metrics.json").read_text()))
    outputs = write_study_outputs(output_directory, results)
    print(f"study results: {outputs[0]}")
    print(f"study report: {outputs[2]}")
    return output_directory


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-directory", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--problem", choices=PROBLEMS)
    parser.add_argument("--num-shooting-nets", type=int)
    parser.add_argument("--sinkhorn-weight", type=float)
    return parser


def main():
    args = _parser().parse_args()
    if args.worker:
        if args.run_directory is None or args.problem is None or args.num_shooting_nets is None or args.sinkhorn_weight is None:
            raise ValueError("worker mode requires run directory, problem, networks, and Sinkhorn weight")
        run_configuration(args.run_directory, args.problem, args.num_shooting_nets, args.sinkhorn_weight)
    else:
        launch_study(args.output_directory)


if __name__ == "__main__":
    main()
