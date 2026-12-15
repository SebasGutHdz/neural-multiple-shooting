import csv
import json
from types import SimpleNamespace

import flax.nnx as nnx
import jax.numpy as jnp
import pytest

from NMS.cli.double_integrator_drag_study import (
    SEGMENT_SWEEP,
    SOLVER_STEP_SWEEP,
    StudyBudget,
    configure_study,
    run_configuration,
    study_configurations,
    sweep_membership,
    trainable_parameter_count,
    write_study_outputs,
)
from NMS.models import SegmentedMomentumMLP
from NMS.training.objectives import relative_momentum_interface_defect


def test_relative_interface_defect_matches_normalized_rms():
    trajectory = SimpleNamespace(
        boundary_momentum_left=jnp.asarray([[[3.0, 4.0], [0.0, 2.0]]]),
        boundary_momentum_right=jnp.zeros((1, 2, 2)),
        x_final=jnp.zeros((2, 2)),
    )
    assert float(relative_momentum_interface_defect(trajectory)) == pytest.approx(
        jnp.sqrt(2.0)
    )


def test_relative_interface_defect_is_not_applicable_without_interfaces():
    trajectory = SimpleNamespace(
        boundary_momentum_left=jnp.zeros((0, 2, 2)),
        boundary_momentum_right=jnp.zeros((0, 2, 2)),
        x_final=jnp.zeros((2, 2)),
    )
    assert relative_momentum_interface_defect(trajectory) is None


def test_study_matrix_has_nine_unique_runs_and_one_shared_configuration():
    configurations = study_configurations()
    assert len(configurations) == len(set(configurations)) == 9
    assert all(segments == 10 for segments, _ in SOLVER_STEP_SWEEP)
    assert [segments * steps for segments, steps in SEGMENT_SWEEP] == [150] * 5
    assert sweep_membership((10, 15)) == "solver_steps+segments_fixed_total"

    config, total_steps = configure_study(10, 15)
    assert total_steps == 5_250
    assert config.seed == 0
    assert config.problem.model.num_shooting_nets == 10
    assert config.problem.model.width == 32
    assert config.problem.model.depth == 3
    assert config.train.solver.name == "rk4"
    assert config.train.solver.n_sub_steps == 15
    assert config.evaluation.metrics_every == total_steps
    assert config.evaluation.plot_every == 751
    assert config.checkpoint.save_every > total_steps


@pytest.mark.parametrize("num_segments", (1, 2, 5, 10, 15))
def test_independent_model_parameter_count(num_segments):
    model = SegmentedMomentumMLP(
        4,
        32,
        3,
        num_segments,
        rngs=nnx.Rngs(0),
    )
    assert trainable_parameter_count(model) == 2_404 * num_segments


def test_study_worker_smoke_writes_metrics_checkpoint_and_loss_plot(tmp_path):
    budget = StudyBudget(
        warmup_steps=1,
        warmup_batch_size=4,
        epochs=1,
        total_data=10,
        batch_size=4,
        test_fraction=0.2,
        evaluation_samples=2,
        plot_every=2,
    )
    run_directory = tmp_path / "run"
    result = run_configuration(
        run_directory,
        10,
        1,
        budget=budget,
    )

    assert result["seed"] == 0
    assert result["num_shooting_nets"] == 10
    assert result["total_rk4_steps"] == 10
    assert result["parameter_count"] == 24_040
    assert result["relative_interface_defect"] is not None
    assert (run_directory / "figures" / "training_loss.png").is_file()
    assert not list((run_directory / "figures").glob("epoch_*"))
    assert (run_directory / "checkpoints" / "step_000002").is_dir()
    assert (run_directory / "result.json").is_file()

    with (run_directory / "training_history.csv").open(newline="") as handle:
        training_rows = list(csv.DictReader(handle))
    assert [row["global_step"] for row in training_rows] == ["1", "2"]

    with (run_directory / "metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["relative_interface_defect"]


def test_study_report_reuses_shared_result_in_both_tables(tmp_path):
    results = []
    for index, (segments, steps) in enumerate(study_configurations(), start=1):
        results.append(
            {
                "sweep": sweep_membership((segments, steps)),
                "seed": 0,
                "num_shooting_nets": segments,
                "rk4_steps_per_segment": steps,
                "total_rk4_steps": segments * steps,
                "w2_distance": float(index),
                "action": float(index + 1),
                "interface_defect": float(index + 2),
                "relative_interface_defect": (
                    None if segments == 1 else float(index + 3)
                ),
                "runtime_seconds": float(index + 4),
                "parameter_count": 2_404 * segments,
                "run_directory": str(tmp_path / f"run_{index}"),
            }
        )

    csv_path, json_path, report_path = write_study_outputs(tmp_path, results)
    assert len(list(csv.DictReader(csv_path.open()))) == 9
    assert len(json.loads(json_path.read_text())) == 9
    report = report_path.read_text()
    assert report.count("| 10 | 15 | 150 |") == 2
    assert "| 1 | 150 | 150 |" in report
    assert "N/A" in report
