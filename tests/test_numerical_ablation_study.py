import json

from NMS.cli.numerical_ablation_study import (
    DEPTH,
    SHOOTING_NETWORKS,
    WIDTH,
    configure_study,
    euler_substeps,
    study_configurations,
    write_study_outputs,
)


def test_ablation_grid_has_27_configurations_and_paired_euler_steps():
    assert len(study_configurations()) == 27
    assert {nets: euler_substeps(nets) for nets in SHOOTING_NETWORKS} == {
        5: 60, 10: 30, 15: 20
    }
    assert {row[2] for row in study_configurations()} == {20, 30, 60}


def test_configure_study_applies_requested_overrides():
    config = configure_study("unicycle", 10, 400)
    assert config.seed == 0
    assert config.problem.model.num_shooting_nets == 10
    assert config.problem.model.width == WIDTH == 128
    assert config.problem.model.depth == DEPTH == 3
    assert config.train.solver.name == "euler"
    assert config.train.solver.n_sub_steps == 30
    assert config.train.sinkhorn.terminal_weight == 400


def test_write_study_outputs_validates_and_writes_complete_grid(tmp_path):
    results = []
    for problem, nets, steps, weight in study_configurations():
        results.append({
            "problem": problem,
            "seed": 0,
            "num_shooting_nets": nets,
            "euler_substeps": steps,
            "width": 128,
            "depth": 3,
            "sinkhorn_terminal_weight": weight,
            "terminal_w2": 1.0,
            "relative_interface_defect": 2.0,
            "action": 3.0,
            "runtime_seconds": 4.0,
            "run_directory": str(tmp_path / "run"),
            "checkpoint": str(tmp_path / "checkpoint"),
        })
    outputs = write_study_outputs(tmp_path, results)
    assert all(path.is_file() for path in outputs)
    assert len(json.loads((tmp_path / "study_results.json").read_text())) == 27
    assert len((tmp_path / "study_report.md").read_text().splitlines()) == 33
