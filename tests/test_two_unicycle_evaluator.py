from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from NMS import Trajectory
from NMS.cli import evaluate_two_unicycle


def _fake_run_directory(tmp_path):
    run_directory = tmp_path / "run"
    checkpoint = run_directory / "checkpoints" / "final"
    checkpoint.mkdir(parents=True)
    (checkpoint / "metadata.json").write_text("{}")
    (checkpoint / "params.msgpack").write_bytes(b"params")
    (run_directory / "resolved_config.yaml").write_text("problem:\n  name: two_unicycle\n")
    return run_directory


def _trajectory():
    segment_positions = jnp.zeros((1, 2, 3, 6))
    segment_momenta = jnp.zeros_like(segment_positions)
    return Trajectory(
        times=jnp.asarray([0.0, 1.0]),
        segment_times=jnp.asarray([[0.0, 1.0]]),
        positions=segment_positions[0],
        momenta=segment_momenta[0],
        segment_positions=segment_positions,
        segment_momenta=segment_momenta,
        boundary_momentum_left=jnp.zeros((0, 3, 6)),
        boundary_momentum_right=jnp.zeros((0, 3, 6)),
        boundary_hamiltonian_left=jnp.zeros((0, 3)),
        boundary_hamiltonian_right=jnp.zeros((0, 3)),
        x_final=segment_positions[0, -1],
        x_initial=segment_positions[0, 0],
    )


def _diagnostics():
    return {
        "summary": {"action": jnp.asarray(1.5)},
        "times": jnp.asarray([0.0, 1.0]),
        "distance_mean": jnp.asarray([1.0, 2.0]),
        "distance_p10": jnp.asarray([0.8, 1.8]),
        "distance_p90": jnp.asarray([1.2, 2.2]),
        "distance_min": jnp.asarray([0.5, 0.7]),
        "control_squared_mean": jnp.zeros((2, 4)),
        "velocity_abs_mean": jnp.ones((2, 2, 3)),
        "cumulative_action": jnp.asarray([0.0, 1.0]),
        "cumulative_potential": jnp.asarray([0.0, -0.5]),
        "cumulative_total_action": jnp.asarray([0.0, 1.5]),
        "branch_fractions": jnp.asarray([0.25, 0.25, 0.25, 0.25]),
        "crossing_coverage": jnp.asarray([0.5, 0.5]),
    }


def _figure(*args, **kwargs):
    del args, kwargs
    return plt.subplots()


def test_cli_defaults_and_positive_arguments():
    args = evaluate_two_unicycle.build_parser().parse_args(["run"])
    assert args.n_samples == 1_024
    assert args.seed == 123
    assert args.output_dir is None
    with pytest.raises(SystemExit):
        evaluate_two_unicycle.build_parser().parse_args(
            ["run", "--n-samples", "0"]
        )


def test_run_paths_validate_required_files(tmp_path):
    run_directory = _fake_run_directory(tmp_path)
    _, config_path, checkpoint_path = evaluate_two_unicycle._run_paths(run_directory)
    assert config_path == run_directory.resolve() / "resolved_config.yaml"
    assert checkpoint_path == run_directory.resolve() / "checkpoints" / "final"

    (checkpoint_path / "params.msgpack").unlink()
    with pytest.raises(FileNotFoundError, match="params.msgpack"):
        evaluate_two_unicycle._run_paths(run_directory)


def test_evaluate_run_writes_two_unicycle_artifacts(tmp_path, monkeypatch):
    run_directory = _fake_run_directory(tmp_path)
    loaded = []
    calls = {}
    trajectory = _trajectory()
    target = jnp.ones((3, 6))

    def evaluate(*, n_samples, key):
        calls["n_samples"] = n_samples
        calls["key"] = key
        return {
            "trajectory": trajectory,
            "target_samples": target,
            "w2": jnp.asarray(2.0),
        }

    fake_steering = SimpleNamespace(
        load_checkpoint=lambda path: loaded.append(Path(path)),
        evaluate=evaluate,
    )
    monkeypatch.setattr(
        evaluate_two_unicycle, "build_steering", lambda config: fake_steering
    )
    monkeypatch.setattr(
        evaluate_two_unicycle,
        "two_unicycle_diagnostics",
        lambda steering, trajectory, target_samples, d_safe: _diagnostics(),
    )
    for name in (
        "plot_two_unicycle_trajectories",
        "plot_two_unicycle_snapshots",
        "plot_inter_agent_distance",
        "plot_branch_occupancy",
        "plot_two_unicycle_controls",
    ):
        monkeypatch.setattr(evaluate_two_unicycle, name, _figure)

    result = evaluate_two_unicycle.evaluate_run(run_directory, n_samples=5, seed=7)

    assert calls["n_samples"] == 5
    assert calls["key"].shape == (2,)
    assert loaded == [run_directory.resolve() / "checkpoints" / "final"]
    assert result["summary_path"].is_file()
    assert result["diagnostics_path"].is_file()
    assert set(result["figures"]) == {
        "trajectories",
        "snapshots",
        "inter_agent_distance",
        "branch_occupancy",
        "controls",
    }
    assert all(path.is_file() for path in result["figures"].values())
    assert '"joint_w2": 2.0' in result["summary_path"].read_text()
    arrays = np.load(result["diagnostics_path"])
    assert "velocity_abs_mean" in arrays
    assert "cumulative_total_action" in arrays
