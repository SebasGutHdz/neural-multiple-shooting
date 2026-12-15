import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from NMS import Potential
from NMS.cli import plot_shooting_fields
from NMS.evaluation import plot_shooting_network_fields
from NMS.evaluation.plotting import _shooting_field_data
from NMS.SteeringFunctions import UnicycleControl


class ConstantModel:
    def __init__(self, momentum, num_segments=1):
        self.momentum = jnp.asarray(momentum)
        self.num_segments = int(num_segments)

    def momentum_for_segment(self, states, segment):
        del segment
        return jnp.broadcast_to(self.momentum, states.shape)


class CoordinatePotential:
    def external_value(self, states):
        return states[..., 0] ** 2 + states[..., 1]


def _identity_metric(time, states):
    del time
    identity = jnp.eye(states.shape[-1], dtype=states.dtype)
    return jnp.broadcast_to(identity, states.shape[:-1] + identity.shape)


def _trajectory(states, num_segments=1):
    states = jnp.asarray(states)
    segment_positions = jnp.broadcast_to(
        states, (num_segments, 2) + states.shape
    )
    segment_times = jnp.stack(
        [
            jnp.linspace(index / num_segments, (index + 1) / num_segments, 2)
            for index in range(num_segments)
        ]
    )
    return SimpleNamespace(
        segment_positions=segment_positions,
        segment_times=segment_times,
        boundary_momentum_left=jnp.zeros((num_segments - 1,) + states.shape),
        boundary_momentum_right=jnp.zeros((num_segments - 1,) + states.shape),
    )


def test_field_evaluates_known_2d_velocity_and_potential_on_entire_grid():
    steering = SimpleNamespace(
        model=ConstantModel([2.0, -1.0]),
        drift=lambda time, states: jnp.broadcast_to(
            jnp.asarray([0.5, 0.25]), states.shape
        ),
        controlled_metric=_identity_metric,
        potential=CoordinatePotential(),
    )
    field = _shooting_field_data(
        steering,
        jnp.asarray([[0.0, 0.0], [2.0, 1.0]]),
        0.0,
        0,
        (0, 1),
        grid_size=4,
        max_contexts=2,
    )

    assert field.grid_x.shape == (4, 4)
    assert np.allclose(field.velocity_x, 2.5)
    assert np.allclose(field.velocity_y, -0.75)
    assert np.allclose(field.speed, np.hypot(2.5, -0.75))
    assert np.allclose(field.potential, field.grid_x**2 + field.grid_y)


def test_unicycle_field_averages_physical_velocity_over_particle_headings():
    control = UnicycleControl()

    def controlled_metric(time, states):
        matrix = control(time, states)
        return matrix @ jnp.swapaxes(matrix, -1, -2)

    steering = SimpleNamespace(
        model=ConstantModel([0.0, 1.0, 0.0]),
        drift=lambda time, states: jnp.zeros_like(states),
        controlled_metric=controlled_metric,
        potential=Potential.zero(),
    )
    states = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [jnp.pi / 2.0, 0.0, 0.0],
        ]
    )
    field = _shooting_field_data(
        steering,
        states,
        0.0,
        0,
        (1, 2),
        grid_size=3,
        max_contexts=2,
    )

    assert np.allclose(field.velocity_x, 0.5, atol=1e-6)
    assert np.allclose(field.velocity_y, 0.0, atol=1e-6)


def test_paired_unicycle_projections_make_two_panels_per_network():
    steering = SimpleNamespace(
        model=ConstantModel(jnp.ones(6), num_segments=2),
        projection=(1, 2),
        drift=lambda time, states: jnp.zeros_like(states),
        controlled_metric=_identity_metric,
        potential=Potential.zero(),
    )
    trajectory = _trajectory(jnp.zeros((3, 6)), num_segments=2)
    trajectory.segment_positions = trajectory.segment_positions.at[1, :, :, 1:3].set(
        jnp.asarray([4.0, -2.0])
    )
    trajectory.segment_positions = trajectory.segment_positions.at[:, :, :, 4:6].add(
        jnp.asarray([1.0, 3.0])
    )

    figures = plot_shooting_network_fields(
        steering,
        trajectory,
        projections=((1, 2), (4, 5)),
        projection_labels=("agent 1", "agent 2"),
        grid_size=3,
        max_contexts=2,
    )

    assert tuple(figures) == (0, 1)
    assert all(len(np.atleast_1d(axes)) == 2 for _, axes in figures.values())
    grids = []
    for _, axes in figures.values():
        for axis in np.atleast_1d(axes):
            quiver = axis.collections[0]
            grids.append((quiver.X.copy(), quiver.Y.copy()))
    assert all(
        np.array_equal(grid_x, grids[0][0]) and np.array_equal(grid_y, grids[0][1])
        for grid_x, grid_y in grids[1:]
    )
    for figure, _ in figures.values():
        plt.close(figure)


def _fake_run_directory(tmp_path):
    run_directory = tmp_path / "run"
    for checkpoint in ("final", "step_000010"):
        checkpoint_path = run_directory / "checkpoints" / checkpoint
        checkpoint_path.mkdir(parents=True)
        (checkpoint_path / "metadata.json").write_text("{}")
        (checkpoint_path / "params.msgpack").write_bytes(b"params")
    (run_directory / "resolved_config.yaml").write_text(
        "\n".join(
            (
                "seed: 17",
                "problem:",
                "  name: gmm_gaussian_obstacle",
                "evaluation:",
                "  n_samples: 7",
                "train:",
                "  solver:",
                "    n_sub_steps: 9",
            )
        )
        + "\n"
    )
    return run_directory


def test_cli_parser_defaults_and_checkpoint_name_validation():
    args = plot_shooting_fields.build_parser().parse_args(["run"])
    assert args.n_particles is None
    assert args.n_ode_steps is None
    assert args.checkpoint == "final"
    assert args.output_dir is None

    with pytest.raises(SystemExit):
        plot_shooting_fields.build_parser().parse_args(
            ["run", "--checkpoint", "../final"]
        )
    with pytest.raises(SystemExit):
        plot_shooting_fields.build_parser().parse_args(
            ["run", "--n-particles", "0"]
        )


def test_cli_uses_config_defaults_selects_checkpoint_and_writes_manifest(
    tmp_path, monkeypatch
):
    run_directory = _fake_run_directory(tmp_path)
    calls = {}
    trajectory = _trajectory(jnp.zeros((7, 2)), num_segments=2)

    class FakeSteering:
        projection = (0, 1)

        def load_checkpoint(self, path):
            calls["checkpoint"] = Path(path)

        def sample_mu(self, key, count):
            calls["particle_count"] = count
            calls["source_key"] = key
            return jnp.zeros((count, 2))

        def rollout(self, source, *, n_sub_steps, key):
            calls["rollout"] = (source.shape, n_sub_steps, key)
            return trajectory

    monkeypatch.setattr(
        plot_shooting_fields, "build_steering", lambda config: FakeSteering()
    )

    def fake_plot(steering, received, **kwargs):
        assert received is trajectory
        calls["plot"] = kwargs
        return {0: plt.subplots(), 1: plt.subplots()}

    monkeypatch.setattr(
        plot_shooting_fields, "plot_shooting_network_fields", fake_plot
    )
    manifest = plot_shooting_fields.evaluate_run(
        run_directory, checkpoint="step_000010"
    )

    checkpoint_path = run_directory.resolve() / "checkpoints" / "step_000010"
    assert calls["checkpoint"] == checkpoint_path
    assert calls["particle_count"] == 7
    assert calls["rollout"][0] == (7, 2)
    assert calls["rollout"][1] == 9
    assert calls["plot"]["projections"] == ((0, 1),)
    assert manifest["n_particles"] == 7
    assert manifest["n_ode_steps"] == 9
    assert manifest["seed"] == 17
    assert len(manifest["figures"]) == 2
    assert all(Path(path).is_file() for path in manifest["figures"])
    assert Path(manifest["momentum_discrepancy_figure"]).is_file()
    manifest_path = Path(manifest["manifest"])
    assert manifest_path == (
        run_directory
        / "figures"
        / "shooting_network_fields"
        / "step_000010"
        / "manifest.json"
    )
    assert json.loads(manifest_path.read_text()) == manifest


def test_cli_overrides_counts_and_rejects_missing_checkpoint(tmp_path, monkeypatch):
    run_directory = _fake_run_directory(tmp_path)
    calls = {}

    fake_steering = SimpleNamespace(
        projection=(0, 1),
        load_checkpoint=lambda path: None,
        sample_mu=lambda key, count: jnp.zeros((count, 2)),
        rollout=lambda source, n_sub_steps, key: calls.update(
            count=source.shape[0], steps=n_sub_steps
        )
        or _trajectory(source, num_segments=2),
    )
    monkeypatch.setattr(
        plot_shooting_fields, "build_steering", lambda config: fake_steering
    )
    monkeypatch.setattr(
        plot_shooting_fields,
        "plot_shooting_network_fields",
        lambda *args, **kwargs: {},
    )

    manifest = plot_shooting_fields.evaluate_run(
        run_directory,
        n_particles=3,
        n_ode_steps=4,
        output_dir=tmp_path / "custom",
    )
    assert calls == {"count": 3, "steps": 4}
    assert manifest["n_particles"] == 3
    assert manifest["n_ode_steps"] == 4

    with pytest.raises(FileNotFoundError, match="checkpoint does not exist"):
        plot_shooting_fields.evaluate_run(
            run_directory, checkpoint="step_999999"
        )
