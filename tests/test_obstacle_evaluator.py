import csv
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import matplotlib
import pytest
from jax import random

matplotlib.use("Agg")

from NMS import Potential, SinkhornConfig, Trajectory, WeightedTerm
from NMS.cli import evaluate_obs_avoid
from NMS.evaluation.animate import save_particle_evolution
from NMS.evaluation.diagnostics import (
    evaluate_obstacle_avoidance,
    potential_component_integrals,
)
from NMS.SteeringFunctions.endpoint_geometry import (
    EuclideanEndpointGeometry,
    UnicycleEndpointGeometry,
)
from NMS.training import transport
from NMS.training.transport import sinkhorn_divergence


@pytest.mark.parametrize(
    ("geometry", "source", "target"),
    (
        (
            EuclideanEndpointGeometry(),
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [[0.1, -0.2], [1.1, -0.2], [0.1, 0.8]],
        ),
        (
            UnicycleEndpointGeometry(),
            [[3.1, 0.0, 0.0], [-3.1, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[-3.1, 0.0, 0.0], [3.1, 1.0, 0.0], [0.1, 0.0, 1.0]],
        ),
    ),
)
def test_online_sinkhorn_matches_dense(geometry, source, target):
    config = SinkhornConfig(epsilon=0.2, max_iterations=500)
    source, target = jnp.asarray(source), jnp.asarray(target)
    dense = sinkhorn_divergence(
        source, target, config, endpoint_geometry=geometry
    )
    online = sinkhorn_divergence(
        source,
        target,
        config,
        endpoint_geometry=geometry,
        online_batch_size=2,
        require_convergence=True,
    )
    assert float(online) == pytest.approx(float(dense), abs=1e-5)


def test_online_sinkhorn_uses_three_blockwise_geometries_at_10k(monkeypatch):
    seen = []
    costs = iter((1.0, 2.0, 3.0))

    def fake_solve(geometry, **kwargs):
        seen.append((geometry, kwargs))
        return SimpleNamespace(
            reg_ot_cost=jnp.asarray(next(costs)),
            converged=jnp.asarray(True),
        )

    class NoDenseGeometry:
        name = "squared_euclidean"

        def cost_matrix(self, source, target):
            raise AssertionError("dense cost matrix must not be constructed")

    monkeypatch.setattr(transport.linear, "solve", fake_solve)
    source = jnp.zeros((10_000, 2))
    target = jnp.ones((10_000, 2))
    value = sinkhorn_divergence(
        source,
        target,
        SinkhornConfig(epsilon=0.1, max_iterations=20),
        endpoint_geometry=NoDenseGeometry(),
        online_batch_size=1_024,
        require_convergence=True,
    )

    assert float(value) == pytest.approx(-1.5)
    assert len(seen) == 3
    assert all(geometry.is_online for geometry, _ in seen)
    assert all(geometry.batch_size == 1_024 for geometry, _ in seen)
    assert all(kwargs["lse_mode"] is True for _, kwargs in seen)
    assert all(jnp.allclose(kwargs["a"], 1.0 / 10_000) for _, kwargs in seen)
    assert all(jnp.allclose(kwargs["b"], 1.0 / 10_000) for _, kwargs in seen)


def test_online_sinkhorn_requires_convergence(monkeypatch):
    def fake_solve(geometry, **kwargs):
        del geometry, kwargs
        return SimpleNamespace(
            reg_ot_cost=jnp.asarray(1.0),
            converged=jnp.asarray(False),
        )

    monkeypatch.setattr(transport.linear, "solve", fake_solve)
    with pytest.raises(RuntimeError, match=r"OT\(x,y\).*did not converge"):
        sinkhorn_divergence(
            jnp.zeros((4, 2)),
            jnp.ones((4, 2)),
            SinkhornConfig(epsilon=0.1, max_iterations=20),
            online_batch_size=2,
            require_convergence=True,
        )


class ConstantPotential:
    def __init__(self, value):
        self.value = float(value)

    def __call__(self, x, *, key=None):
        del key
        return jnp.full(jnp.asarray(x).shape[:-1], self.value)

    def grad(self, x, *, key=None):
        del key
        return jnp.zeros_like(x)


def _constant_trajectory(count=3):
    segment_positions = jnp.zeros((1, 2, count, 2))
    segment_momenta = jnp.zeros_like(segment_positions)
    return Trajectory(
        times=jnp.asarray([0.0, 1.0]),
        segment_times=jnp.asarray([[0.0, 1.0]]),
        positions=segment_positions[0],
        momenta=segment_momenta[0],
        segment_positions=segment_positions,
        segment_momenta=segment_momenta,
        boundary_momentum_left=jnp.zeros((0, count, 2)),
        boundary_momentum_right=jnp.zeros((0, count, 2)),
        boundary_hamiltonian_left=jnp.zeros((0, count)),
        boundary_hamiltonian_right=jnp.zeros((0, count)),
        x_final=segment_positions[0, -1],
        x_initial=segment_positions[0, 0],
    )


def test_component_integrals_are_signed_and_missing_categories_are_zero():
    potential = Potential(
        linear=(WeightedTerm(2.0, ConstantPotential(1.0)),),
        internal=(WeightedTerm(-3.0, ConstantPotential(2.0)),),
    )
    values = potential_component_integrals(
        SimpleNamespace(potential=potential), _constant_trajectory()
    )
    assert tuple(map(float, values)) == pytest.approx((2.0, -6.0, 0.0))


def test_obstacle_evaluation_forwards_steps_and_checks_decomposition(monkeypatch):
    trajectory = _constant_trajectory()
    potential = Potential(
        linear=(WeightedTerm(2.0, ConstantPotential(1.0)),)
    )
    calls = {}

    def rollout(source, **kwargs):
        calls["rollout"] = kwargs
        assert source.shape == (3, 2)
        return trajectory

    steering = SimpleNamespace(
        key=random.PRNGKey(0),
        sample_mu=lambda key, count: jnp.zeros((count, 2)),
        sample_nu=lambda key, count: jnp.ones((count, 2)),
        rollout=rollout,
        trajectory_action=lambda trajectory, potential_scale, dynamics_scale: (
            jnp.asarray(5.0),
            jnp.asarray(2.0),
            jnp.asarray(3.0),
        ),
        potential=potential,
        train_config=SimpleNamespace(
            sinkhorn=SinkhornConfig(epsilon=0.1, max_iterations=20)
        ),
        endpoint_geometry=EuclideanEndpointGeometry(),
    )

    def fake_sinkhorn(x, y, config, **kwargs):
        calls["sinkhorn"] = (x, y, config, kwargs)
        return jnp.asarray(0.25)

    monkeypatch.setattr(
        "NMS.evaluation.diagnostics.sinkhorn_divergence", fake_sinkhorn
    )
    result = evaluate_obstacle_avoidance(
        steering,
        n_samples=3,
        n_sub_steps=7,
        online_sinkhorn_batch_size=1_024,
    )

    assert calls["rollout"]["n_sub_steps"] == 7
    assert calls["sinkhorn"][3]["online_batch_size"] == 1_024
    assert calls["sinkhorn"][3]["require_convergence"] is True
    assert float(result["action"]) == 3.0
    assert float(result["interaction_potential_integral"]) == 0.0
    assert result["relative_interface_defect"] is None


def _fake_run_directory(tmp_path):
    run_directory = tmp_path / "run"
    checkpoint = run_directory / "checkpoints" / "final"
    checkpoint.mkdir(parents=True)
    (checkpoint / "metadata.json").write_text("{}")
    (checkpoint / "params.msgpack").write_bytes(b"params")
    (run_directory / "resolved_config.yaml").write_text(
        "train:\n  solver:\n    n_sub_steps: 9\n"
    )
    return run_directory


def test_evaluate_run_appends_csv_and_uses_saved_ode_steps(tmp_path, monkeypatch):
    run_directory = _fake_run_directory(tmp_path)
    loaded = []
    fake_steering = SimpleNamespace(
        potential=Potential.zero(),
        projection=(0, 1),
        train_config=SimpleNamespace(
            sinkhorn=SinkhornConfig(epsilon=0.05, max_iterations=77)
        ),
        load_checkpoint=lambda path: loaded.append(Path(path)),
    )
    trajectory = _constant_trajectory()

    monkeypatch.setattr(evaluate_obs_avoid, "build_steering", lambda config: fake_steering)
    monkeypatch.setattr(
        evaluate_obs_avoid,
        "evaluate_obstacle_avoidance",
        lambda steering, **kwargs: {
            "action": jnp.asarray(3.0),
            "kinetic_integral": jnp.asarray(5.0),
            "linear_potential_integral": jnp.asarray(2.0),
            "internal_potential_integral": jnp.asarray(0.0),
            "interaction_potential_integral": jnp.asarray(0.0),
            "terminal_sinkhorn": jnp.asarray(0.25),
            "relative_interface_defect": None,
            "sinkhorn_converged": True,
            "trajectory": trajectory,
            "target_samples": jnp.zeros((3, 2)),
        },
    )

    def fake_save(*args, output_dir, tag, animate, **kwargs):
        del args
        output_dir.mkdir(parents=True, exist_ok=True)
        snapshot = output_dir / f"{tag}_snapshots.png"
        snapshot.write_bytes(b"png")
        assert animate is False
        assert kwargs["n_trajectories"] == 3
        assert kwargs["n_snapshot_trajectories"] == 3
        return {"snapshots": snapshot}

    monkeypatch.setattr(evaluate_obs_avoid, "save_particle_evolution", fake_save)

    def fake_transition(*args, output_dir, tag, **kwargs):
        del args
        assert kwargs["n_snapshot_trajectories"] == 3
        assert kwargs["n_path_trajectories"] == 3
        transition = output_dir / f"{tag}_transition.png"
        transition.write_bytes(b"png")
        return transition

    monkeypatch.setattr(
        evaluate_obs_avoid,
        "save_particle_transition",
        fake_transition,
    )

    for _ in range(2):
        row, artifacts, results_path = evaluate_obs_avoid.evaluate_run(
            run_directory, n_samples=3
        )
        assert row["n_ode_steps"] == 9
        assert row["relative_interface_defect"] is None
        assert artifacts["snapshots"].is_file()
        assert artifacts["transition"].is_file()
        assert results_path == run_directory / "results.csv"

    with (run_directory / "results.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["relative_interface_defect"] == ""
    assert rows[0]["sinkhorn_converged"] == "True"
    assert rows[0]["sinkhorn_max_iterations"] == "2000"
    assert len(loaded) == 2


def test_cli_defaults_and_positive_arguments():
    args = evaluate_obs_avoid.build_parser().parse_args(["run"])
    assert args.n_samples == 10_000
    assert args.n_ode_steps is None
    assert args.animate is False
    with pytest.raises(SystemExit):
        evaluate_obs_avoid.build_parser().parse_args(
            ["run", "--n-samples", "0"]
        )


def test_snapshots_can_be_saved_without_animation(tmp_path):
    trajectory = _constant_trajectory()
    paths = save_particle_evolution(
        trajectory,
        jnp.ones((3, 2)),
        potential=Potential.zero(),
        projection=(0, 1),
        output_dir=tmp_path,
        n_trajectories=3,
        dpi=40,
        animate=False,
    )
    assert paths == {"snapshots": tmp_path / "evaluation_snapshots.png"}
    assert paths["snapshots"].is_file()
    assert not (tmp_path / "evaluation_evolution.gif").exists()


def test_animation_flag_adds_gif(tmp_path, monkeypatch):
    trajectory = _constant_trajectory()

    def fake_save(animation, filename, **kwargs):
        del kwargs
        animation._draw_was_started = True
        Path(filename).write_bytes(b"gif")

    monkeypatch.setattr(
        "NMS.evaluation.animate.FuncAnimation.save",
        fake_save,
    )
    paths = save_particle_evolution(
        trajectory,
        jnp.ones((3, 2)),
        potential=Potential.zero(),
        projection=(0, 1),
        output_dir=tmp_path,
        n_trajectories=3,
        dpi=40,
        animate=True,
    )
    assert paths == {
        "animation": tmp_path / "evaluation_evolution.gif",
        "snapshots": tmp_path / "evaluation_snapshots.png",
    }
    assert all(path.is_file() for path in paths.values())


def test_snapshots_use_full_count_while_animation_remains_capped(
    tmp_path, monkeypatch
):
    from matplotlib.axes import Axes

    trajectory = _constant_trajectory(1_001)
    scatter_calls = []
    titles = []
    original_scatter = Axes.scatter
    original_set_title = Axes.set_title

    def tracked_scatter(axis, x, y, **kwargs):
        scatter_calls.append((len(x), kwargs.get("s"), kwargs.get("alpha")))
        return original_scatter(axis, x, y, **kwargs)

    def tracked_set_title(axis, label, *args, **kwargs):
        titles.append(label)
        return original_set_title(axis, label, *args, **kwargs)

    def fake_save(animation, filename, **kwargs):
        del kwargs
        animation._draw_was_started = True
        Path(filename).write_bytes(b"gif")

    monkeypatch.setattr(Axes, "scatter", tracked_scatter)
    monkeypatch.setattr(Axes, "set_title", tracked_set_title)
    monkeypatch.setattr(
        "NMS.evaluation.animate.FuncAnimation.save",
        fake_save,
    )
    paths = save_particle_evolution(
        trajectory,
        jnp.ones((1_001, 2)),
        potential=Potential.zero(),
        projection=(0, 1),
        output_dir=tmp_path,
        n_trajectories=40,
        n_snapshot_trajectories=1_001,
        dpi=40,
        animate=True,
    )

    assert all(call == (1_001, 1, 0.35) for call in scatter_calls[:5])
    assert all(title.startswith("t=") and "n=" not in title for title in titles[:5])
    assert [call[0] for call in scatter_calls[5:9]] == [40, 40, 40, 40]
    assert all(path.is_file() for path in paths.values())
