import csv
import json

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import random

import NMS.training.trainer as trainer_module
from NMS import ModelConfig, NonlinearDensitySteering, Potential, SegmentedMomentumMLP
from NMS.config import CheckpointConfig, EvaluationConfig, SinkhornConfig, SolverConfig, TrainConfig
from NMS.training import action_sinkhorn_step, momentum_warmup_step
from NMS.training.trainer import build_data_split


def sample_standard(key, n):
    return random.normal(key, (n, 2))


def small_steering(solver="rk4"):
    return NonlinearDensitySteering(
        sample_standard,
        sample_standard,
        Potential.zero(),
        dim=2,
        control_dim=2,
        model_config=ModelConfig(num_shooting_nets=2, width=8, depth=1),
        train_config=TrainConfig(
            epochs=1,
            total_data=10,
            batch_size=4,
            test_fraction=0.2,
            sinkhorn=SinkhornConfig(epsilon=0.1, max_iterations=20),
            solver=SolverConfig(name=solver, n_sub_steps=2),
        ),
        solver=solver,
    )


def test_segmented_model_uses_independent_parameters():
    model = SegmentedMomentumMLP(2, 8, 1, 2, rngs=nnx.Rngs(0))
    assert model.segment_nets[0] is not model.segment_nets[1]
    x = jnp.ones((4, 2))
    value = model.momentum_at(x, jnp.array([0.0, 0.49, 0.5, 1.0]))
    assert value.shape == x.shape
    assert len(jax.tree.leaves(nnx.state(model, nnx.Param))) == 8


def test_rollout_and_objective_decomposition():
    steering = small_steering()
    source = sample_standard(random.PRNGKey(1), 4)
    target = sample_standard(random.PRNGKey(2), 4)
    trajectory = steering.rollout(source)
    assert trajectory.positions.shape == (5, 4, 2)
    assert trajectory.segment_positions.shape == (2, 3, 4, 2)
    loss, terms = steering.objective(
        steering.model,
        source,
        target,
        terminal_weight=1.0,
        momentum_weight=0.1,
        n_sub_steps=2,
        potential_scale=0.0,
    )
    assert jnp.allclose(loss, terms[2] + terms[4] + terms[6], atol=1e-5)


def test_checkpoint_round_trip(tmp_path):
    steering = small_steering()
    source = sample_standard(random.PRNGKey(3), 3)
    before = steering.rollout(source).x_final
    steering.save_checkpoint(tmp_path)
    restored = small_steering()
    restored.load_checkpoint(tmp_path)
    assert jnp.allclose(before, restored.rollout(source).x_final)


def test_leapfrog_works_for_identity_dynamics():
    steering = small_steering("leapfrog")
    trajectory = steering.rollout(sample_standard(random.PRNGKey(4), 3))
    assert jnp.all(jnp.isfinite(trajectory.positions))


def parameter_arrays(model):
    return [jnp.array(value) for value in jax.tree.leaves(nnx.state(model, nnx.Param))]


def test_training_steps_are_nnx_jit_wrappers():
    for step in (momentum_warmup_step, action_sinkhorn_step):
        assert callable(step.__wrapped__)
        assert callable(step.lower)


def test_compiled_warmup_matches_eager_update():
    compiled_model = SegmentedMomentumMLP(2, 8, 1, 2, rngs=nnx.Rngs(11))
    eager_model = SegmentedMomentumMLP(2, 8, 1, 2, rngs=nnx.Rngs(11))
    compiled_optimizer = nnx.Optimizer(
        compiled_model, optax.sgd(1e-2), wrt=nnx.Param
    )
    eager_optimizer = nnx.Optimizer(eager_model, optax.sgd(1e-2), wrt=nnx.Param)
    x0 = random.normal(random.PRNGKey(12), (8, 2))
    displacement = random.normal(random.PRNGKey(13), (8, 2))
    key = random.PRNGKey(14)
    before = parameter_arrays(compiled_model)

    compiled_loss = momentum_warmup_step(
        compiled_model,
        compiled_optimizer,
        x0,
        displacement,
        key,
        1.5,
        bridge_std=0.01,
    )
    eager_loss = momentum_warmup_step.__wrapped__(
        eager_model,
        eager_optimizer,
        x0,
        displacement,
        key,
        1.5,
        bridge_std=0.01,
    )
    compiled_loss.block_until_ready()

    assert jnp.allclose(compiled_loss, eager_loss, rtol=1e-5, atol=1e-6)
    compiled_parameters = parameter_arrays(compiled_model)
    eager_parameters = parameter_arrays(eager_model)
    assert all(
        jnp.allclose(compiled, eager, rtol=1e-5, atol=1e-6)
        for compiled, eager in zip(compiled_parameters, eager_parameters, strict=True)
    )
    assert any(
        not jnp.allclose(old, new)
        for old, new in zip(before, compiled_parameters, strict=True)
    )

    second_loss = momentum_warmup_step(
        compiled_model,
        compiled_optimizer,
        x0,
        displacement,
        random.PRNGKey(15),
        1.5,
        bridge_std=0.01,
    )
    assert jnp.isfinite(second_loss)


def test_compiled_action_step_outputs_and_updates():
    steering = small_steering()
    optimizer = nnx.Optimizer(steering.model, optax.adam(1e-3), wrt=nnx.Param)
    source = sample_standard(random.PRNGKey(16), 4)
    target = sample_standard(random.PRNGKey(17), 4)
    before = parameter_arrays(steering.model)

    outputs = action_sinkhorn_step(
        steering.model,
        optimizer,
        source,
        target,
        1.0,
        0.1,
        0.0,
        0.0,
        steering=steering,
        n_sub_steps=2,
    )
    outputs[0].block_until_ready()
    assert len(outputs) == 9
    assert all(jnp.asarray(value).ndim == 0 for value in outputs)
    assert all(jnp.isfinite(value) for value in outputs)
    assert any(
        not jnp.allclose(old, new)
        for old, new in zip(before, parameter_arrays(steering.model), strict=True)
    )

    continued_outputs = action_sinkhorn_step(
        steering.model,
        optimizer,
        source,
        target,
        1.0,
        0.1,
        0.2,
        0.2,
        steering=steering,
        n_sub_steps=2,
    )
    assert len(continued_outputs) == 9
    assert all(jnp.isfinite(value) for value in continued_outputs)



def test_epoch_training_config_validation():
    TrainConfig(epochs=1, total_data=10, batch_size=4, test_fraction=0.2)
    EvaluationConfig(n_samples=4, metrics_every=1, plot_every=1)
    CheckpointConfig(save_every=1, keep=0, resume_path=None)

    invalid_train_configs = (
        {"epochs": 0},
        {"total_data": 0},
        {"test_fraction": 0.0},
        {"test_fraction": 1.0},
        {"total_data": 4, "batch_size": 4, "test_fraction": 0.5},
    )
    for kwargs in invalid_train_configs:
        try:
            TrainConfig(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"TrainConfig accepted invalid values: {kwargs}")

    for kwargs in ({"steps": 1}, {"pilot_steps": 1}, {"pilot_epochs": 1}):
        try:
            TrainConfig(epochs=1, **kwargs)
        except TypeError:
            pass
        else:
            raise AssertionError(f"TrainConfig accepted removed fields: {kwargs}")

    for kwargs in ({"plot_every": 0}, {"plot_every": -1}):
        try:
            EvaluationConfig(n_samples=4, metrics_every=1, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"EvaluationConfig accepted invalid values: {kwargs}")


def test_fixed_data_split_is_deterministic_and_independently_shuffled():
    first = small_steering()
    second = small_steering()
    config = first.train_config
    first_split = build_data_split(first, config)
    second_split = build_data_split(second, config)

    assert first_split.train_source.shape == (8, 2)
    assert first_split.train_target.shape == (8, 2)
    assert first_split.test_source.shape == (2, 2)
    assert first_split.test_target.shape == (2, 2)
    assert first_split.metadata["independent_source_target_shuffle"] is True
    assert first_split.metadata["steps_per_epoch"] == 2
    assert first_split.metadata["dropped_train_samples"] == 0
    assert jnp.allclose(first_split.train_source, second_split.train_source)
    assert jnp.allclose(first_split.train_target, second_split.train_target)
    assert not jnp.allclose(first_split.train_source, first_split.train_target)


def test_epoch_fit_uses_epochs_times_full_batches(tmp_path):
    steering = small_steering()
    steering.train_config = TrainConfig(
        epochs=2,
        total_data=13,
        batch_size=4,
        test_fraction=0.2,
        sinkhorn=SinkhornConfig(epsilon=0.1, max_iterations=20),
        solver=SolverConfig(name="rk4", n_sub_steps=2),
    )
    steering.fit(
        output_dir=tmp_path,
        evaluation_config=EvaluationConfig(n_samples=3, metrics_every=3, plot_every=1),
        checkpoint_config=CheckpointConfig(save_every=100),
    )

    assert len(steering.history["loss"]) == 4
    rows = list(csv.DictReader((tmp_path / "metrics.csv").open()))
    assert [row["global_step"] for row in rows] == ["3", "4"]
    assert rows[0]["epoch"] == "2"
    assert rows[0]["total_steps"] == "4"
    assert rows[0]["steps_per_epoch"] == "2"
    assert rows[0]["dropped_train_samples"] == "2"
    assert (tmp_path / "figures" / "epoch_0001" / "epoch_0001_trajectories.png").is_file()
    assert (tmp_path / "figures" / "epoch_0002" / "epoch_0002_trajectories.png").is_file()
    checkpoint = tmp_path / "checkpoints" / "step_000004"
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    assert metadata["training"]["epoch"] == 2
    assert metadata["training"]["global_step"] == 4
    assert metadata["training"]["total_steps"] == 4
    assert metadata["training"]["steps_per_epoch"] == 2


def test_epoch_fit_respects_plot_frequency_and_plots_final_epoch(tmp_path):
    steering = small_steering()
    steering.train_config = TrainConfig(
        epochs=3,
        total_data=13,
        batch_size=4,
        test_fraction=0.2,
        sinkhorn=SinkhornConfig(epsilon=0.1, max_iterations=20),
        solver=SolverConfig(name="rk4", n_sub_steps=2),
    )
    steering.fit(
        output_dir=tmp_path,
        evaluation_config=EvaluationConfig(
            n_samples=3, metrics_every=10, plot_every=2
        ),
        checkpoint_config=CheckpointConfig(save_every=100),
    )

    assert not (tmp_path / "figures" / "epoch_0001").exists()
    assert (
        tmp_path / "figures" / "epoch_0002" / "epoch_0002_trajectories.png"
    ).is_file()
    assert (
        tmp_path / "figures" / "epoch_0003" / "epoch_0003_trajectories.png"
    ).is_file()


def test_epoch_fit_resumes_mid_epoch_without_repeating_updates(tmp_path):
    initial = small_steering()
    initial.train_config = TrainConfig(
        epochs=2,
        total_data=13,
        batch_size=4,
        test_fraction=0.2,
        sinkhorn=SinkhornConfig(epsilon=0.1, max_iterations=20),
        solver=SolverConfig(name="rk4", n_sub_steps=2),
    )
    initial.fit(
        output_dir=tmp_path / "initial",
        evaluation_config=EvaluationConfig(n_samples=3, metrics_every=10),
        checkpoint_config=CheckpointConfig(save_every=1),
    )
    mid_epoch = tmp_path / "initial" / "checkpoints" / "step_000001"
    mid_metadata = json.loads((mid_epoch / "metadata.json").read_text())
    assert mid_metadata["training"]["epoch"] == 1
    assert mid_metadata["training"]["batch_index"] == 1
    assert (mid_epoch / "epoch_state.npz").is_file()

    uninterrupted = small_steering()
    uninterrupted.train_config = initial.train_config
    uninterrupted.fit(
        output_dir=tmp_path / "uninterrupted",
        evaluation_config=EvaluationConfig(n_samples=3, metrics_every=10),
        checkpoint_config=CheckpointConfig(save_every=100),
    )

    resumed = small_steering()
    resumed.train_config = initial.train_config
    resumed.fit(
        output_dir=tmp_path / "resumed",
        evaluation_config=EvaluationConfig(n_samples=3, metrics_every=10),
        checkpoint_config=CheckpointConfig(
            save_every=100, resume_path=str(mid_epoch)
        ),
    )

    assert len(resumed.history["loss"]) == 4
    source = sample_standard(random.PRNGKey(21), 3)
    assert jnp.allclose(
        uninterrupted.rollout(source).x_final,
        resumed.rollout(source).x_final,
    )


def test_continuation_schedule_uses_total_epoch_updates():
    config = TrainConfig(
        epochs=3,
        total_data=20,
        batch_size=4,
        test_fraction=0.2,
        potential_continuation_fraction=0.25,
        dynamics_continuation_fraction=0.25,
    )
    steps_per_epoch = trainer_module._training_batches(config)
    assert steps_per_epoch == 4
    total_steps = config.epochs * steps_per_epoch
    assert total_steps == 12
    potential_schedule, dynamics_schedule, momentum_schedule = (
        trainer_module._continuation_schedules(config, total_steps)
    )

    assert float(potential_schedule(0)) == 0.0
    assert float(dynamics_schedule(0)) == 0.0
    assert np.isclose(float(potential_schedule(3)), 1.0)
    assert np.isclose(float(dynamics_schedule(3)), 1.0)
    assert np.isclose(float(momentum_schedule(3)), config.momentum_weight_end)
