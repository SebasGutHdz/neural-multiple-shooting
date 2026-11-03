"""Focused multi-head momentum model and training checks."""

import json

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax
import pytest
from jax import random
from omegaconf import OmegaConf

import NMS.training.trainer as trainer_module
from NMS import ModelConfig, MultiHeadMomentumMLP, NonlinearDensitySteering, Potential
from NMS.cli._common import resolve_problem_config
from NMS.config import OptimizerConfig, SinkhornConfig, SolverConfig, TrainConfig, WarmupConfig
from NMS.training import action_sinkhorn_step, momentum_warmup_step


def sample_standard(key, n):
    return random.normal(key, (n, 2))


def parameter_arrays(model):
    return [jnp.array(value) for value in jax.tree.leaves(nnx.state(model, nnx.Param))]


def test_cli_model_overrides_selected_problem():
    config = OmegaConf.create(
        {
            "problem": "asinh",
            "model": {
                "architecture": "multi_head",
                "body_width": 12,
                "body_depth": 2,
                "head_width": 7,
                "head_depth": 1,
                "train_body_during_main": False,
            },
        }
    )
    resolved = resolve_problem_config(config)
    assert resolved.problem.model.num_shooting_nets == 5
    assert resolved.problem.model.architecture == "multi_head"
    assert resolved.problem.model.body_width == 12
    assert resolved.problem.model.train_body_during_main is False
    assert "model" not in resolved

def small_multi_head_steering(
    *,
    train_body_during_main=True,
    warmup_enabled=True,
    warmup_steps=1,
    body_width=8,
):
    return NonlinearDensitySteering(
        sample_standard,
        sample_standard,
        Potential.zero(),
        dim=2,
        control_dim=2,
        model_config=ModelConfig(
            architecture="multi_head",
            num_shooting_nets=2,
            body_width=body_width,
            body_depth=1,
            head_width=8,
            head_depth=1,
            train_body_during_main=train_body_during_main,
        ),
        warmup_config=WarmupConfig(
            enabled=warmup_enabled,
            steps=warmup_steps,
            batch_size=8,
        ),
        train_config=TrainConfig(
            epochs=1,
            total_data=10,
            batch_size=4,
            test_fraction=0.2,
            optimizer=OptimizerConfig(
                learning_rate=1e-3,
                clip_norm=5.0,
                weight_decay=0.1,
            ),
            sinkhorn=SinkhornConfig(epsilon=0.1, max_iterations=20),
            solver=SolverConfig(name="rk4", n_sub_steps=2),
        ),
    )


def component_arrays(component):
    return [jnp.array(value) for value in jax.tree.leaves(nnx.state(component, nnx.Param))]


def assert_any_parameter_changed(before, after):
    assert any(
        not jnp.array_equal(old, new)
        for old, new in zip(before, after, strict=True)
    )


def run_main_update(steering, source, target):
    partition, wrt = trainer_module._main_trainable_partition(steering)
    optimizer = trainer_module._optimizer(
        steering.model,
        steering.train_config.optimizer,
        2,
        wrt=wrt,
    )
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
        wrt=wrt,
    )
    outputs[0].block_until_ready()
    return partition, wrt, optimizer


def test_multi_head_config_validation():
    with pytest.raises(ValueError, match="unknown model architecture"):
        ModelConfig(architecture="unknown")
    with pytest.raises(ValueError, match="requires body_width"):
        ModelConfig(architecture="multi_head")
    with pytest.raises(ValueError, match="body_width must be positive"):
        ModelConfig(
            architecture="multi_head",
            body_width=0,
            body_depth=1,
            head_width=8,
            head_depth=1,
        )


def test_multi_head_model_is_deterministic_and_routes_shared_latents():
    model = MultiHeadMomentumMLP(2, 8, 2, 6, 1, 2, rngs=nnx.Rngs(7))
    duplicate = MultiHeadMomentumMLP(2, 8, 2, 6, 1, 2, rngs=nnx.Rngs(7))
    assert model.heads[0] is not model.heads[1]
    assert len(model.body.layers) == 2
    assert len(model.heads[0].layers) == 1
    assert all(
        jnp.array_equal(left, right)
        for left, right in zip(
            parameter_arrays(model), parameter_arrays(duplicate), strict=True
        )
    )

    x = random.normal(random.PRNGKey(8), (4, 2))
    routed = model.momentum_at(x, jnp.array([0.0, 0.49, 0.5, 1.0]))
    expected = jnp.concatenate(
        (
            model.momentum_for_segment(x[:2], 0),
            model.momentum_for_segment(x[2:], 1),
        )
    )
    assert routed.shape == x.shape
    assert jnp.allclose(routed, expected)


def test_multi_head_warmup_updates_body_and_heads():
    steering = small_multi_head_steering()
    optimizer = nnx.Optimizer(steering.model, optax.adam(1e-2), wrt=nnx.Param)
    body_before = component_arrays(steering.model.body)
    heads_before = component_arrays(steering.model.heads)
    loss = momentum_warmup_step(
        steering.model,
        optimizer,
        random.normal(random.PRNGKey(30), (32, 2)),
        random.normal(random.PRNGKey(31), (32, 2)),
        random.PRNGKey(32),
        steering.horizon,
    )
    loss.block_until_ready()
    assert_any_parameter_changed(body_before, component_arrays(steering.model.body))
    assert_any_parameter_changed(heads_before, component_arrays(steering.model.heads))


@pytest.mark.parametrize(
    ("train_body", "warmup_enabled", "warmup_steps", "expected"),
    (
        (True, True, 1, "all"),
        (False, True, 1, "heads"),
        (False, False, 1, "all"),
        (False, True, 0, "all"),
    ),
)
def test_main_trainable_partition_policy(
    train_body, warmup_enabled, warmup_steps, expected
):
    steering = small_multi_head_steering(
        train_body_during_main=train_body,
        warmup_enabled=warmup_enabled,
        warmup_steps=warmup_steps,
    )
    partition, _ = trainer_module._main_trainable_partition(steering)
    assert partition == expected


def test_frozen_body_is_excluded_from_main_update_and_weight_decay():
    steering = small_multi_head_steering(train_body_during_main=False)
    source = sample_standard(random.PRNGKey(33), 4)
    target = sample_standard(random.PRNGKey(34), 4)
    body_before = component_arrays(steering.model.body)
    heads_before = component_arrays(steering.model.heads)
    partition, _, _ = run_main_update(steering, source, target)
    assert partition == "heads"
    assert all(
        jnp.array_equal(old, new)
        for old, new in zip(
            body_before, component_arrays(steering.model.body), strict=True
        )
    )
    assert_any_parameter_changed(heads_before, component_arrays(steering.model.heads))


@pytest.mark.parametrize(
    ("train_body", "warmup_enabled"),
    ((True, True), (False, False)),
)
def test_main_update_trains_body_when_enabled_or_warmup_is_disabled(
    train_body, warmup_enabled
):
    steering = small_multi_head_steering(
        train_body_during_main=train_body,
        warmup_enabled=warmup_enabled,
    )
    source = sample_standard(random.PRNGKey(35), 4)
    target = sample_standard(random.PRNGKey(36), 4)
    body_before = component_arrays(steering.model.body)
    heads_before = component_arrays(steering.model.heads)
    partition, _, _ = run_main_update(steering, source, target)
    assert partition == "all"
    assert_any_parameter_changed(body_before, component_arrays(steering.model.body))
    assert_any_parameter_changed(heads_before, component_arrays(steering.model.heads))


def test_multi_head_checkpoint_round_trip_and_structure_validation(tmp_path):
    steering = small_multi_head_steering()
    source = sample_standard(random.PRNGKey(37), 3)
    before = steering.rollout(source).x_final
    checkpoint = steering.save_checkpoint(tmp_path / "multi_head")
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    assert metadata["model"]["architecture"] == "multi_head"
    assert "train_body_during_main" not in metadata["model"]

    restored = small_multi_head_steering(train_body_during_main=False)
    restored.load_checkpoint(checkpoint)
    assert jnp.allclose(before, restored.rollout(source).x_final)

    incompatible = small_multi_head_steering(body_width=9)
    with pytest.raises(ValueError, match="incompatible checkpoint"):
        incompatible.load_checkpoint(checkpoint)


def test_frozen_partition_checkpoint_restores_optimizer_state(tmp_path):
    baseline = small_multi_head_steering(train_body_during_main=False)
    interrupted = small_multi_head_steering(train_body_during_main=False)
    source = sample_standard(random.PRNGKey(38), 4)
    target = sample_standard(random.PRNGKey(39), 4)

    baseline_partition, baseline_wrt = trainer_module._main_trainable_partition(baseline)
    baseline_optimizer = trainer_module._optimizer(
        baseline.model, baseline.train_config.optimizer, 2, wrt=baseline_wrt
    )
    interrupted_partition, interrupted_wrt = trainer_module._main_trainable_partition(
        interrupted
    )
    interrupted_optimizer = trainer_module._optimizer(
        interrupted.model, interrupted.train_config.optimizer, 2, wrt=interrupted_wrt
    )

    for steering, optimizer, wrt in (
        (baseline, baseline_optimizer, baseline_wrt),
        (interrupted, interrupted_optimizer, interrupted_wrt),
    ):
        action_sinkhorn_step(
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
            wrt=wrt,
        )[0].block_until_ready()

    checkpoint = trainer_module.save_training_checkpoint(
        interrupted,
        interrupted_optimizer,
        tmp_path / "step_000001",
        epoch=1,
        batch_index=1,
        global_step=1,
        total_steps=2,
        steps_per_epoch=2,
        data_metadata={},
        main_trainable_partition=interrupted_partition,
    )
    action_sinkhorn_step(
        baseline.model,
        baseline_optimizer,
        source,
        target,
        1.0,
        0.1,
        0.0,
        0.0,
        steering=baseline,
        n_sub_steps=2,
        wrt=baseline_wrt,
    )[0].block_until_ready()

    resumed = small_multi_head_steering(train_body_during_main=False)
    resumed_partition, resumed_wrt = trainer_module._main_trainable_partition(resumed)
    resumed_optimizer = trainer_module._optimizer(
        resumed.model, resumed.train_config.optimizer, 2, wrt=resumed_wrt
    )
    trainer_module.load_training_checkpoint(
        resumed,
        resumed_optimizer,
        checkpoint,
        steps_per_epoch=2,
        main_trainable_partition=resumed_partition,
    )
    action_sinkhorn_step(
        resumed.model,
        resumed_optimizer,
        source,
        target,
        1.0,
        0.1,
        0.0,
        0.0,
        steering=resumed,
        n_sub_steps=2,
        wrt=resumed_wrt,
    )[0].block_until_ready()

    assert baseline_partition == resumed_partition == "heads"
    assert all(
        jnp.allclose(expected, actual)
        for expected, actual in zip(
            parameter_arrays(baseline.model),
            parameter_arrays(resumed.model),
            strict=True,
        )
    )

    incompatible = small_multi_head_steering(train_body_during_main=True)
    incompatible_optimizer = trainer_module._optimizer(
        incompatible.model, incompatible.train_config.optimizer, 2
    )
    with pytest.raises(ValueError, match="main_trainable_partition"):
        trainer_module.load_training_checkpoint(
            incompatible,
            incompatible_optimizer,
            checkpoint,
            steps_per_epoch=2,
            main_trainable_partition="all",
        )
