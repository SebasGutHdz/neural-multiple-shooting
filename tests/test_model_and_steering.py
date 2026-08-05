import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax
from jax import random

from NMS import ModelConfig, NonlinearDensitySteering, Potential, SegmentedMomentumMLP
from NMS.config import SinkhornConfig, SolverConfig, TrainConfig
from NMS.training import action_sinkhorn_step, momentum_warmup_step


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
            steps=1,
            pilot_steps=1,
            batch_size=4,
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
