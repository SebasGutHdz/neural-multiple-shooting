import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax import random

from NMS import ModelConfig, NonlinearDensitySteering, Potential, SegmentedMomentumMLP
from NMS.config import SinkhornConfig, SolverConfig, TrainConfig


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
