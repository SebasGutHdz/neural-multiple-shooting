"""Interface-consistency diagnostics on free transport, where answers are analytic."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from NMS import ModelConfig, NonlinearDensitySteering, Potential
from NMS.config import SinkhornConfig, SolverConfig, TrainConfig
from NMS.evaluation.consistency import (
    curl_ratio,
    greedy_interface_removal,
    momentum_sensitivity,
    replay_comparison,
    replay_mask,
    summarize_sensitivity,
)


def sample_standard(key, n):
    return random.normal(key, (n, 2))


class FieldModel:
    """Momentum model given by explicit per-segment functions of position."""

    def __init__(self, fields):
        self.fields = tuple(fields)
        self.num_segments = len(self.fields)

    def momentum_for_segment(self, x, segment):
        return jax.vmap(self.fields[int(segment)])(x)


def free_transport(num_segments=2, solver="rk4"):
    return NonlinearDensitySteering(
        sample_standard,
        sample_standard,
        Potential.zero(),
        dim=2,
        control_dim=2,
        model_config=ModelConfig(num_shooting_nets=num_segments, width=8, depth=1),
        train_config=TrainConfig(
            epochs=1,
            total_data=10,
            batch_size=4,
            test_fraction=0.2,
            sinkhorn=SinkhornConfig(epsilon=0.1, max_iterations=50),
            solver=SolverConfig(name=solver, n_sub_steps=4),
        ),
        solver=solver,
    )


def constant(value):
    value = jnp.asarray(value, dtype=jnp.float32)
    return lambda x: value + 0.0 * x


def test_default_mask_reproduces_full_reset_rollout_exactly():
    steering = free_transport(num_segments=3)
    source = sample_standard(random.PRNGKey(0), 6)
    key = random.PRNGKey(1)
    default = steering.rollout(source, key=key)
    explicit = steering.rollout(source, key=key, reset_mask=(True, True, True))
    for left, right in zip(default, explicit, strict=True):
        assert jnp.array_equal(left, right)


def test_replay_has_zero_interface_defect_and_validates_mask():
    steering = free_transport(num_segments=3)
    source = sample_standard(random.PRNGKey(0), 6)
    trajectory = steering.rollout(source, reset_mask=replay_mask(3))
    assert jnp.array_equal(
        trajectory.boundary_momentum_left, trajectory.boundary_momentum_right
    )
    with pytest.raises(ValueError, match="length"):
        steering.rollout(source, reset_mask=(True, False))
    with pytest.raises(ValueError, match=r"reset_mask\[0\]"):
        steering.rollout(source, reset_mask=(False, True, True))


def test_replay_of_consistent_fields_matches_ordinary_rollout():
    steering = free_transport(num_segments=2)
    steering.model = FieldModel([constant([1.0, -0.5]), constant([1.0, -0.5])])
    source = sample_standard(random.PRNGKey(0), 8)
    target = sample_standard(random.PRNGKey(1), 8)
    comparison = replay_comparison(
        steering, source, target, key=random.PRNGKey(2), online_sinkhorn_batch_size=None
    )
    assert comparison["deviation"]["path_rms"] == pytest.approx(0.0, abs=1e-6)
    assert comparison["masked"]["action"] == pytest.approx(
        comparison["ordinary"]["action"], rel=1e-6
    )
    assert comparison["ordinary"]["boundary_momentum_jump_rms"] == pytest.approx(0.0, abs=1e-6)


def test_replay_of_inconsistent_fields_deviates_by_the_skipped_jump():
    steering = free_transport(num_segments=2)
    steering.model = FieldModel([constant([1.0, 0.0]), constant([2.0, 0.0])])
    source = sample_standard(random.PRNGKey(0), 8)
    target = sample_standard(random.PRNGKey(1), 8)
    comparison = replay_comparison(
        steering, source, target, key=random.PRNGKey(2), online_sinkhorn_batch_size=None
    )
    # Ordinary: velocity 1 then 2 on halves of [0, 1]; replay: velocity 1 throughout.
    assert comparison["deviation"]["terminal_rms"] == pytest.approx(0.5, rel=1e-5)
    assert comparison["masked"]["boundary_momentum_jump_rms"] == pytest.approx(0.0, abs=1e-7)
    assert comparison["ordinary"]["action"] == pytest.approx(0.5 * (0.5 * 1 + 0.5 * 4), rel=1e-5)
    assert comparison["masked"]["action"] == pytest.approx(0.5, rel=1e-5)


def test_greedy_removal_ends_at_replay():
    steering = free_transport(num_segments=3)
    steering.model = FieldModel([constant([1.0, 0.0])] * 3)
    source = sample_standard(random.PRNGKey(0), 8)
    target = sample_standard(random.PRNGKey(1), 8)
    records = greedy_interface_removal(
        steering, source, target, key=random.PRNGKey(2), online_sinkhorn_batch_size=None
    )
    assert [record["active_interfaces"] for record in records] == [2, 1, 0]
    assert records[-1]["reset_mask"] == [True, False, False]
    assert all(record["path_rms"] == pytest.approx(0.0, abs=1e-6) for record in records)


def test_momentum_sensitivity_free_transport_is_analytic():
    steering = free_transport(num_segments=2)
    steering.model = FieldModel([constant([1.0, 0.0]), constant([0.5, 0.5])])
    source = sample_standard(random.PRNGKey(0), 6)
    sensitivity = momentum_sensitivity(
        steering, source, probe_indices=[0, 3], key=random.PRNGKey(1)
    )
    # Constant downstream field discards the kick at t_1: dQ_T/dP(t_0) = 0.5 I.
    np.testing.assert_allclose(sensitivity["closed_loop"][0], 0.5, rtol=1e-5)
    np.testing.assert_allclose(sensitivity["closed_loop"][1], 0.5, rtol=1e-5)
    # Without resets the kick acts over the whole horizon: dQ_T/dP(t_0) = I.
    np.testing.assert_allclose(sensitivity["open_loop_replay"], 1.0, rtol=1e-5)
    summary = summarize_sensitivity(sensitivity)
    assert summary["median_open_over_closed_segment0"] == pytest.approx(2.0, rel=1e-5)


def test_momentum_sensitivity_feedback_gain_enters_closed_loop():
    steering = free_transport(num_segments=2)
    gain = 0.4
    steering.model = FieldModel([constant([1.0, 0.0]), lambda x: gain * x])
    source = sample_standard(random.PRNGKey(0), 6)
    sensitivity = momentum_sensitivity(
        steering, source, probe_indices=[1], key=random.PRNGKey(1), segments=[0]
    )
    # Q_T = Q_1 + 0.5 * gain * Q_1, Q_1 = x + 0.5 P(t_0): dQ_T/dP = 0.5 (1 + 0.5 gain).
    np.testing.assert_allclose(
        sensitivity["closed_loop"][0], 0.5 * (1 + 0.5 * gain), rtol=1e-5
    )


def test_curl_ratio_separates_gradient_and_rotation_fields():
    psi = lambda x: jnp.sum(x**2) + x[0] * x[1] + jnp.sin(x[0])  # noqa: E731
    gradient = jax.grad(psi)
    rotation = lambda x: jnp.array([-x[1], x[0]])  # noqa: E731
    model = FieldModel([gradient, rotation])
    positions = sample_standard(random.PRNGKey(0), 16)
    ratios = curl_ratio(model, [positions, positions])
    np.testing.assert_allclose(ratios[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(ratios[1], 1.0, rtol=1e-6)


def test_traced_mask_matches_tuple_mask_under_jit():
    steering = free_transport(num_segments=3)
    source = sample_standard(random.PRNGKey(0), 6)
    key = random.PRNGKey(1)
    rollout = jax.jit(
        lambda x, mask: steering.rollout(x, key=key, reset_mask=mask).positions
    )
    for mask in ((True, True, True), (True, False, True), (True, False, False)):
        expected = steering.rollout(source, key=key, reset_mask=mask).positions
        actual = rollout(source, jnp.asarray(mask))
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_legacy_config_normalization_is_strict():
    from omegaconf import OmegaConf

    from NMS.cli.evaluate_consistency import normalize_legacy_config

    config = OmegaConf.create(
        {
            "problem": {"model": {"architecture": "independent", "width": 8}},
            "model": {"architecture": None, "width": None},
        }
    )
    normalized = normalize_legacy_config(config)
    assert "architecture" not in normalized.problem.model
    assert "model" not in normalized
    with pytest.raises(ValueError, match="architecture"):
        normalize_legacy_config(
            OmegaConf.create({"problem": {"model": {"architecture": "multi_head"}}})
        )
    with pytest.raises(ValueError, match="override"):
        normalize_legacy_config(
            OmegaConf.create({"problem": {"model": {}}, "model": {"width": 64}})
        )


def test_replay_snapshots_share_limits_and_flag_escaped_particles():
    import matplotlib

    matplotlib.use("Agg")
    from NMS.evaluation.consistency import plot_replay_snapshots

    steering = free_transport(num_segments=2)
    steering.model = FieldModel([constant([1.0, 0.0]), constant([1.0, 0.0])])
    source = sample_standard(random.PRNGKey(0), 50)
    target = sample_standard(random.PRNGKey(1), 50) + jnp.array([1.0, 0.0])
    ordinary = steering.rollout(source, key=random.PRNGKey(2))
    steering.model = FieldModel([constant([40.0, 0.0]), constant([40.0, 0.0])])
    replay = steering.rollout(source, key=random.PRNGKey(2), reset_mask=replay_mask(2))
    figure, axes = plot_replay_snapshots(
        ordinary, replay, target, potential=steering.potential, projection=(0, 1)
    )
    assert axes.shape == (2, 5)
    assert axes[0, 0].get_xlim() == axes[1, 4].get_xlim()
    assert "outside" in axes[1, 4].get_title()
    assert "outside" not in axes[0, 4].get_title()
    figure.clf()


def test_two_unicycle_obstacle_plot_kwargs_follow_config():
    from omegaconf import OmegaConf

    from NMS.cli.evaluate_two_unicycle import obstacle_plot_kwargs

    config = OmegaConf.create(
        {"problem": {"potential": {"linear": [{
            "name": "two_unicycle_gaussian_obstacle",
            "coefficient": -1.0,
            "kwargs": {"centers": [[3.0, -0.5], [3.0, 2.5]], "radius": 0.75, "sharpness": 100.0},
        }]}}}
    )
    assert obstacle_plot_kwargs(config) == {
        "obstacle_centers": ((3.0, -0.5), (3.0, 2.5)),
        "obstacle_radius": 0.75,
        "obstacle_sharpness": 100.0,
    }
