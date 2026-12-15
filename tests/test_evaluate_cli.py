"""CLI checks for optional evaluation animation."""

import json
import sys

import numpy as np
import pytest

from NMS.cli import evaluate as evaluate_cli


@pytest.mark.parametrize("animate", [False, True])
@pytest.mark.parametrize(
    ("problem", "control_dim", "expected_labels"),
    (
        ("coulomb_roots", 12, ("$v_0$", "$v_1$")),
        ("asinh", 1, ("$v_0$",)),
        ("unicycle", 2, ("v", "ω")),
    ),
)
def test_nms_evaluate_animation_is_opt_in(
    tmp_path, monkeypatch, animate, problem, control_dim, expected_labels
):
    arguments = [
        "nms-evaluate",
        f"problem={problem}",
        "checkpoint_path=unused",
        "evaluation.n_samples=3",
    ]
    if animate:
        arguments.append("--animate")
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setattr(evaluate_cli, "create_run_directory", lambda: tmp_path)

    saved_config = {}
    monkeypatch.setattr(
        evaluate_cli,
        "write_run_metadata",
        lambda output, config: saved_config.update(animate=config.evaluation.animate),
    )

    class FakeSteering:
        potential = None
        projection = (0, 1)

        def __init__(self):
            self.control_dim = control_dim

        def load_checkpoint(self, path):
            assert path == "unused"

        def evaluate(self, *, n_samples):
            assert n_samples == 3
            return {"metric": 1.0, "trajectory": object(), "target_samples": object()}

    monkeypatch.setattr(evaluate_cli, "build_steering", lambda config: FakeSteering())

    control_calls = []

    def fake_distribution(steering, trajectory, *, control_indices):
        control_calls.append(control_indices)
        return {"times": np.array([0.0]), "controls": np.zeros((1, 3, len(control_indices)))}

    monkeypatch.setattr(evaluate_cli, "controller_distribution", fake_distribution)
    plot_labels = []

    class FakeFigure:
        def savefig(self, *args, **kwargs):
            pass

        def clf(self):
            pass

    def fake_plot(distribution, *, labels):
        plot_labels.append(labels)
        return FakeFigure(), None

    monkeypatch.setattr(evaluate_cli, "plot_controller_distributions", fake_plot)
    monkeypatch.setattr(evaluate_cli, "plot_controller_heatmaps", fake_plot)
    save_calls = []
    monkeypatch.setattr(
        evaluate_cli,
        "save_particle_evolution",
        lambda *args, **kwargs: save_calls.append(kwargs),
    )

    evaluate_cli.main()

    assert saved_config["animate"] is animate
    assert json.loads((tmp_path / "metrics.json").read_text()) == {"metric": 1.0}
    assert control_calls == [tuple(range(len(expected_labels)))]
    assert plot_labels == [expected_labels, expected_labels]
    assert (tmp_path / "figures" / "controller_distribution.npz").exists()
    assert len(save_calls) == 1
    assert save_calls[0]["animate"] is animate
    assert save_calls[0]["tag"] == problem
    assert save_calls[0]["n_snapshot_trajectories"] == 3
