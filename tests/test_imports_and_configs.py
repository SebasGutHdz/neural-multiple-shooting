import importlib
import json
from pathlib import Path

import jax.numpy as jnp
from jax import random
from omegaconf import OmegaConf

from NMS.cli._common import resolve_problem_config
from NMS.problems import PROBLEM_NAMES, build_problem, build_steering, load_config
from NMS.SteeringFunctions import GaussianMixtureObstacle
from NMS.SteeringFunctions.internal_potentials import (
    EntropyPotential,
    TwoUnicycleSpatialEntropyPotential,
)


def test_public_modules_import():
    for name in (
        "NMS",
        "NMS.SteeringFunctions",
        "NMS.ODEs_solver",
        "NMS.models",
        "NMS.training",
        "NMS.evaluation",
        "NMS.problems",
    ):
        importlib.import_module(name)


def test_all_problem_configs_load():
    assert len(PROBLEM_NAMES) == 10
    for name in PROBLEM_NAMES:
        problem = build_problem(load_config(name).problem)
        assert problem.name == name
        assert problem.dim > 0
        assert problem.control_dim > 0


def test_vneck_entropy_config_uses_yaml_coefficient_and_fixed_bandwidth():
    config = load_config("vneck_entropy")
    problem = build_problem(config.problem)
    term = problem.potential.internal[0]

    assert term.coefficient == -10.0
    assert isinstance(term.potential, EntropyPotential)
    assert term.potential.bandwidth == 1.5


def test_two_unicycle_config_uses_spatial_marginal_entropy():
    config = load_config("two_unicycle")
    problem = build_problem(config.problem)
    term = problem.potential.internal[0]

    assert term.coefficient == -5.0
    assert isinstance(term.potential, TwoUnicycleSpatialEntropyPotential)
    assert term.potential.bandwidth == 1.5
    assert term.potential.density_floor == 1.0e-12
    assert term.potential.landmarks == 256


def test_euler_solver_config_builds_steering():
    config = load_config("double_integrator_drag")
    config.train.solver.name = "euler"

    steering = build_steering(config)

    assert steering.solver.name == "euler"


def test_gaussian_obstacle_problem_config_and_diagnostic():
    config = load_config("gmm_gaussian_obstacle")
    problem = build_problem(config.problem)
    term = problem.potential.linear[0]

    assert problem.name == "gmm_gaussian_obstacle"
    assert term.coefficient == -500.0
    assert isinstance(term.potential, GaussianMixtureObstacle)
    assert term.potential.sigma == 0.75
    assert term.potential.amplitude == 1.0

    samples = problem.sample_mu(random.PRNGKey(20), 7)
    assert samples.shape == (7, 2)
    assert jnp.all(jnp.isfinite(samples))

    diagnostic = problem.diagnostics(jnp.array([[8.0, 6.0]], dtype=jnp.float32))
    assert jnp.allclose(diagnostic["obstacle_clearance_margin"], 0.5)


def test_cli_model_overrides_deep_merge_into_selected_problem():
    config = OmegaConf.create(
        {
            "problem": "asinh",
            "seed": 17,
            "model": {
                "num_shooting_nets": None,
                "width": 12,
                "depth": None,
            },
        }
    )
    resolved = resolve_problem_config(config)
    assert resolved.problem.name == "asinh"
    assert resolved.problem.model.num_shooting_nets == 1
    assert resolved.problem.model.width == 12
    assert "model" not in resolved
    assert resolved.seed == 17


def test_repository_has_no_parent_dependencies():
    root = Path(__file__).parents[1]
    forbidden = ("saddle" + "_ms", "load_notebook_definition_cells", "sys.path.append")
    for directory in (root / "src", root / "configs", root / "examples"):
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".ipynb"}:
                text = path.read_text()
                assert all(token not in text for token in forbidden), path


def test_example_notebooks_are_clean_json():
    examples = Path(__file__).parents[1] / "examples"
    notebooks = sorted(examples.glob("*.ipynb"))
    assert len(notebooks) == 4
    for path in notebooks:
        notebook = json.loads(path.read_text())
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                assert cell.get("outputs", []) == []
                assert cell.get("execution_count") is None
                compile("".join(cell["source"]), f"{path.name}:cell-{index}", "exec")
