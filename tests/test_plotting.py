import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt

from NMS.evaluation import plot_training_loss
from NMS.problems import PROBLEM_NAMES, build_problem, load_config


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


def test_plot_training_loss_separates_weighted_components():
    history = {
        "loss": [5.0, 3.0, 1.5],
        "action": [-2.0, -1.0, -0.5],
        "terminal_penalty": [6.0, 3.5, 1.5],
        "momentum_penalty": [1.0, 0.5, 0.5],
    }

    figure, axes = plot_training_loss(history)

    assert len(axes) == 2
    assert axes[0].get_yscale() == "linear"
    assert axes[1].get_yscale() == "linear"
    assert axes[0].get_lines()[0].get_label() == "total loss"
    component_labels = {
        line.get_label() for line in axes[1].get_lines() if not line.get_label().startswith("_")
    }
    assert component_labels == {
        "action",
        "weighted Sinkhorn penalty",
        "weighted momentum penalty",
    }
    assert list(axes[1].get_lines()[0].get_ydata()) == history["action"]
    plt.close(figure)
