"""Hydra entrypoint for checkpoint evaluation."""

import json

from NMS.cli._common import (
    compose_cli_config,
    create_run_directory,
    json_value,
    resolve_problem_config,
    write_run_metadata,
)
from NMS.problems import build_steering


def main():
    config = compose_cli_config()
    if not config.checkpoint_path:
        raise ValueError("set checkpoint_path=/path/to/checkpoint")
    config = resolve_problem_config(config)
    output = create_run_directory()
    write_run_metadata(output, config)
    steering = build_steering(config)
    steering.load_checkpoint(config.checkpoint_path)
    result = steering.evaluate(n_samples=int(config.evaluation.n_samples))
    serializable = {
        key: value
        for key, value in result.items()
        if key not in {"trajectory", "target_samples"}
    }
    (output / "metrics.json").write_text(
        json.dumps(json_value(serializable), indent=2) + "\n"
    )
    print(json.dumps(json_value(serializable), indent=2))


if __name__ == "__main__":
    main()
