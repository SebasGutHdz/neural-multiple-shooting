"""Hydra entrypoint for training."""

from NMS.cli._common import (
    compose_cli_config,
    create_run_directory,
    experiment_name,
    resolve_problem_config,
    write_run_metadata,
)
from NMS.problems import build_steering


def main():
    config = compose_cli_config()
    config = resolve_problem_config(config)
    output = create_run_directory(experiment=experiment_name(config))
    write_run_metadata(output, config)
    steering = build_steering(config)
    steering.warm_start()
    steering.fit(
        output_dir=output,
        evaluation_config=config.get("evaluation", {}),
        checkpoint_config=config.get("checkpoint", {}),
    )
    checkpoint = steering.save_checkpoint(output / "checkpoints" / "final")
    print(f"saved checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
