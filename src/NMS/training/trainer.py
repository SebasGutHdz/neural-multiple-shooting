"""Reference warmup and step-controlled epoch-pass training loops."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import NamedTuple

import flax.nnx as nnx
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax import serialization
from jax import random
from tqdm.auto import tqdm

from NMS.evaluation.plotting import (
    PUBLICATION_DPI,
    plot_training_loss,
    save_evaluation_plots,
)
from NMS.SteeringFunctions.potential import PotentialScales

from .objectives import (
    action_sinkhorn_step,
    momentum_continuity_penalty,
    momentum_warmup_step,
    relative_momentum_interface_defect,
)
from .transport import empirical_w2_exact, ot_barycentric_targets, sinkhorn_divergence

TRAIN_STEP_NAMES = (
    "loss",
    "kinetic_integral",
    "potential_integral",
    "action",
    "terminal_sinkhorn",
    "terminal_penalty",
    "momentum_continuity",
    "momentum_penalty",
    "grad_norm",
)

METRIC_COLUMNS = (
    "epoch",
    "global_step",
    "total_steps",
    "steps_per_epoch",
    "loss",
    "w2_distance",
    "terminal_sinkhorn",
    "action",
    "kinetic_integral",
    "potential_integral",
    "interface_defect",
    "relative_interface_defect",
    "terminal_penalty",
    "momentum_penalty",
    "potential_scale",
    "potential_linear_scale",
    "potential_internal_scale",
    "potential_interaction_scale",
    "dynamics_scale",
    "momentum_weight",
    "train_loss",
    "train_terminal_sinkhorn",
    "train_action",
    "train_kinetic_integral",
    "train_potential_integral",
    "train_interface_defect",
    "train_terminal_penalty",
    "train_momentum_penalty",
    "train_grad_norm",
    "dropped_train_samples",
)

TRAINING_HISTORY_COLUMNS = (
    "epoch",
    "batch_index",
    "global_step",
    "loss",
    "action",
    "terminal_penalty",
    "momentum_penalty",
    "terminal_sinkhorn",
    "momentum_continuity",
    "terminal_weight",
    "momentum_weight",
    "kinetic_integral",
    "potential_integral",
    "grad_norm",
    "potential_scale",
    "potential_linear_scale",
    "potential_internal_scale",
    "potential_interaction_scale",
    "dynamics_scale",
)


class DataSplit(NamedTuple):
    train_source: jnp.ndarray
    train_target: jnp.ndarray
    test_source: jnp.ndarray
    test_target: jnp.ndarray
    metadata: dict[str, int | float | bool]


def _config_get(config, name, default=None):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    if hasattr(config, "get"):
        return config.get(name, default)
    return getattr(config, name, default)


def _optimizer(model, config, steps):
    schedule = optax.cosine_decay_schedule(
        config.learning_rate, max(1, int(0.8 * steps)), alpha=0.01
    )
    transform = optax.chain(
        optax.clip_by_global_norm(config.clip_norm),
        optax.adamw(schedule, weight_decay=config.weight_decay),
    )
    return nnx.Optimizer(model, transform, wrt=nnx.Param)


def _split_count(config):
    return int(config.total_data * (1.0 - config.test_fraction))


def _training_batches(config):
    return _split_count(config) // config.batch_size


def _continuation_schedules(config, total_updates):
    potential_steps = max(1, int(total_updates * config.potential_continuation_fraction))
    dynamics_steps = max(1, int(total_updates * config.dynamics_continuation_fraction))
    component_names = ("linear", "internal", "interaction")
    grouped = any(
        getattr(config, f"potential_{name}_scale_{edge}") is not None
        for name in component_names
        for edge in ("start", "end")
    )
    if grouped:
        schedules = {}
        for name in component_names:
            start = getattr(config, f"potential_{name}_scale_start")
            end = getattr(config, f"potential_{name}_scale_end")
            schedules[name] = optax.linear_schedule(
                0.0 if start is None else start,
                1.0 if end is None else end,
                potential_steps,
            )

        def potential_schedule(step):
            return PotentialScales(*(schedules[name](step) for name in component_names))
    else:
        potential_schedule = optax.linear_schedule(0.0, 1.0, potential_steps)
    dynamics_schedule = optax.linear_schedule(
        config.dynamics_scale_start,
        config.dynamics_scale_end,
        dynamics_steps,
    )
    momentum_schedule = optax.linear_schedule(
        config.momentum_weight_start,
        config.momentum_weight_end,
        max(potential_steps, dynamics_steps),
    )
    return potential_schedule, dynamics_schedule, momentum_schedule


def build_data_split(steering, config):
    """Sample and deterministically split fixed source and target datasets."""

    train_count = _split_count(config)
    steering.key, key_source, key_target, key_source_perm, key_target_perm = random.split(
        steering.key, 5
    )
    source = jnp.asarray(steering.sample_mu(key_source, config.total_data))
    target = jnp.asarray(steering.sample_nu(key_target, config.total_data))
    source = source[random.permutation(key_source_perm, config.total_data)]
    target = target[random.permutation(key_target_perm, config.total_data)]
    metadata = {
        "total_data": int(config.total_data),
        "train_count": int(train_count),
        "test_count": int(config.total_data - train_count),
        "test_fraction": float(config.test_fraction),
        "batch_size": int(config.batch_size),
        "steps_per_epoch": int(train_count // config.batch_size),
        "dropped_train_samples": int(train_count % config.batch_size),
        "independent_source_target_shuffle": True,
    }
    return DataSplit(
        source[:train_count],
        target[:train_count],
        source[train_count:],
        target[train_count:],
        metadata,
    )


def _save_data_split(output_dir, data):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "data_split.npz",
        train_source=np.asarray(data.train_source),
        train_target=np.asarray(data.train_target),
        test_source=np.asarray(data.test_source),
        test_target=np.asarray(data.test_target),
    )
    (output_dir / "data_split.json").write_text(json.dumps(data.metadata, indent=2) + "\n")


def _load_data_split(run_dir):
    run_dir = Path(run_dir)
    arrays = np.load(run_dir / "data_split.npz")
    metadata_path = run_dir / "data_split.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    return DataSplit(
        jnp.asarray(arrays["train_source"]),
        jnp.asarray(arrays["train_target"]),
        jnp.asarray(arrays["test_source"]),
        jnp.asarray(arrays["test_target"]),
        metadata,
    )


def _checkpoint_run_dir(path):
    path = Path(path)
    if path.parent.name == "checkpoints":
        return path.parent.parent
    return path.parent


def _restore_optimizer(optimizer, path):
    optimizer_path = Path(path) / "optimizer.msgpack"
    if not optimizer_path.exists():
        raise FileNotFoundError(f"training checkpoint is missing {optimizer_path}")
    template = nnx.state(optimizer)
    restored = serialization.from_bytes(
        nnx.to_pure_dict(template), optimizer_path.read_bytes()
    )
    nnx.replace_by_pure_dict(template, restored)
    nnx.update(optimizer, template)


def save_training_checkpoint(
    steering,
    optimizer,
    path,
    *,
    epoch,
    batch_index,
    global_step,
    total_steps,
    steps_per_epoch,
    data_metadata,
    epoch_rows=None,
    source_permutation=None,
    target_permutation=None,
):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    parameter_state = nnx.state(steering.model, nnx.Param)
    (path / "params.msgpack").write_bytes(
        serialization.to_bytes(nnx.to_pure_dict(parameter_state))
    )
    optimizer_state = nnx.state(optimizer)
    (path / "optimizer.msgpack").write_bytes(
        serialization.to_bytes(nnx.to_pure_dict(optimizer_state))
    )
    if source_permutation is not None and target_permutation is not None:
        np.savez(
            path / "epoch_state.npz",
            source_permutation=np.asarray(source_permutation),
            target_permutation=np.asarray(target_permutation),
        )
    metadata = steering._checkpoint_metadata() | {
        "warmup_history": steering.warmup_history,
        "history": steering.history,
        "training": {
            "epoch": int(epoch),
            "batch_index": int(batch_index),
            "global_step": int(global_step),
            "total_steps": int(total_steps),
            "total_updates": int(total_steps),
            "steps_per_epoch": int(steps_per_epoch),
            "data_split": data_metadata,
            "epoch_rows": epoch_rows or [],
            "steering_key": np.asarray(steering.key).tolist(),
        },
    }
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2) + chr(10))
    return path


def load_training_checkpoint(
    steering,
    optimizer,
    path,
    *,
    steps_per_epoch,
):
    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text())
    training = metadata.get("training", {})
    steering.load_checkpoint(path)
    _restore_optimizer(optimizer, path)
    steering.warmup_history = list(
        metadata.get("warmup_history", steering.warmup_history)
    )
    steering.history = {
        key: list(values)
        for key, values in metadata.get("history", steering.history).items()
    }
    if "steering_key" in training:
        steering.key = jnp.asarray(training["steering_key"], dtype=jnp.uint32)
    epoch_state_path = path / "epoch_state.npz"
    if epoch_state_path.exists():
        epoch_state = np.load(epoch_state_path)
        epoch = int(training.get("epoch", 1))
        batch_index = int(training.get("batch_index", 0))
        source_permutation = jnp.asarray(epoch_state["source_permutation"])
        target_permutation = jnp.asarray(epoch_state["target_permutation"])
    else:
        epoch = int(training.get("epoch", 0)) + 1
        batch_index = 0
        source_permutation = None
        target_permutation = None
    return {
        "epoch": epoch,
        "batch_index": batch_index,
        "global_step": int(training.get("global_step", 0)),
        "data_split": training.get("data_split", {}),
        "epoch_rows": training.get("epoch_rows", []),
        "source_permutation": source_permutation,
        "target_permutation": target_permutation,
    }


def warm_start(steering):
    config = steering.warmup_config
    if not config.enabled or config.steps == 0:
        return steering.warmup_history
    optimizer = _optimizer(steering.model, config.optimizer, config.steps)
    for _ in tqdm(range(config.steps), desc="momentum OT warmup"):
        steering.key, key_source, key_target, key_step = random.split(steering.key, 4)
        source = steering.sample_mu(key_source, config.batch_size)
        target = steering.sample_nu(key_target, config.batch_size)
        _, displacement = ot_barycentric_targets(
            source,
            target,
            config.ot_epsilon,
            endpoint_geometry=steering.endpoint_geometry,
        )
        loss = momentum_warmup_step(
            steering.model,
            optimizer,
            jnp.asarray(source),
            displacement,
            key_step,
            steering.horizon,
            bridge_std=config.bridge_std,
        )
        steering.warmup_history.append(float(loss))
    return steering.warmup_history


def _batch_indices(key, count):
    return random.permutation(key, count)


def _iter_batches(source, target, batch_size):
    count = (int(source.shape[0]) // batch_size) * batch_size
    for start in range(0, count, batch_size):
        yield source[start : start + batch_size], target[start : start + batch_size]


def _finite_values(step, values):
    if not all(np.isfinite(value) for value in values.values()):
        raise FloatingPointError(f"non-finite diagnostic at step {step}: {values}")


def _potential_scale_values(potential_scale):
    if isinstance(potential_scale, PotentialScales):
        linear, internal, interaction = map(float, potential_scale)
        return {
            "potential_scale": max(linear, internal, interaction),
            "potential_linear_scale": linear,
            "potential_internal_scale": internal,
            "potential_interaction_scale": interaction,
        }
    scale = float(potential_scale)
    return {
        "potential_scale": scale,
        "potential_linear_scale": scale,
        "potential_internal_scale": scale,
        "potential_interaction_scale": scale,
    }


def _train_metric_values(outputs, potential_scale, dynamics_scale, momentum_weight):
    values = {name: float(value) for name, value in zip(TRAIN_STEP_NAMES, outputs, strict=True)}
    values |= _potential_scale_values(potential_scale)
    values |= {
        "dynamics_scale": float(dynamics_scale),
        "momentum_weight": float(momentum_weight),
    }
    values["interface_defect"] = values["momentum_continuity"]
    return values


def _average_epoch_metrics(rows):
    if not rows:
        return {}
    names = sorted(set().union(*(row.keys() for row in rows)))
    averaged = {}
    for name in names:
        values = [row[name] for row in rows if name in row and np.isfinite(row[name])]
        if values:
            averaged[f"train_{name}"] = float(np.mean(values))
    return averaged


def _evaluation_subset(data, n_samples):
    count = min(int(n_samples), int(data.test_source.shape[0]))
    return data.test_source[:count], data.test_target[:count]


def _evaluate_fixed(steering, source, target, potential_scale, dynamics_scale, momentum_weight):
    trajectory = steering.rollout(
        source,
        n_sub_steps=steering.train_config.solver.n_sub_steps,
        potential_scale=potential_scale,
        dynamics_scale=dynamics_scale,
    )
    kinetic, potential, action = steering.trajectory_action(
        trajectory, potential_scale, dynamics_scale
    )
    terminal = sinkhorn_divergence(
        trajectory.x_final,
        target,
        steering.train_config.sinkhorn,
        endpoint_geometry=steering.endpoint_geometry,
    )
    interface_defect = momentum_continuity_penalty(trajectory)
    relative_interface_defect = relative_momentum_interface_defect(trajectory)
    terminal_penalty = steering.train_config.sinkhorn.terminal_weight * terminal
    momentum_penalty = momentum_weight * interface_defect
    loss = action + terminal_penalty + momentum_penalty
    _, w2 = empirical_w2_exact(
        trajectory.x_final, target, endpoint_geometry=steering.endpoint_geometry
    )
    return {
        "loss": float(loss),
        "w2_distance": float(w2),
        "terminal_sinkhorn": float(terminal),
        "action": float(action),
        "kinetic_integral": float(kinetic),
        "potential_integral": float(potential),
        "interface_defect": float(interface_defect),
        "relative_interface_defect": (
            None
            if relative_interface_defect is None
            else float(relative_interface_defect)
        ),
        "terminal_penalty": float(terminal_penalty),
        "momentum_penalty": float(momentum_penalty),
        **_potential_scale_values(potential_scale),
        "dynamics_scale": float(dynamics_scale),
        "momentum_weight": float(momentum_weight),
        "trajectory": trajectory,
        "target_samples": target,
    }


def _append_metrics(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in METRIC_COLUMNS})


def _training_history_row(
    steering,
    values,
    *,
    epoch,
    batch_index,
    global_step,
):
    return {
        "epoch": int(epoch),
        "batch_index": int(batch_index),
        "global_step": int(global_step),
        "terminal_weight": float(steering.train_config.sinkhorn.terminal_weight),
        **values,
    }


def _append_training_history(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=TRAINING_HISTORY_COLUMNS,
            extrasaction="ignore",
        )
        if not exists:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in TRAINING_HISTORY_COLUMNS})


def _write_training_history(path, steering, steps_per_epoch):
    history = steering.history
    count = len(history.get("loss", ()))
    required = (
        "action",
        "terminal_penalty",
        "momentum_penalty",
        "terminal_sinkhorn",
        "momentum_continuity",
        "momentum_weight",
        "kinetic_integral",
        "potential_integral",
        "grad_norm",
        "potential_scale",
        "potential_linear_scale",
        "potential_internal_scale",
        "potential_interaction_scale",
        "dynamics_scale",
    )
    lengths = {name: len(history.get(name, ())) for name in required}
    if any(length != count for length in lengths.values()):
        raise ValueError(
            "checkpoint training history has inconsistent lengths; "
            f"loss={count}, components={lengths}"
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRAINING_HISTORY_COLUMNS)
        writer.writeheader()
        for index in range(count):
            values = {
                name: series[index]
                for name, series in history.items()
                if index < len(series)
            }
            writer.writerow(
                {
                    name: value
                    for name, value in _training_history_row(
                        steering,
                        values,
                        epoch=index // steps_per_epoch + 1,
                        batch_index=index % steps_per_epoch + 1,
                        global_step=index + 1,
                    ).items()
                    if name in TRAINING_HISTORY_COLUMNS
                }
            )


def _normalize_component_scale_history(history, count):
    fallback = list(history.get("potential_scale", ()))
    for name in (
        "potential_linear_scale",
        "potential_internal_scale",
        "potential_interaction_scale",
    ):
        values = list(history.get(name, ()))
        if len(values) > count:
            raise ValueError(
                f"checkpoint training history {name} has {len(values)} values "
                f"for {count} completed steps"
            )
        if len(values) < count:
            missing = count - len(values)
            values = fallback[:missing] + values
        history[name] = values


def _save_training_loss_plot(history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, _ = plot_training_loss(history)
    figure.savefig(path, dpi=PUBLICATION_DPI, bbox_inches="tight")
    plt.close(figure)
    return path


def _prepare_training_state(
    steering,
    config,
    checkpoint_config,
    output_dir,
    total_steps,
    steps_per_epoch,
):
    optimizer = _optimizer(steering.model, config.optimizer, total_steps)
    resume_path = _config_get(checkpoint_config, "resume_path")
    if not resume_path:
        data = build_data_split(steering, config)
        epoch = 1
        batch_index = 0
        global_step = 0
        source_permutation = None
        target_permutation = None
        epoch_rows = []
    else:
        state = load_training_checkpoint(
            steering,
            optimizer,
            resume_path,
            steps_per_epoch=steps_per_epoch,
        )
        data = _load_data_split(_checkpoint_run_dir(resume_path))
        expected_train_count = _split_count(config)
        metadata = state["data_split"]
        for name, expected in (
            ("total_data", int(config.total_data)),
            ("train_count", expected_train_count),
            ("batch_size", int(config.batch_size)),
        ):
            if name in metadata and int(metadata[name]) != expected:
                raise ValueError(
                    f"training checkpoint {name}={metadata[name]} is incompatible "
                    f"with configured value {expected}"
                )
        epoch = state["epoch"]
        batch_index = state["batch_index"]
        global_step = state["global_step"]
        source_permutation = state["source_permutation"]
        target_permutation = state["target_permutation"]
        epoch_rows = state["epoch_rows"]
    if global_step > total_steps:
        raise ValueError(
            f"training checkpoint global_step={global_step} exceeds "
            f"configured total_steps={total_steps}"
        )
    if batch_index < 0 or batch_index > steps_per_epoch:
        raise ValueError(f"invalid checkpoint batch_index={batch_index}")
    if output_dir is not None:
        _save_data_split(output_dir, data)
    return (
        optimizer,
        data,
        epoch,
        batch_index,
        global_step,
        source_permutation,
        target_permutation,
        epoch_rows,
    )


def _metric_row(
    steering,
    data,
    evaluation_samples,
    epoch,
    global_step,
    total_steps,
    steps_per_epoch,
    train_rows,
    potential_scale,
    dynamics_scale,
    momentum_weight,
):
    eval_source, eval_target = _evaluation_subset(data, evaluation_samples)
    evaluation = _evaluate_fixed(
        steering,
        eval_source,
        eval_target,
        potential_scale,
        dynamics_scale,
        momentum_weight,
    )
    return {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "total_steps": int(total_steps),
        "steps_per_epoch": int(steps_per_epoch),
        **{
            key: value
            for key, value in evaluation.items()
            if key not in {"trajectory", "target_samples"}
        },
        **_average_epoch_metrics(train_rows),
        "dropped_train_samples": int(
            data.train_source.shape[0] % steering.train_config.batch_size
        ),
    }, evaluation


def fit(
    steering,
    *,
    output_dir=None,
    evaluation_config=None,
    checkpoint_config=None,
):
    config = steering.train_config
    output_dir = Path(output_dir) if output_dir is not None else None
    steps_per_epoch = _training_batches(config)
    if steps_per_epoch <= 0:
        raise ValueError("training split does not contain any full batches")
    total_steps = int(config.epochs * steps_per_epoch)
    (
        optimizer,
        data,
        epoch,
        batch_index,
        global_step,
        source_permutation,
        target_permutation,
        epoch_rows,
    ) = _prepare_training_state(
        steering,
        config,
        checkpoint_config,
        output_dir,
        total_steps,
        steps_per_epoch,
    )
    if len(steering.history.get("loss", ())) != global_step:
        raise ValueError(
            "checkpoint training history length does not match global_step: "
            f"{len(steering.history.get('loss', ()))} != {global_step}"
        )
    _normalize_component_scale_history(steering.history, global_step)
    if output_dir is not None:
        _write_training_history(
            output_dir / "training_history.csv",
            steering,
            steps_per_epoch,
        )
        if global_step >= total_steps and global_step:
            _save_training_loss_plot(
                steering.history,
                output_dir / "figures" / "training_loss.png",
            )
    if global_step >= total_steps:
        return steering.history

    metrics_every = int(_config_get(evaluation_config, "metrics_every", 25))
    plot_every = int(_config_get(evaluation_config, "plot_every", 100))
    evaluation_samples = int(
        _config_get(evaluation_config, "n_samples", data.test_source.shape[0])
    )
    checkpoint_every = int(_config_get(checkpoint_config, "save_every", 0))
    if metrics_every <= 0:
        raise ValueError("metrics_every must be positive")
    if plot_every <= 0:
        raise ValueError("plot_every must be positive")
    if evaluation_samples <= 0:
        raise ValueError("evaluation n_samples must be positive")
    if checkpoint_every < 0:
        raise ValueError("checkpoint save_every cannot be negative")

    potential_schedule, dynamics_schedule, momentum_schedule = _continuation_schedules(
        config, total_steps
    )
    progress = tqdm(
        total=total_steps,
        initial=global_step,
        desc=f"{steering.solver.name} epoch training",
    )
    while global_step < total_steps:
        if source_permutation is None or target_permutation is None:
            steering.key, key_source_perm, key_target_perm = random.split(
                steering.key, 3
            )
            source_permutation = _batch_indices(
                key_source_perm, data.train_source.shape[0]
            )
            target_permutation = _batch_indices(
                key_target_perm, data.train_target.shape[0]
            )
        source = data.train_source[source_permutation]
        target = data.train_target[target_permutation]
        batches = list(_iter_batches(source, target, config.batch_size))

        while batch_index < steps_per_epoch and global_step < total_steps:
            batch_source, batch_target = batches[batch_index]
            potential_scale = potential_schedule(global_step)
            dynamics_scale = dynamics_schedule(global_step)
            momentum_weight = momentum_schedule(global_step)
            outputs = action_sinkhorn_step(
                steering.model,
                optimizer,
                batch_source,
                batch_target,
                config.sinkhorn.terminal_weight,
                momentum_weight,
                potential_scale,
                dynamics_scale,
                steering=steering,
                n_sub_steps=config.solver.n_sub_steps,
            )
            values = _train_metric_values(
                outputs, potential_scale, dynamics_scale, momentum_weight
            )
            # _finite_values(global_step, values)
            for name, value in values.items():
                if name in steering.history:
                    steering.history[name].append(value)
            epoch_rows.append(values)
            batch_index += 1
            global_step += 1
            progress.update(1)
            if output_dir is not None:
                _append_training_history(
                    output_dir / "training_history.csv",
                    _training_history_row(
                        steering,
                        values,
                        epoch=epoch,
                        batch_index=batch_index,
                        global_step=global_step,
                    ),
                )

            if (
                output_dir is not None
                and checkpoint_every
                and global_step % checkpoint_every == 0
            ):
                save_training_checkpoint(
                    steering,
                    optimizer,
                    output_dir / "checkpoints" / f"step_{global_step:06d}",
                    epoch=epoch,
                    batch_index=batch_index,
                    global_step=global_step,
                    total_steps=total_steps,
                    steps_per_epoch=steps_per_epoch,
                    data_metadata=data.metadata,
                    epoch_rows=epoch_rows,
                    source_permutation=source_permutation,
                    target_permutation=target_permutation,
                )

            if (
                output_dir is not None
                and (global_step % metrics_every == 0 or global_step == total_steps)
            ):
                row, _ = _metric_row(
                    steering,
                    data,
                    evaluation_samples,
                    epoch,
                    global_step,
                    total_steps,
                    steps_per_epoch,
                    epoch_rows,
                    potential_scale,
                    dynamics_scale,
                    momentum_weight,
                )
                _append_metrics(output_dir / "metrics.csv", row)
                progress.set_postfix(
                    epoch=epoch,
                    global_step=global_step,
                    loss=row["loss"],
                    sinkhorn=row["terminal_sinkhorn"],
                )

        if batch_index != steps_per_epoch:
            raise ValueError("epoch ended without completing all full batches")

        potential_scale = potential_schedule(max(0, global_step - 1))
        dynamics_scale = dynamics_schedule(max(0, global_step - 1))
        momentum_weight = momentum_schedule(max(0, global_step - 1))
        should_plot = epoch % plot_every == 0
        if output_dir is not None and should_plot:
            _, evaluation = _metric_row(
                steering,
                data,
                evaluation_samples,
                epoch,
                global_step,
                total_steps,
                steps_per_epoch,
                epoch_rows,
                potential_scale,
                dynamics_scale,
                momentum_weight,
            )
            tag = f"epoch_{epoch:04d}"
            save_evaluation_plots(
                evaluation["trajectory"],
                evaluation["target_samples"],
                potential=steering.potential,
                projection=steering.projection,
                figures_dir=output_dir / "figures" / tag,
                tag=tag,
            )

        if output_dir is not None and (should_plot or global_step == total_steps):
            _save_training_loss_plot(
                steering.history,
                output_dir / "figures" / "training_loss.png",
            )

        if output_dir is not None and global_step == total_steps:
            save_training_checkpoint(
                steering,
                optimizer,
                output_dir / "checkpoints" / f"step_{global_step:06d}",
                epoch=epoch,
                batch_index=batch_index,
                global_step=global_step,
                total_steps=total_steps,
                steps_per_epoch=steps_per_epoch,
                data_metadata=data.metadata,
                epoch_rows=epoch_rows,
                source_permutation=source_permutation,
                target_permutation=target_permutation,
            )

        if global_step < total_steps:
            epoch += 1
            batch_index = 0
            source_permutation = None
            target_permutation = None
            epoch_rows = []

    progress.close()
    return steering.history
