# Neural Multiple-Shooting Density Steering

`NMS` implements neural multiple shooting for nonlinear density steering in
JAX/Flax NNX. It trains one momentum network per shooting interval, integrates
the controlled Hamiltonian equations, and minimizes the Lagrangian action plus
terminal Sinkhorn and shooting-continuity penalties.

The repository is self-contained. It does not import code or load notebooks
from its parent directory.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e ".[dev]"
```

`requirements.lock` records the complete runtime closure from the Python 3.13
reference environment. `pyproject.toml` separately declares portable runtime,
build, and development constraints.

## Commands

```bash
nms-list-problems
nms-train problem=stunnel_congestion
nms-train problem=asinh train.epochs=10 train.total_data=128 train.batch_size=32
nms-evaluate problem=stunnel_congestion checkpoint_path=/path/to/checkpoint
pytest
```

Hydra writes each resolved configuration and environment manifest into its run
directory. Checkpoints contain parameters, architecture metadata, and training
histories. Generated runs, checkpoints, and figures are intentionally ignored
by Git.

## Package map

This experimental branch also provides a shared-body, multi-head momentum model.
Select it per run while keeping the independent model as the default:

```bash
nms-train problem=asinh model.architecture=multi_head \
  model.body_width=64 model.body_depth=2 \
  model.head_width=32 model.head_depth=1 \
  model.train_body_during_main=false
```

Warmup trains the body and all heads. Main training freezes the body when
`train_body_during_main=false` and warmup completed; otherwise it trains all
model parameters. Checkpoints record the selected model structure and parameter
partition.

- `NMS.SteeringFunctions`: controlled dynamics, potentials, and the main
  `NonlinearDensitySteering` interface.
- `NMS.ODEs_solver`: general Euler and RK4, plus restricted separable leapfrog
  integration.
- `NMS.models`: the all-trainable `SegmentedMomentumMLP`.
- `NMS.training`: OT warmup and continuation action-Sinkhorn optimization.
- `NMS.evaluation`: Wasserstein, solver diagnostics, and plotting.
- `NMS.problems`: construction of the eight reference problems from YAML.

Euler is the default and supports general `f`, `G`, and `R`. Select RK4 with
`train.solver.name=rk4` when its higher accuracy is needed. Leapfrog is available
only when drift is zero and the controlled metric is constant; incompatible
problems fail during construction instead of silently using an invalid method.

Warmup uses exact discrete OT by default to form momentum targets. Main training
uses a dense, debiased Sinkhorn divergence for terminal matching. For larger
evaluations, `NMS.training.transport.sinkhorn_divergence` accepts
`online_batch_size` to compute pairwise costs in blocks without materializing
the full cost matrix. This option does not check Sinkhorn convergence.

## Adding a problem

Add a YAML file under `configs/problems`, use registered endpoint distributions,
dynamics, and potential terms, then add its name and any specialized diagnostic
to `NMS.problems.registry`. Example notebooks should only load the problem and
call package APIs; reusable mathematics belongs in `src/NMS`.
