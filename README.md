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
bash scripts/run_seeds.sh stunnel_congestion 0,1,2,3 0,1 train.epochs=500
nms-evaluate problem=stunnel_congestion checkpoint_path=/path/to/checkpoint
nms-evaluate problem=stunnel_congestion checkpoint_path=/path/to/checkpoint --animate
evaluate-obs-avoid outputs/vneck_entropy/YYYY-MM-DD/HH-MM-SS-ffffff
CUDA_VISIBLE_DEVICES=0 evaluate-two-unicycle \
  outputs/two_unicycle/2026-09-30/12-59-37-295976 --n-samples 5000
evaluate-consistency outputs/vneck_entropy/YYYY-MM-DD/HH-MM-SS-ffffff \
  --greedy --sensitivity 16 --curl --snapshots
pytest
```

Hydra writes each resolved configuration and environment manifest into its run
directory. Checkpoints contain parameters, architecture metadata, and training
histories. Generated runs, checkpoints, and figures are intentionally ignored
by Git.

`scripts/run_seeds.sh` runs one seed at a time on each listed GPU. Give it a
problem name, comma-separated training seeds, comma-separated GPU IDs, and any
optional `nms-train` configuration overrides. Each run has its own output
directory; the problem potential's seed remains fixed.

`nms-evaluate` saves metrics and particle snapshots by default. Add `--animate`
to also write the particle-evolution GIF.

`evaluate-two-unicycle` is the dedicated evaluator for completed two-unicycle
runs. Pass the run directory containing `resolved_config.yaml` and
`checkpoints/final`, as in the example above, rather than the checkpoint path.
It evaluates 1,024 samples by default; use `--n-samples` to change that count
and `--seed` to choose the evaluation seed. It writes `summary.json`,
`time_resolved_diagnostics.npz`, and diagnostic figures under
`figures/two_unicycle_evaluation` in the run directory.

evaluate-obs-avoid restores the resolved configuration and final checkpoint
from a completed run directory. It evaluates 10,000 particles by default with
memory-bounded online Sinkhorn with a 2,000-iteration convergence ceiling,
appends the action decomposition and terminal diagnostics to results.csv, and
writes figures/evaluation/evaluation_snapshots.png with every evaluation
particle. It also writes figures/evaluation/evaluation_transition.png with five
Autumn-colored particle clouds and at most 100 complete trajectories. Pass
--n-samples, --n-ode-steps, or --animate to override the sample count, the ODE
steps per shooting interval, or to additionally write an all-sample
particle-evolution GIF.

`evaluate-consistency` checks how well the shooting intervals of a completed run
fit together; it only evaluates the trained model. In the ordinary rollout, the
momentum is recomputed from the particles' current positions at every interior
shooting time. The replay keeps integrating instead, without recomputing, and
reports how far it ends up from the ordinary rollout. Optional diagnostics:
`--greedy` removes interior recomputations one at a time, `--sensitivity N`
measures how strongly the terminal positions of N probe particles respond to a
momentum perturbation (with and without the later recomputations), `--curl`
measures how far each momentum network is from a gradient field, and
`--snapshots` draws ordinary and replay particles side by side. Use
`--snapshots-only` for just that figure. Pass the run directory, as for
`evaluate-obs-avoid`; results go to `consistency/` inside it as JSON and figures.

## Momentum model

Each shooting interval has its own momentum MLP, configured by `model.width`
and `model.depth`.

## Package map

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
