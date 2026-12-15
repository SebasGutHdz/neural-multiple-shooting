# AGENTS.md

Working notes for anyone changing this code, human or coding agent. The
[README](README.md) explains what the method does and how to run it; this file
explains how the code is organized, which conventions the math depends on, and
how to extend it without breaking things.

## Setup and validation

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.lock      # pinned Python 3.13 environment (CPU jaxlib)
python -m pip install -e ".[dev]"

ruff check src tests                             # lint, as in CI
JAX_PLATFORMS=cpu pytest                         # 117 CPU tests, about 4 minutes
```

CI (`.github/workflows/ci.yml`) runs exactly these two checks on Python 3.13. Both must pass before
a change is done. Tests are unit- and import-scale, so nothing trains to convergence.

- **GPU:** the lock file installs the CPU build of `jaxlib`. For a GPU, install the CUDA build of
  the same JAX version (see the JAX installation guide), then pick a device with
  `CUDA_VISIBLE_DEVICES`. Set `JAX_PLATFORMS=cpu` to force the CPU.
- **Smoke run for a new or changed problem:**
  `nms-train problem=NAME train.epochs=2 train.total_data=128 train.batch_size=32 warmup.steps=5`

## How a run flows

```text
nms-train problem=NAME key=value ...
  -> load_config: configs/train.yaml + configs/problems/NAME.yaml, then the overrides
  -> build_steering(config)                      NMS.problems.registry
  -> steering.warm_start()                       exact OT pairs give the initial momentum targets
  -> steering.fit(...)                           action + Sinkhorn + momentum-continuity training
  -> outputs/<experiment or problem>/<date>/<time>/
       resolved_config.yaml  environment.json  checkpoints/final/  figures/
       metrics.csv  training_history.csv  data_split.{json,npz}
```

Reloading a finished run (this is what every evaluation CLI does):

```python
from jax import random
from omegaconf import OmegaConf
from NMS.problems import build_steering

config = OmegaConf.load(run / "resolved_config.yaml")
steering = build_steering(config)
steering.load_checkpoint(run / "checkpoints" / "final")
result = steering.evaluate(1024, key=random.PRNGKey(0))
# result["trajectory"]: Trajectory(times, segment_times (K, steps + 1), positions (T, N, d), x_final, ...)
# also: target_samples, w2, action, kinetic_integral, potential_integral,
#       relative_interface_defect, boundary_momentum_jump_rms, relative_hamiltonian_drift_max,
#       and the problem's own diagnostics (e.g. vneck_margin)
```

- **Configs:** a run's `resolved_config.yaml` is what was actually trained. The YAML files in
  `configs/problems/` are reference defaults; the paper's experiments pass their settings as
  overrides, so the two can differ.
- **Old configs:** configurations from older versions may contain `model.architecture` or
  `model.train_body_during_main`. Delete those keys before calling `build_steering`.
- **Outputs:** `outputs/` is git-ignored. Never commit runs, checkpoints, or generated figures.

## Code map

| Path | Contents | Keep it that way |
|---|---|---|
| `src/NMS/SteeringFunctions/` | Dynamics (`drifts.py`, `controls.py`, `metrics.py`), potentials, endpoint geometries, and `NonlinearDensitySteering` (rollout, action, objective, checkpoints) | Public physics API |
| `src/NMS/ODEs_solver/` | `euler` (default), `rk4`, `leapfrog`; `build_solver(name)` | Integrators only: no training or plotting imports |
| `src/NMS/models/shooting.py` | `SegmentedMomentumMLP`: one independent MLP per shooting interval | Every parameter trainable; no parameter tags |
| `src/NMS/training/` | Warm-up, objectives, Sinkhorn/OT helpers (`transport.py`), training loop (`trainer.py`) | |
| `src/NMS/evaluation/` | Metrics, diagnostics, interval consistency, plotting, animation | Plotting returns `fig, axes`; never `plt.show()` or saving on its own |
| `src/NMS/problems/registry.py` | YAML to objects: samplers, dynamics, geometries, potentials, per-problem diagnostics, `PROBLEM_NAMES` | The only place names map to classes |
| `src/NMS/cli/` | Console scripts listed in `pyproject.toml` `[project.scripts]`; shared helpers in `_common.py` | Thin wrappers over library calls |
| `src/NMS/config.py` | Frozen dataclasses for every config section | Must match `configs/train.yaml` |
| `configs/train.yaml` | The complete training schema with defaults | |
| `configs/problems/*.yaml` | One file per problem: endpoints, dynamics, potential, model size | |
| `examples/*.ipynb` | Four tutorial notebooks that call the package API | Committed with empty outputs (a test enforces this) |
| `scripts/` | `run_seeds.sh` (multi-seed launcher), `readme_media.py` (README animations) | |

## Mathematical conventions

Read this before touching dynamics, potentials, or the objective. The code depends on these
conventions.

- **Shapes:**
  - States are batched as `(N, d)` and every sampler returns `(N, d)`.
  - `f(t, x)` returns `(N, d)`, `G(t, x)` returns `(N, d, m)`, and `R(t, x)` returns `(N, m, m)`,
    which must be symmetric positive definite.
  - Constructing `NonlinearDensitySteering` checks the sampler, potential, `f`, `G`, and `R`
    shapes on a small batch.
- **Control and Hamiltonian:**
  - The control is `u = R⁻¹ Gᵀ p`.
  - The Hamiltonian is `H = p·f + ½ pᵀ G R⁻¹ Gᵀ p + V(x)`.
  - The rollout integrates `ẋ = ∂H/∂p` and `ṗ = −∂H/∂x`, so the potential force is `−∇V`.
- **Objective:**
  - The objective is `∫ (kinetic − V) dt + λ_T · Sinkhorn(x₁, target) + λ_mom · ½ E‖p⁻ − p⁺‖²`.
  - The last term penalizes the momentum jump at each interior shooting time, where the next
    network recomputes the momentum from the current positions.
  - `relative_interface_defect` reports that jump relative to the momentum size.
- **Potential sign:**
  - A running cost `U` enters as `V = −U`, so a cost has a **negative** coefficient in YAML.
    Examples: `stunnel` −30, `vneck` −300, congestion, entropy, and repulsion.
  - A positive coefficient makes a term repel along the Hamiltonian flow but rewards it in the
    action.
  - The Gaussian-obstacle problems (`gmm`, `gmm_gaussian_obstacle`) use +500 on purpose: with the
    cost sign, their training diverged. Think through the sign before you flip one.
- **Three kinds of potential terms:**

  | Kind | Registry | Signature | Meaning |
  |---|---|---|---|
  | linear | `LINEAR_POTENTIALS` in `linear_potentials.py` | `V(x) -> (N,)`, `grad(x) -> (N, d)` | Acts on each particle (obstacles, fields, Coulomb on a joint configuration) |
  | internal | `INTERNAL_POTENTIALS` in `internal_potentials.py` | `V(x, *, key)`, `grad(x, *, key)` | Depends on the empirical density (entropy via KDE) |
  | interaction | `INTERACTION_POTENTIALS` in `interaction_potentials.py` | `V(x, *, key)`, `grad(x, *, key)` | Couples particles of the ensemble (congestion, repulsion) |

  - The value enters the action and `grad` enters the flow, so the two must agree. If you change
    one, change the other.
  - Linear terms can subclass `DifferentiablePotential` to get `grad` by autodiff.
  - A hand-written gradient needs a test against `jax.grad` (see
    `tests/test_dynamics_and_potentials.py`).
- **Randomness:** internal and interaction terms take an explicit PRNG key. `Potential` derives
  the keys from `potential.seed`, so results are reproducible. Never use global random state.
- **Endpoint geometry:**
  - Terminal Sinkhorn costs go through `endpoint_geometry`.
  - `unicycle_s1_r2` and `two_unicycle_s1_r2` wrap headings on the circle.
  - Use the geometry instead of a raw Euclidean distance whenever a state has angles.
- **Integrators:**
  - Euler is the default and supports general `f`, `G`, `R`.
  - Leapfrog requires zero drift and a constant `G R⁻¹ Gᵀ`; it raises otherwise. Keep that check.

## Recipes

**Add a problem**
1. Copy the closest file in `configs/problems/` to `NAME.yaml`. It sets:
   - `name`, `dim`, `control_dim`, `horizon`, and `projection` (the two coordinates to plot);
   - `source` and `target` with `kind`: `gaussian`, `gmm`, `uniform_ball_mixture`, or
     `two_unicycle_product_disk`;
   - `endpoint_geometry`;
   - `model` (`num_shooting_nets`, `width`, `depth`);
   - `dynamics` (`drift`, `control`, `metric`);
   - `potential` (`seed`, `linear`, `internal`, `interaction`).
2. Add `NAME` to `PROBLEM_NAMES` in `src/NMS/problems/registry.py`. To report a problem-specific
   metric, add a branch to `_diagnostic_function`.
3. Update the problem count in `tests/test_imports_and_configs.py::test_all_problem_configs_load`,
   then do a smoke run.

**Add a potential term:** write the class, register it under a name in the matching registry
dictionary, and add value-shape, gradient-shape, and gradient-correctness tests. If it is random,
it must accept `key` and be deterministic for a fixed key.

**Add dynamics:** write the class in `drifts.py`, `controls.py`, or `metrics.py`, export it from
`SteeringFunctions/__init__.py`, and register its name in the dictionaries inside `_dynamics` in
`registry.py`.

**Add a training option:** add the key with its default to `configs/train.yaml` *and* the field to
the matching dataclass in `src/NMS/config.py`. `build_steering` passes each section as keyword
arguments: a YAML key without a dataclass field raises a `TypeError`, and a field without a YAML key
silently takes the dataclass default.

**Add a command:** put the module in `src/NMS/cli/`, reuse `_common.py` (`resolve_problem_config`,
`create_run_directory`, `write_run_metadata`), and register it in `[project.scripts]`.

## Things that fail loudly on purpose

- `load_checkpoint` compares the checkpoint's `format_version`, `dim`, `control_dim`, `horizon`,
  `solver`, `endpoint_geometry`, and model size with the current object, and raises on any
  mismatch. If you change what a checkpoint stores, bump `format_version` instead of loosening the
  check.
- The large-sample Sinkhorn evaluation (`evaluate-obs-avoid`) raises when the solver does not
  converge, so it never reports an unconverged distance.
- The package must not import from outside this repository or execute notebooks; a test checks
  this.
