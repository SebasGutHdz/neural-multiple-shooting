

# Neural Multiple Shooting

**Optimal transport of particle clouds under nonlinear dynamics, obstacles, and interactions.**

[![CI](https://github.com/SebasGutHdz/neural-multiple-shooting/actions/workflows/ci.yml/badge.svg)](https://github.com/SebasGutHdz/neural-multiple-shooting/actions/workflows/ci.yml)
![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-3776AB)
![JAX · Flax NNX](https://img.shields.io/badge/JAX-Flax%20NNX-0A84FF)
[![License: MIT](https://img.shields.io/badge/license-MIT-8E8E93)](LICENSE)

<div align="center">

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset=".github/assets/two_unicycle_static.svg">
  <img src=".github/assets/two_unicycle.svg" width="100%" alt="Two populations of unicycle robots take turns through the gap between two obstacles and stretch along their direction of travel">
</picture>

<sub>Two populations of unicycle robots cross the gap between two obstacles. They repel each other, so they take turns: blue first, then orange.<br>
An entropy term stretches each population along its direction of travel.<br>
Each dot on the bar is a shooting time, where the momentum is recomputed from the robots' current positions.</sub>

</div>

## How it works

Give `NMS` samples from a start distribution and a target distribution. It learns how every
particle should move, under the system's own dynamics $\dot x = f(t,x) + G(t,x)\,u$, so that the
whole cloud reaches the target along a path of least action.

1. **Split time into $K$ shooting intervals.** One small neural network per interval predicts
   each particle's momentum from its position at the start of that interval.
2. **Follow the physics inside each interval.** Positions and momenta are integrated with the
   Hamiltonian equations of the controlled system, with control $u = R^{-1}G^\top p$.
3. **Train the $K$ networks together** on a single objective:

$$
\underbrace{\int_0^1 \mathbb{E}\Big[\tfrac12\, p_t^\top G R^{-1} G^\top p_t \;-\; V(x_t)\Big]\,dt}_{\text{action}}
\;+\; \lambda_T\, \underbrace{S_\varepsilon\big(x_1,\ y\big)}_{\text{reach the target}}
\;+\; \lambda_p\, \underbrace{\tfrac12\,\mathbb{E}\,\big\lVert p_{t_k}^{-} - p_{t_k}^{+}\big\rVert^2}_{\text{continuous momentum}}
$$

$S_\varepsilon$ is a debiased Sinkhorn divergence between the final particles and the target
samples. The potential $V$ can act on each particle (obstacles, external fields), through the
density (congestion, entropy), or between pairs of particles (repulsion).

## Examples

<table>
  <tr>
    <td width="50%">
      <picture>
        <source media="(prefers-reduced-motion: reduce)" srcset=".github/assets/unicycle_static.svg">
        <img src=".github/assets/unicycle.svg" width="100%" alt="Unicycles steered from one cluster to two targets with different headings">
      </picture>
    </td>
    <td width="50%">
      <picture>
        <source media="(prefers-reduced-motion: reduce)" srcset=".github/assets/coulomb_static.svg">
        <img src=".github/assets/coulomb.svg" width="100%" alt="Six charged bodies move from a large hexagon to a smaller, rotated one">
      </picture>
    </td>
  </tr>
  <tr>
    <td><b>Unicycle</b>: state (x, y, heading), two controls. One cluster splits toward two targets that face different directions. <code>unicycle</code></td>
    <td><b>Coulomb</b>: six charged bodies move from a large hexagon to a smaller one, rotated by 60°. The charges interact, so all twelve coordinates are transported together. <code>coulomb_roots</code></td>
  </tr>
  <tr>
    <td colspan="2">
      <picture>
        <source media="(prefers-reduced-motion: reduce)" srcset=".github/assets/vneck_static.svg">
        <img src=".github/assets/vneck.svg" width="100%" alt="A crowd squeezes through the gap between two walls">
      </picture>
    </td>
  </tr>
  <tr>
    <td colspan="2"><b>V-neck</b>: a crowd squeezes through the narrow gap between two walls, and an entropy term keeps it spread out. <code>vneck_entropy</code></td>
  </tr>
</table>

Every animation is rendered from a trained model, not drawn by hand. Faint lines are particle
trajectories (for Coulomb, the mean path of each body) and gray dots are target samples.

## Quick start

```bash
git clone https://github.com/SebasGutHdz/neural-multiple-shooting.git
cd neural-multiple-shooting
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e ".[dev]"

nms-list-problems                       # available problems
nms-train problem=asinh train.epochs=10 train.total_data=128 train.batch_size=32   # smoke run
nms-train problem=stunnel_congestion    # a full run
nms-evaluate problem=stunnel_congestion \
  checkpoint_path=outputs/stunnel_congestion/<date>/<time>/checkpoints/final --animate
```

Each run gets its own directory under `outputs/` with the resolved configuration, an environment
manifest, the training history, and checkpoints. `requirements.lock` pins the full Python 3.13
reference environment; `pyproject.toml` declares the portable constraints.

## Problems

| Problem | State / control | What it shows |
|---|---|---|
| `asinh` | 1 / 1 | Nonlinear dynamics with an exact reference solution |
| `double_integrator_drag` | 4 / 2 | Acceleration control with drag |
| `unicycle` | 3 / 2 | Underactuated vehicle with heading |
| `two_unicycle` | 6 / 4 | Two interacting populations, obstacles, repulsion, and entropy |
| `gmm` | 2 / 2 | Mixture-to-mixture transport with obstacles and congestion |
| `gmm_gaussian_obstacle` | 2 / 2 | Mixture transport around Gaussian obstacles |
| `stunnel_congestion` | 2 / 2 | An S-shaped tunnel with congestion |
| `vneck_entropy` | 2 / 2 | A V-shaped neck with entropy |
| `coulomb_roots` | 12 / 12 | Six charges in the plane under a Coulomb potential |
| `fixed_center_three_body` | 4 / 4 | Gravitational potential of fixed centers |

Each problem is one YAML file in `configs/problems/`; `configs/train.yaml` holds every training
option with its default.

## Commands

| Command | Purpose |
|---|---|
| `nms-train problem=NAME [key=value ...]` | Train with Hydra overrides, e.g. `train.epochs=500` |
| `bash scripts/run_seeds.sh PROBLEM SEEDS GPUS [key=value ...]` | Several seeds, one run per GPU at a time |
| `nms-evaluate problem=NAME checkpoint_path=PATH [--animate]` | Metrics and particle snapshots, optionally a GIF |
| `evaluate-obs-avoid RUN_DIR` | Large-sample evaluation for obstacle and congestion problems |
| `evaluate-two-unicycle RUN_DIR` | Diagnostics for the two-population unicycle |
| `evaluate-consistency RUN_DIR` | How well the shooting intervals fit together |
| `nms-plot-shooting-fields RUN_DIR` | Velocity fields of the shooting networks |
| `pytest` | CPU-scale unit tests |

<details>
<summary><b>Training several seeds</b></summary>

`scripts/run_seeds.sh` runs one seed at a time on each listed GPU. Give it a problem name,
comma-separated training seeds, comma-separated GPU IDs, and any optional `nms-train`
overrides. Each run has its own output directory; the problem potential's seed stays fixed.

```bash
bash scripts/run_seeds.sh stunnel_congestion 0,1,2,3 0,1 train.epochs=500
```

</details>

<details>
<summary><b>Obstacle and congestion evaluation</b> · <code>evaluate-obs-avoid</code></summary>

Restores the resolved configuration and final checkpoint from a run directory and evaluates
10,000 particles by default, using a memory-bounded online Sinkhorn with a 2,000-iteration
ceiling. It appends the action decomposition and terminal diagnostics to `results.csv` and writes
`figures/evaluation/evaluation_snapshots.png` (every particle) and
`figures/evaluation/evaluation_transition.png` (five particle clouds and at most 100
trajectories). `--n-samples`, `--n-ode-steps`, and `--animate` change the sample count, the ODE
steps per shooting interval, or add a particle-evolution GIF.

```bash
evaluate-obs-avoid outputs/vneck_entropy/YYYY-MM-DD/HH-MM-SS-ffffff
```

</details>

<details>
<summary><b>Two-population unicycle</b> · <code>evaluate-two-unicycle</code></summary>

Pass the run directory (it holds `resolved_config.yaml` and `checkpoints/final`), not the
checkpoint. It evaluates 1,024 samples by default (`--n-samples`, `--seed`) and writes
`summary.json`, `time_resolved_diagnostics.npz`, and figures under
`figures/two_unicycle_evaluation`. Obstacles in the figures come from the run's configuration.

```bash
CUDA_VISIBLE_DEVICES=0 evaluate-two-unicycle outputs/two_unicycle/2026-09-30/12-59-37-295976 --n-samples 5000
```

</details>

<details>
<summary><b>Interval consistency</b> · <code>evaluate-consistency</code></summary>

Checks how well the shooting intervals of a trained run fit together; it never trains. In the
ordinary rollout the momentum is recomputed from the particles' current positions at every
interior shooting time. The replay keeps integrating instead, without recomputing, and reports
how far it ends up from the ordinary rollout.

- `--greedy` removes interior recomputations one at a time.
- `--sensitivity N` measures how strongly the terminal positions of N probe particles respond to
  a momentum perturbation, with and without the later recomputations.
- `--curl` measures how far each momentum network is from a gradient field.
- `--snapshots` draws ordinary and replay particles side by side; `--snapshots-only` draws just
  that figure.

Results go to `consistency/` inside the run directory as JSON and figures.

```bash
evaluate-consistency outputs/vneck_entropy/YYYY-MM-DD/HH-MM-SS-ffffff --greedy --sensitivity 16 --curl --snapshots
```

</details>

## Under the hood

| Module | Contents |
|---|---|
| `NMS.SteeringFunctions` | Controlled dynamics, potentials, and the main `NonlinearDensitySteering` interface |
| `NMS.ODEs_solver` | Euler and RK4 for general dynamics; leapfrog for separable ones |
| `NMS.models` | `SegmentedMomentumMLP`: one trainable MLP per shooting interval (`model.width`, `model.depth`) |
| `NMS.training` | Optimal-transport warm-up and action–Sinkhorn training with continuation |
| `NMS.evaluation` | Wasserstein metrics, solver and consistency diagnostics, plotting |
| `NMS.problems` | Builds the problems above from YAML |

<details>
<summary><b>Numerical notes</b></summary>

- **Integrators.** Euler is the default and supports general $f$, $G$, and $R$. Use
  `train.solver.name=rk4` when higher accuracy is needed. Leapfrog requires zero drift and a
  constant controlled metric; incompatible problems fail at construction instead of silently
  using an invalid method.
- **Warm-up.** Exact discrete optimal transport between source and target samples gives the
  initial momentum targets.
- **Terminal matching.** Training uses a dense, debiased Sinkhorn divergence. For large
  evaluations, `NMS.training.transport.sinkhorn_divergence` accepts `online_batch_size` to
  compute costs in blocks without storing the full cost matrix; pass
  `require_convergence=True` to raise an error when a solve does not converge.

</details>

## Adding a problem

Add a YAML file under `configs/problems/` that uses registered endpoint distributions,
dynamics, and potential terms, then register its name and any specialized diagnostic in
`NMS.problems.registry`. Notebooks should only load a problem and call package APIs; reusable
mathematics belongs in `src/NMS`.

The animations in this README are rendered from trained runs with
`python scripts/readme_media.py OUTPUTS_ROOT`, which writes `.github/assets/`.

## License

[MIT](LICENSE)
