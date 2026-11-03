# AGENTS.md

## Purpose

This repository implements neural multiple-shooting Lagrangian optimal
transport for nonlinear density steering. The source notebooks used during the
migration are historical references only; code in `src/NMS` is authoritative.

## Mathematical contract

The controlled dynamics use drift `f(t, x)`, control matrix `G(t, x)`, and a
positive-definite control metric `R(t, x)`. The Hamiltonian rollout evolves
positions and momenta and trains an independent momentum MLP at every shooting
interval. The objective is kinetic action minus potential action, plus terminal
Sinkhorn and momentum-boundary penalties.

Linear potentials act on each state, internal potentials use the empirical
density, and interaction potentials couple the particle ensemble. Any change to
a potential must update both its value and variational gradient.

## Ownership

- `SteeringFunctions/`: public steering and physics abstractions.
- `ODEs_solver/`: integrators only; no training or plotting dependencies.
- `models/`: all-trainable neural shooting variables. Do not add parameter tags.
- `training/`: losses, OT helpers, optimizers, and loops.
- `evaluation/`: metrics, diagnostics, and side-effect-free plotting.
- `problems/`: YAML-to-object construction and problem-specific diagnostics.
- `configs/train.yaml`: complete training schema and defaults.
- `configs/problems/`: physical problem and model definitions.

## Invariants

- Never import from the parent repository or dynamically load notebook cells.
- euler is the universal default. Leapfrog must reject nonseparable dynamics.
- Random ensemble potentials receive explicit keys and remain reproducible.
- Public sampling functions return `(batch, dim)` arrays.
- Plotting returns figure/axes and does not call `show()` or save implicitly.
- Checkpoint loads validate dimensions, horizon, solver, and model structure.

## Validation

Run `ruff check src tests` and `pytest`. Tests are CPU-scale unit/import tests;
full training and notebook execution are not required in CI. All example
notebooks must remain valid JSON with empty outputs and execution counts.
