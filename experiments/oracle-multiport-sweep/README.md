# Direct Simulator MPPI: 3.2-Second Multi-Port Sweep

This experiment snapshots the direct-dynamics MPPI configuration used for the
paper's multi-port sweep.

## Frozen settings

- 64-step horizon, 128 candidates, temperature 0.3, chunk 8.
- Force/torque noise standard deviations: 800 N / 1000 N·m.
- Stagnation escape enabled after 200 steps without 0.25 m of progress.
- Approach speed cap: 0.3 m/s, scaling with exploration noise to the 0.1 m/s
  contact floor; far-field cap: 1.0 m/s beyond 162 m.
- Docking gates and reward terms are recorded in each JSON sidecar.

## Results

Across the 40 recorded port/seed combinations, 34 docked and six reached the
20,000-step limit without docking. These include the earlier Harmony Forward
seed-0 and seed-3 runs; this is a descriptive result, not an independent
held-out estimate.

The table preserves the local run outcomes. JSON diagnostics are in `results/`;
videos are ignored by Git.
Historical paths recorded inside older JSON logs retain the previous directory
name; they identify the original run environment and may no longer resolve.

| Port | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | --- | --- | --- | --- |
| Harmony Forward PMA-2 | 17,923 docked | 9,944 docked | 11,625 docked | 13,934 docked | 19,104 docked |
| Harmony Zenith | 20,000 limit | 10,522 docked | 11,254 docked | 14,331 docked | 20,000 limit |
| Harmony Nadir | 13,936 docked | 10,604 docked | 20,000 limit | 15,887 docked | 11,744 docked |
| Zvezda Aft | 10,625 docked | 20,000 limit | 12,696 docked | 17,039 docked | 7,773 docked |
| Poisk Zenith | 12,952 docked | 15,150 docked | 11,535 docked | 14,512 docked | 11,152 docked |
| Pirs Nadir | 11,552 docked | 13,696 docked | 14,432 docked | 20,000 limit | 8,880 docked |
| Rassvet Nadir | 12,668 docked | 12,120 docked | 14,068 docked | 16,888 docked | 9,624 docked |
| Unity Nadir | 13,338 docked | 12,784 docked | 20,000 limit | 17,448 docked | 11,693 docked |

This is an initial cross-port check, not a statistically sufficient
evaluation. Keep this config snapshot unchanged; use a new experiment
directory for parameter changes.

## Reproducing the Harmony Forward seed-0 baseline

This replays the original seed and profile to check the setup. It takes a full
episode; use a new output name because the archived original is preserved.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run --project ../outofthisworldmodel-envs python scripts/02_mppi.py \
  --run-config experiments/oracle-multiport-sweep/config/run.toml \
  --seed 0 \
  --target-port harmony_forward_pma2 \
  --experiment-name reproduce-harmony-forward-pma2-seed-0 \
  --render experiments/oracle-multiport-sweep/results/reproduce-harmony-forward-pma2-seed-0.mp4 \
  --gpu-index 0
```

Use the same Python/JAX lock, OWM patch, and hardware backend for the closest
comparison. Different GPUs or drivers can change floating-point trajectories.

## Running another frozen-profile episode

From `OWM-MPPI-Ablation/`, choose a unique seed and output name:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run --project ../outofthisworldmodel-envs python scripts/02_mppi.py \
  --run-config experiments/oracle-multiport-sweep/config/run.toml \
  --seed 4 \
  --target-port harmony_forward_pma2 \
  --experiment-name harmony-forward-pma2-seed-4 \
  --render experiments/oracle-multiport-sweep/results/harmony-forward-pma2-seed-4.mp4 \
  --gpu-index 0
```

Port choices are documented in the project README. Older environment port IDs
are still accepted.

## Reproducibility note

The environment used for these runs is based on OWM environment commit
`78696accd8eebdc0319e616dcc1e72308cd3bb48`, with local changes required by
this planner. Recreate it on another machine by checking out that exact commit
and applying the compatibility patch documented in the project README; the
unpatched public environment branch is not a drop-in substitute.

This experiment uses direct simulator rollouts; the learned-model comparison
is documented in the neighboring `owm-vs-oracle` experiment.
