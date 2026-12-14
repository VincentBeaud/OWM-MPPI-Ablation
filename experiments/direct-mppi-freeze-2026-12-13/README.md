# Direct MPPI Freeze Candidate — 2026-12-13

This experiment snapshots the current successful direct-dynamics MPPI
configuration for subsequent validation runs. Its run and reward settings are
copied from `parameter-tuning-1/config/`; only the target-port spelling uses
the new readable choice enum.

## Frozen settings

- 64-step horizon, 128 candidates, temperature 0.3, chunk 8.
- Force/torque noise standard deviations: 800 N / 1000 N·m.
- Stagnation escape enabled after 200 steps without 0.25 m of progress.
- Approach speed cap: 0.3 m/s, scaling with exploration noise to the 0.1 m/s
  contact floor; far-field cap: 1.0 m/s beyond 162 m.
- Docking gates and reward terms are recorded in each JSON sidecar.

## Results

The 15-run seed-0/1 sweep completed sequentially: 13 docked and two reached
the 20,000-step limit. “Step limit” means the run was truncated without
docking, not terminated by a collision. The two earlier Harmony forward
successes are also included below.

The table preserves the local run outcomes, but generated JSON and video
outputs are excluded from the initial source-code publication.

| Port | Seed 0 | Seed 1 | Other |
| --- | --- | --- | --- |
| Harmony Forward PMA-2 | 17,923 docked | 9,944 docked | Seed 3: 13,934 docked |
| Harmony Zenith | 20,000 step limit | 10,522 docked | — |
| Harmony Nadir | 13,936 docked | 10,604 docked | — |
| Zvezda Aft | 10,625 docked | 20,000 step limit | — |
| Poisk Zenith | 12,952 docked | 15,150 docked | — |
| Pirs Nadir | 11,552 docked | 13,696 docked | — |
| Rassvet Nadir | 12,668 docked | 12,120 docked | — |
| Unity Nadir | 13,338 docked | 12,784 docked | — |

This is an initial cross-port check, not a statistically sufficient
evaluation. Keep this config snapshot unchanged; use a new experiment
directory for parameter changes.

## Reproducing the Harmony Forward seed-0 baseline

This replays the original seed and profile to check the setup. It takes a full
episode; use a new output name because the archived original is preserved.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run --project ../outofthisworldmodel-envs python scripts/02_mppi.py \
  --run-config experiments/direct-mppi-freeze-2026-12-13/config/run.toml \
  --seed 0 \
  --target-port harmony_forward_pma2 \
  --experiment-name reproduce-harmony-forward-pma2-seed-0 \
  --render experiments/direct-mppi-freeze-2026-12-13/results/reproduce-harmony-forward-pma2-seed-0.mp4 \
  --gpu-index 0
```

Use the same Python/JAX lock, OWM patch, and hardware backend for the closest
comparison. Different GPUs or drivers can change floating-point trajectories.

## Running another frozen-profile episode

From `OWM-MPPI-Ablation/`, choose a unique seed and output name:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run --project ../outofthisworldmodel-envs python scripts/02_mppi.py \
  --run-config experiments/direct-mppi-freeze-2026-12-13/config/run.toml \
  --seed 4 \
  --target-port harmony_forward_pma2 \
  --experiment-name harmony-forward-pma2-seed-4 \
  --render experiments/direct-mppi-freeze-2026-12-13/results/harmony-forward-pma2-seed-4.mp4 \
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

This remains a direct-simulator experiment. The OWM learned-model adapter has
not been implemented or benchmarked.
