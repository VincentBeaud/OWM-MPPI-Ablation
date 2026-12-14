# Parameter Tuning 1

This folder groups the direct-dynamics MPPI tuning profiles and run outputs.
All previous top-level `runs/` artifacts except the two successful docking
runs have been moved here. The successful runs are preserved in the separate
freeze candidate experiment. The unrelated `experiments/Prototypes1/` directory
was left in place.

## Contents

- `config/run.toml`: current MPPI tuning profile.
- `config/reward.toml`: tuned reward profile based on the paper's PPO reward.
- `results/`: local JSON and MP4 run outputs; these generated files are not
  included in the initial source-code publication.

Each JSON sidecar records the effective parameters, reward configuration,
initial/final states, and per-replan diagnostics. Older runs may have different
settings from the current TOML profiles; use the values embedded in each JSON
as the authoritative record for that run. Video and printed-output paths now
point to the archived sibling artifacts; original configuration paths and run
settings are preserved.

The current profile is a tuning configuration, not the paper's MPPI method.
See the project README for the distinction and the patch-based setup procedure
for a clean clone.
