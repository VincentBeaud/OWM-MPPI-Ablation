# Direct MPPI for ISS Docking

This repository contains a receding-horizon MPPI controller that plans with
the direct JAX dynamics in
[`outofthisworldmodel-envs`](https://github.com/sisl/outofthisworldmodel-envs).
The environment implementation is a separate repository and is not included
here.

## Reproducible OWM environment

The frozen controller depends on reward APIs and configuration fields added
to the OWM environment. This repository includes the focused patch
[`patches/owm-envs-78696ac-mppi.patch`](patches/owm-envs-78696ac-mppi.patch),
based on OWM commit `78696accd8eebdc0319e616dcc1e72308cd3bb48`. Apply it to that
exact revision before syncing dependencies. An unpatched checkout at that
revision cannot import the MPPI planner or load the frozen reward config.

The MPPI source is not packaged separately: `scripts/02_mppi.py` adds the
local `src/` directory and the OWM source to its import path. Run it from the
MPPI repository root with `uv --project` pointing at the OWM checkout; there
is no separate `pip install` step for MPPI.

The patch does not include OWM's large rendering assets. They are tracked by
the OWM repository with Git LFS; install Git LFS and fetch them as described
below. The patch's upstream OWM changes are MIT-licensed; see
[`patches/OWM-ENV-MIT-LICENSE.txt`](patches/OWM-ENV-MIT-LICENSE.txt).

## What this implementation is—and is not

`DirectMPPI` uses the real JAX dynamics from the `ISS-Docking-v1` free-flyer
environment, scores candidates with the environment reward, and updates the
nominal sequence with a softmax-weighted action average. It does **not** use a
trained OWM model.

The paper reports 50 evaluation rollouts per port across five training ports
and three held-out ports (400 rollouts total), under cooperative sensor noise.
Its MPPI uses a learned world model and the `iss-numerical` environment; it
reports a 64-step horizon, 128 candidates, temperature 0.3, and 8-step
execution chunks. This project is a direct-dynamics baseline, not an exact
reproduction. Its current frozen candidate uses the paper's 64-step horizon,
128 candidates, temperature 0.3, and 8-step execution chunks, but tuned
reward/noise settings and direct simulator rollouts.

The paper's evaluation text also gives two position-only thresholds: 0.5 m in
Section 4.4 and 1 m in the Figure 8 caption. A careful comparison should report
both, along with a tolerance sweep and collision rates. Its full contact
conditions additionally require speed below 0.5 m/s, attitude error below
5 degrees, and body rate below 0.5 degrees/s at closest approach, with any
station collision counted as failure. The current CLI runs one episode at a
time and records states at replans, not every simulation step; a batch
evaluator and per-step metrics are needed before the 50-per-port study can be
run and scored consistently.

## WSL2 setup

1. In Windows PowerShell, install or update WSL2 with Ubuntu:

   ```powershell
   wsl --install -d Ubuntu-24.04
   wsl --update
   ```

   Install a current NVIDIA Windows driver that supports CUDA in WSL. Do not
   install a Linux NVIDIA display driver inside WSL.

2. In the Ubuntu terminal, install Git, Git LFS, and `uv`:

   ```bash
   sudo apt update
   sudo apt install -y git git-lfs curl
   git lfs install
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source "$HOME/.local/bin/env"
   ```

3. Clone the two repositories as sibling directories. Replace the MPPI URL
   with the URL created when this repository is published:

   ```bash
   mkdir -p ~/work
   cd ~/work
   git clone https://github.com/sisl/outofthisworldmodel-envs.git
   git clone <MPPI_REPOSITORY_URL> OWM-MPPI-Ablation
   git -C outofthisworldmodel-envs checkout --detach \
     78696accd8eebdc0319e616dcc1e72308cd3bb48
   git -C outofthisworldmodel-envs lfs pull
   git -C outofthisworldmodel-envs apply \
     ../OWM-MPPI-Ablation/patches/owm-envs-78696ac-mppi.patch
   ```

   The MPPI launcher finds the sibling environment automatically. If you put
   it elsewhere, set `OWM_ENVS_SRC` to the environment's `src` directory and
   point each `uv --project` command at that environment checkout.

4. Install dependencies from the patched environment repository's lockfile:

   ```bash
   cd ~/work/outofthisworldmodel-envs
   uv sync --python 3.14.4 --frozen
   ```

   The pinned development run used Python 3.14.4 and the CUDA 12 JAX extra.
   Keep the patched `pyproject.toml` and `uv.lock` together for matching
   dependencies. For CPU-only JAX, omit the CUDA packages:

   ```bash
   uv sync --python 3.14.4 --frozen \
     --no-install-package jax-cuda12-plugin \
     --no-install-package jax-cuda12-pjrt
   ```

5. Verify the device from the MPPI checkout:

   ```bash
   cd ~/work/OWM-MPPI-Ablation
   nvidia-smi
   XLA_PYTHON_CLIENT_PREALLOCATE=false \
     uv run --project ../outofthisworldmodel-envs python -c \
     "import jax; print(jax.devices())"
   ```

   A working WSL GPU setup lists a CUDA device. CPU-only setup should list a
   CPU device. The first JAX planning call compiles the rollout functions and
   can take longer than subsequent calls.

## Run a short check

From `~/work/OWM-MPPI-Ablation`, use 200 steps to check that the environment,
planner, and selected device initialize and run:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run --project ../outofthisworldmodel-envs python scripts/02_mppi.py \
  --run-config experiments/direct-mppi-freeze-2026-12-13/config/run.toml \
  --seed 0 \
  --steps 200 \
  --target-port harmony_forward_pma2 \
  --gpu-index 0 \
  --experiment-name setup-check \
  --render experiments/direct-mppi-freeze-2026-12-13/results/setup-check.mp4
```

For CPU planning, set `JAX_PLATFORMS=cpu`, omit `--gpu-index 0`, and add
`--env-device cpu`. Without `JAX_PLATFORMS=cpu`, JAX may still choose an
available GPU by default. MPPI planning runs on the GPU when `--gpu-index` is
set; the default `--env-device auto` keeps the small executed environment
steps on CPU. Use `--env-device gpu` only if you also want those steps on the
GPU.

`--render PATH` writes an MP4 and a JSON sidecar beside it. The sidecar
contains the effective configuration, initial/final states, and per-replan
diagnostics. The output path must not already exist. Rendering is optional and
can be slow; GPU planning does not depend on the renderer. If `--render` is
given without a path, output goes to the `results/` directory beside the
selected experiment's `config/` directory.

For a CPU-only smoke check, or to inspect all supported arguments:

```bash
uv run --project ../outofthisworldmodel-envs python scripts/01_smoke_test.py
uv run --project ../outofthisworldmodel-envs python scripts/02_mppi.py --help
```

## Start a fresh run from a checkpoint

Use a locally saved MPPI JSON log to initialize a new run from a recorded
replan state and its target pose. Run outputs are not included in the initial
source-code publication, so this example requires a log from your own run:

```bash
uv run --project ../outofthisworldmodel-envs python scripts/02_mppi.py \
  --checkpoint-json experiments/parameter-tuning-1/results/horizon-64.json \
  --checkpoint-step 14992 \
  --steps 2000 \
  --experiment-name near-port-test \
  --gpu-index 0
```

Replan states are recorded at each `chunk` boundary. The log's final state is
also selectable by its completed-step count. This starts a **new** planner:
the selected simulator state and target pose are restored, but the prior
planner's warm-start action sequence and random-number state are not. Current
run/reward configuration values apply, and `--steps` counts new steps after the
checkpoint.

Run the focused planner tests with:

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu \
  uv run --project ../outofthisworldmodel-envs \
  python -m pytest -q
```

The full frozen-profile reproduction command is in the freeze experiment
README. Use the same MPPI commit, OWM base commit plus patch, Python version,
lockfile, config, seed, and backend. Across different GPUs or drivers, JAX
floating-point execution can still diverge; aim for the same configuration
and docking outcome rather than bit-for-bit identical trajectories.

## Configuration and results

- [`experiments/parameter-tuning-1/config/run.toml`](experiments/parameter-tuning-1/config/run.toml)
  contains the current tuned direct-MPPI settings.
- [`experiments/parameter-tuning-1/config/reward.toml`](experiments/parameter-tuning-1/config/reward.toml)
  contains the associated tuned reward profile.
- The `experiments/parameter-tuning-1/results/` directory contains local
  tuning outputs; generated run outputs are not part of the initial source
  publication.

The initial source publication excludes generated MP4 videos and JSON run
logs. MP4s are ignored by `.gitignore`; JSON sidecars are left available for
later curation. Keep large outputs in external storage or publish selected
results separately rather than adding them to the source repository.

The run profile enables a stagnation escape incentive after 200 steps without
0.25 m of range progress, and only when more than 5 m from the port. It rewards
up to 1 m of displacement in collision-free candidate rollouts; it is an
exploration nudge, not a prescribed route around station geometry.

The speed cap is higher (1.0 m/s in the active profile) beyond 162 m from the
Harmony-forward port, about twice the farthest extent of the station's
collision hull from that port. Inside that boundary, the cap follows the
distance-based braking envelope, up to 0.3 m/s, and scales with the planner's
distance-based exploration down to the 0.1 m/s contact floor. If actual speed
exceeds the active cap, action-noise exploration increases smoothly, reaching
full configured noise at twice the cap. This lets the planner search for
braking actions even when ordinary exploration has narrowed near the goal.
Inside the reward's near-position range, the run profile floors
distance-based exploration at 0.1 by default. If any sampled rollout predicts
a collision, it adds a full-noise batch before selecting the plan and logs the
predicted collision count and whether that retry occurred.

The MPPI CLI defaults to the Parameter Tuning 1 run profile. The frozen
candidate profile and its results are grouped under
[`experiments/direct-mppi-freeze-2026-12-13/`](experiments/direct-mppi-freeze-2026-12-13/).
Use `--run-config PATH` to select another TOML profile. Port choices in TOML
and `--target-port` use readable values:
`harmony_forward_pma2`, `harmony_zenith`, `harmony_nadir`, `zvezda_aft`,
`poisk_zenith`, `pirs_nadir`, `rassvet_nadir`, and `unity_nadir`. The former
environment IDs (such as `harmony_fwd_pma2`) remain accepted for compatibility.

## What changed in OWM

The patch isolates the OWM changes needed by this controller:

- `common/config.py` adds validated reward weights and shaping parameters for
  distance-ramped progress/velocity/effort, the braking-speed cap, and the
  near-position potential.
- `common/reward.py` implements those terms, exposes named reward contributions
  for MPPI diagnostics, and shares the speed-cap calculation.
- `iss/env.py` accepts validated initial-state overrides for controlled starts
  and checkpoint-based experiments. The frozen runs use sampled starts, so
  this reset extension is not required for those runs, but it supports the
  runner's other CLI features.
- `pyproject.toml` and `uv.lock` pin the development environment to the CUDA 12
  JAX stack used for these runs. Focused OWM tests accompany the patch.

The working OWM checkout also showed many line-ending-only changes; do not
copy its entire dirty worktree. The patch contains only the eight relevant
text files and excludes binary assets. The local asset files were verified
against their tracked Git LFS hashes; Git LFS fetches those exact assets for
rendered videos.

Without the patch, this pinned base lacks the `DockingRewardTerms` and
`docking_reward_terms` imports, and its reward schema lacks fields used by the
frozen TOML. That is not fine for reproducing the current planner. The
initial-state override is optional for the frozen runs, but is needed if you
use the initial-state or checkpoint CLI features.

## Replacing simulator rollouts with an OWM model

MPPI can score candidate action sequences with either the default direct
simulator dynamics or the published cooperative OWM checkpoint. The simulator
remains the live execution environment in both modes; only MPPI's candidate
rollouts switch to learned predictions. Learned state predictions use the same
docking reward and shared collision, docking, and escape checks as direct
rollouts.

Install the Quickdraw model implementation into the Python environment used
for this repository, pinned to the checkpoint's supported source revision:

```bash
uv pip install --python ../outofthisworldmodel-envs/.venv/bin/python \
  git+https://github.com/isaac-ward/quickdraw.git@67c4158c14fbc3db79dd39ff899c3d46c0cc4a45
```

The model weights and normalization statistics are not copied into this
repository. Quickdraw downloads them from Hugging Face on first use (about
182 MB) and caches them locally. The default model ID and immutable model
revision are already set; override either if needed:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run --project ../outofthisworldmodel-envs python scripts/02_mppi.py \
  --run-config experiments/direct-mppi-freeze-2026-12-13/config/run.toml \
  --rollout-model owm \
  --seed 0 \
  --steps 200 \
  --target-port harmony_forward_pma2 \
  --gpu-index 0 \
  --experiment-name owm-smoke \
  --render experiments/direct-mppi-freeze-2026-12-13/results/owm-smoke.mp4
```

The cooperative checkpoint has eight context frames and was trained with
`data.subsample = 5`. At the current 20 Hz simulator rate, OWM therefore
advances once per five simulator steps; the runner holds each selected action
for those five steps, sums the held action to match the checkpoint's training
aggregation, and renders the Dragon first-person camera to refresh its context.
The OWM cadence cannot be overridden independently of the checkpoint.
`--steps` still counts simulator steps, while the MPPI horizon, chunk,
and noise-hold settings count model steps. A video is optional, but the
renderer and its Git LFS assets are required in model mode.

For a cadence-matched direct-dynamics comparison, run the same profile with
`--simulation-steps-per-action 5` (and without `--rollout-model owm`). Direct
rollouts then integrate five simulator transitions per candidate action and
the runner executes at the same cadence. The OWM rollout scores the predicted
endpoint, scales continuous per-step reward terms by five, and counts terminal
events once because intermediate learned states are not decoded.

Every model run records its model ID, pinned revision, rollout backend, and
action cadence in the JSON sidecar. The published checkpoint was trained on
`iss-numerical`, whereas this experiment's live environment is the simpler
`ISS-Docking-v1` free-flyer. Keeping that execution environment fixed is useful
for this model-rollout ablation, but it is a dynamics-distribution mismatch;
interpret results as a transfer test, not as a same-plant comparison or an
exact reproduction of the paper's world-model planner. The checkpoint uses
both proprioception and camera imagery, so this adapter is specific to the
multimodal published checkpoint rather than a generic arbitrary-model loader.

The current profile is for tuning, not the paper evaluation. Do not launch the
400-rollout study until the evaluation runner records each episode without
rendering all videos and per-step docking/collision metrics are implemented.
The study should identify itself as a paper-protocol evaluation of
DirectMPPI, not as an exact reproduction of the paper's learned-world-model
planner.

## Before publishing

- Include the compatibility patch and its MIT notice when publishing this
  repository. Longer term, publish a compatible OWM fork/commit and pin it
  instead of relying on a patch.
- Tag the exact code snapshot used for each results batch.
- Choose and add a license for this repository.
- Review licenses and provenance for assets supplied by the separate
  environment repository; this project does not vendor those assets.
