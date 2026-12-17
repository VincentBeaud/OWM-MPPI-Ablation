# Oracle Model versus OWM: Short-Horizon MPPI for Spacecraft Docking

This COMP765 project compares model predictive path integral control (MPPI)
using either direct simulator dynamics (an **oracle**) or the pretrained
[Out-of-this-World-Model (OWM)](https://github.com/sisl/outofthisworldmodel)
to predict candidate trajectories. Both controllers execute in
`ISS-Docking-v1`, a JAX rigid-body free-flyer environment without orbital
dynamics. The paper and its sources are in [`latex/`](latex/).

## Experiments

| Experiment | Settings | Recorded docking events |
| --- | --- | --- |
| [Oracle sweep](experiments/oracle-multiport-sweep/) | 8 ports × 5 seeds; 3.2 s horizon | 34/40 |
| [Matched oracle vs. OWM](experiments/owm-vs-oracle/) | 8 ports × 2 seeds × 2 models; 3.25 s horizon | oracle 12/16; OWM 4/16 |

Both use 128 candidates and temperature 0.3. The sweep includes development
runs and is not an independent held-out evaluation. In the matched study, each
pair shares its start and target; both models use the same endpoint scoring.
The checkpoint was trained on the higher-fidelity `iss-numerical` environment,
so the learned-model experiment also involves a dynamics mismatch. The short
horizon, different simulator, and small sample mean these results are not a
direct reproduction of the original paper.

The run and reward TOMLs and recorded JSON diagnostics are under each
experiment directory. MP4 videos are ignored by Git. The paper's
`latex/summarize_experiments.py` and `latex/plot_matched_pair.py` use these
JSON files. The logs contain replanning states plus the final state, not every
simulator step; closest-logged metrics can therefore differ from exact
closest-approach metrics.

## Setup

The simulator is a separate repository. The controller needs the changes in
[`patches/owm-envs-78696ac-mppi.patch`](patches/owm-envs-78696ac-mppi.patch);
the unpatched base revision cannot load the frozen reward profiles. From a
directory containing this checkout:

```bash
git clone https://github.com/sisl/outofthisworldmodel-envs.git
git -C outofthisworldmodel-envs checkout --detach 78696accd8eebdc0319e616dcc1e72308cd3bb48
git -C outofthisworldmodel-envs lfs pull
git -C outofthisworldmodel-envs apply ../OWM-MPPI-Ablation/patches/owm-envs-78696ac-mppi.patch
cd OWM-MPPI-Ablation
uv sync --project ../outofthisworldmodel-envs --python 3.14.4 --frozen
```

These commands assume this checkout is named `OWM-MPPI-Ablation`; adjust the
paths if it is named differently. Install [uv](https://docs.astral.sh/uv/)
and Git LFS first. Rendering and OWM planning require the simulator's Git LFS
assets. The compatibility patch contains upstream MIT-licensed changes; see
its [license notice](patches/OWM-ENV-MIT-LICENSE.txt).

The patched lockfile uses CUDA 12 JAX packages. A supported NVIDIA driver and
CUDA-capable JAX installation are required for GPU runs. Under WSL, use the
Windows NVIDIA driver rather than installing a Linux display driver in WSL.
For CPU-only JAX, add `--no-install-package jax-cuda12-plugin
--no-install-package jax-cuda12-pjrt` to `uv sync`.

The multimodal OWM adapter additionally needs Quickdraw. The matched runs used
a separate Python 3.13 environment for both arms:

```bash
UV_PROJECT_ENVIRONMENT="$HOME/.local/share/owm-mppi-comparison-py313" \
  uv sync --project ../outofthisworldmodel-envs --python 3.13.18 --frozen
uv pip install --python "$HOME/.local/share/owm-mppi-comparison-py313/bin/python" \
  git+https://github.com/isaac-ward/quickdraw.git@67c4158c14fbc3db79dd39ff899c3d46c0cc4a45
```

The model and normalization statistics download from Hugging Face on first
use; the runner defaults to a pinned checkpoint revision. OWM uses
camera frames even when no video is saved. Avoid re-syncing this environment
after installing Quickdraw, as doing so can remove its dependencies.

## Run

From the project root, a short oracle sweep check on GPU:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run --project ../outofthisworldmodel-envs python scripts/02_mppi.py \
  --run-config experiments/oracle-multiport-sweep/config/run.toml \
  --seed 0 --target-port harmony_forward_pma2 --steps 24 --gpu-index 0 \
  --json-output runs/sweep-check.json
```

For the matched experiment, use the Python 3.13 environment above and choose
`simulator` or `owm`:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
"$HOME/.local/share/owm-mppi-comparison-py313/bin/python" scripts/02_mppi.py \
  --run-config experiments/owm-vs-oracle/config/run.toml \
  --seed 10 --target-port harmony_forward_pma2 --steps 30 --gpu-index 0 \
  --rollout-model owm --json-output runs/owm-check.json
```

Use unique output paths: the runner refuses to overwrite results. Replace
`--json-output` with `--render PATH.mp4` to record a video and JSON sidecar.
Use `--video-fps 3` to reduce video frames. **For OWM, enabling video also
generates a model reconstruction and changes the random samples used by
subsequent planning calls.** The archived matched runs used `--render` and
`--video-fps 3`; use those options when comparing trajectories with them.
Set `JAX_PLATFORMS=cpu`, omit
`--gpu-index`, and use `--env-device cpu` for CPU execution. With GPU
planning, `--env-device auto` normally executes the live simulator on CPU.
The first JAX planning call includes compilation.

The sweep profile is the CLI default. See `scripts/02_mppi.py --help` for
options, including checkpoint-based starts. A checkpoint starts a fresh
planner from a saved state, not its previous random state or warm-start plan.
The matched profile holds each model action for five simulator steps; its
horizon and chunk are measured in model steps while `--steps` counts simulator
steps.

## Validation and paper

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu \
  uv run --project ../outofthisworldmodel-envs python -m pytest -q
python latex/summarize_experiments.py
MPLBACKEND=Agg "$HOME/.local/share/owm-mppi-comparison-py313/bin/python" latex/plot_matched_pair.py
cd latex && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The plotting script requires NumPy and Matplotlib. The experiment JSON files
must be present for the two analysis scripts. Different hardware, drivers,
dependencies or simulator changes can produce different floating-point
trajectories even with the same seed; recorded starts and early replanning
states are useful sanity checks, not a guarantee of matching complete runs.
