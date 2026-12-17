# OWM versus oracle: eight-port random-spawn study

This study compares simulator and pretrained OWM rollouts using the same MPPI
settings while both controllers execute in the same live `ISS-Docking-v1`
simulator.

- **16 pairs / 32 episodes:** two seeds per port. Harmony Forward uses 10–11,
  Harmony Zenith 12–13, Harmony Nadir 14–15, Zvezda Aft 16–17, Poisk Zenith
  18–19, Pirs Nadir 20–21, Rassvet Nadir 22–23 and Unity Nadir 24–25.
- Every seed is a fresh normal reset at rest, with a uniformly sampled
  direction and radius of 100–225 m from the station origin. Both arms use the
  same seed and port; the launcher checks their saved initial states and goals.
- Both arms use 128 candidates, temperature 0.3, a 13-action horizon, chunk 2,
  noise hold 2, and five 0.05-second simulator steps per model action. Thus the
  horizon is 3.25 s and replanning occurs every 0.5 s. Each run has the same
  20,000-step / 1,000-simulated-second limit.
- Both models use matched endpoint scoring: instantaneous reward terms are
  scaled by five, progress is counted once, and terminal events are counted
  once. Events between endpoints can be missed during planning; the live
  environment still checks every step. Collision retries can add candidates.
- Simulator-view videos are recorded at 3 fps. OWM runs also save their
  predicted camera reconstruction at its native 4 fps. Both show the actual
  recorded runs; no previous JSON or replay is reused.

The OWM begins with one observation and fills its context; its checkpoint was
trained on `iss-numerical`, so this is a transfer test. Two starts per port do
not support reliable per-port success rates. The historical 3.2-second
simulator baseline uses finer actions and different scoring, so it is not the
matched oracle for this experiment.

## Run

Use the patched environment, camera assets and pinned Quickdraw installation
described in the project README:

```bash
bash experiments/owm-vs-oracle/run_comparison.sh
```

Set `OWM_MPPI_PYTHON` to select another Python interpreter. The launcher
refuses to overwrite any existing outputs and stops on errors. Each episode
produces an MP4 and JSON in `results/`; OWM additionally produces an
`-owm-reconstruction.mp4`. The JSON records outcome, initial/final states,
planner diagnostics, model revision, video frame rate and runner wall time.
Videos increase runtime, so the total wall time is uncertain. Prior interrupted
runs in other experiment folders are preserved but not part of this restart.
