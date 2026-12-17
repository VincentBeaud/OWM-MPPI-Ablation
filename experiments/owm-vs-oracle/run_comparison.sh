#!/usr/bin/env bash
set -euo pipefail

experiment="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$experiment/../.." && pwd)"
python="${OWM_MPPI_PYTHON:-$HOME/.local/share/owm-mppi-comparison-py313/bin/python}"
results="$experiment/results"
ports=(
  harmony_forward_pma2 harmony_zenith harmony_nadir zvezda_aft
  poisk_zenith pirs_nadir rassvet_nadir unity_nadir
)
mkdir -p "$results"
cd "$root"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export PYTHONUNBUFFERED=1

seed=10
for port in "${ports[@]}"; do
  for _ in 1 2; do
    for model in simulator owm; do
      name="$port-seed-$seed-$model"
      for path in "$results/$name.json" "$results/$name.mp4" "$results/$name-owm-reconstruction.mp4"; do
        if [[ -e "$path" ]]; then
          echo "Refusing to overwrite $path" >&2
          exit 1
        fi
      done
    done
    seed=$((seed + 1))
  done
done

seed=10
for port in "${ports[@]}"; do
  for _ in 1 2; do
    for model in simulator owm; do
      name="$port-seed-$seed-$model"
      echo "Starting port=$port seed=$seed model=$model"
      "$python" scripts/02_mppi.py \
        --run-config "$experiment/config/run.toml" \
        --target-port "$port" --seed "$seed" --rollout-model "$model" \
        --gpu-index 0 --experiment-name "$name" \
        --render "$results/$name.mp4" --video-fps 3
    done
    "$python" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as source:
    simulator = json.load(source)["initial_conditions"]
with open(sys.argv[2], encoding="utf-8") as source:
    owm = json.load(source)["initial_conditions"]
if simulator != owm:
    raise SystemExit("Paired initial conditions differ")
' "$results/$port-seed-$seed-simulator.json" "$results/$port-seed-$seed-owm.json"
    echo "Matched pair complete: port=$port seed=$seed"
    seed=$((seed + 1))
  done
done
echo "All 16 pairs complete."
