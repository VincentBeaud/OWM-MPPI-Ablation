"""Reproduce the paper's outcome and closest-logged-state counts."""

import collections
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent / "experiments"
STUDIES = {
    "sweep": ROOT / "oracle-multiport-sweep/results",
    "matched": ROOT / "owm-vs-oracle/results",
}
TRAIN_PORTS = {
    "harmony_fwd_pma2",
    "harmony_nadir_cbm",
    "zvezda_aft",
    "pirs_nadir",
    "rassvet_nadir",
}


def summarize_episode(path):
    data = json.loads(path.read_text())
    end = data["episode_end"]
    if not data["reward_configuration"]["collision_terminates"]:
        raise ValueError(f"Collision termination is disabled in {path}")
    goal = data["initial_conditions"]["goal_pose"]
    states = []
    for plan in data["plans"]:
        state = plan["actual_state"]
        states.append(
            state["relative_position_m"]
            + state["relative_velocity_m_s"]
            + state["body_to_world_quaternion"]
            + state["body_angular_velocity_rad_s"]
        )
    states.append(data["final_conditions"]["relative_state"])
    closest = min(states, key=lambda state: math.dist(state[:3], goal[:3]))
    distance = math.dist(closest[:3], goal[:3])
    dot = sum(a * b for a, b in zip(closest[6:10], goal[3:7], strict=True))
    angle = 2 * math.acos(min(1.0, abs(dot)))
    collision = end.get("collision")
    near = distance <= 1.0 and not collision
    speed = math.hypot(*closest[3:6]) <= 0.5
    attitude = angle <= math.radians(5.0)
    rate = math.hypot(*closest[10:13]) <= 0.008727
    return {
        "seed": data["parameters"]["seed"],
        "model": data["parameters"].get("rollout_model", "simulator"),
        "port": data["initial_conditions"]["target_port"],
        "initial": data["initial_conditions"],
        "dock": bool(end["success"]),
        "timeout": bool(end["truncated"] and not end["terminated"]),
        "collision": collision,
        "escaped": end.get("escaped"),
        "pos1": near,
        "pos05": distance <= 0.5 and not collision,
        "pos01": distance <= 0.1 and not collision,
        "speed": near and speed,
        "attitude": near and attitude,
        "rate": near and rate,
        "full": near and speed and attitude and rate,
        "full01": distance <= 0.1 and not collision and speed and attitude and rate,
    }


def main():
    groups = collections.defaultdict(list)
    for study, directory in STUDIES.items():
        for path in sorted(directory.glob("*.json")):
            if study == "sweep" and "-owm" in path.name:
                continue
            row = summarize_episode(path)
            groups[(study, row["model"])].append(row)

    expected = {("sweep", "simulator"): 40, ("matched", "simulator"): 16, ("matched", "owm"): 16}
    if {key: len(rows) for key, rows in groups.items()} != expected:
        raise ValueError("Archived episode counts differ from the expected 40 + 16 + 16.")

    metrics = ("dock", "timeout", "collision", "escaped", "pos1", "pos05", "pos01", "speed", "attitude", "rate", "full", "full01")
    for group, rows in groups.items():
        print(f"\n{group}: n={len(rows)}")
        for subset_name, subset in (
            ("all", rows),
            ("training", [r for r in rows if r["port"] in TRAIN_PORTS]),
            ("held-out", [r for r in rows if r["port"] not in TRAIN_PORTS]),
        ):
            counts = {metric: sum(r[metric] is True for r in subset) for metric in metrics}
            missing = sum(r["collision"] is None for r in subset)
            print(f"{subset_name}: n={len(subset)}, {counts}, collision_flag_missing={missing}")
        for port in sorted({r["port"] for r in rows}):
            per_port = [r for r in rows if r["port"] == port]
            print(f"  {port}: {sum(r['dock'] for r in per_port)}/{len(per_port)} docks")

    paired = collections.Counter()
    learned = {(r["port"], r["seed"]): r for r in groups[("matched", "owm")]}
    for oracle in groups[("matched", "simulator")]:
        owm = learned[(oracle["port"], oracle["seed"])]
        if oracle["initial"] != owm["initial"]:
            raise ValueError(f"Unmatched initial conditions: {oracle['port']}, seed {oracle['seed']}")
        paired[(oracle["dock"], owm["dock"])] += 1
    print("\nPaired docking outcomes (oracle, OWM):", dict(paired))
    print("Historical collision flags are missing; sampled full-gate counts are not true-closest metrics.")


if __name__ == "__main__":
    main()
