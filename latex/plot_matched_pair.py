"""Plot recorded docking-gate histories for two matched comparison pairs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "experiments/owm-vs-oracle/results"
PAIRS = (
    ("(a) Harmony Nadir, seed 14", "harmony_nadir-seed-14", "collision"),
    ("(b) Harmony Forward, seed 10", "harmony_forward_pma2-seed-10", "docked"),
)


def main():
    fig, axes = plt.subplots(
        4, 2, figsize=(7, 5.4), sharex="col", sharey="row", constrained_layout=True
    )
    for column, (title, stem, owm_outcome) in enumerate(PAIRS):
        runs = {
            "Oracle (docked)": json.loads((RESULTS / f"{stem}-simulator.json").read_text()),
            f"OWM ({owm_outcome})": json.loads((RESULTS / f"{stem}-owm.json").read_text()),
        }
        oracle, owm = runs.values()
        if oracle["initial_conditions"] != owm["initial_conditions"]:
            raise ValueError(f"Unmatched initial conditions for {stem}")
        if not oracle["episode_end"]["success"] or not owm["episode_end"][
            "collision" if owm_outcome == "collision" else "success"
        ]:
            raise ValueError(f"Unexpected episode outcome for {stem}")
        for (label, run), color, style in zip(
            runs.items(), ("#0072B2", "#D55E00"), ("-", "--"), strict=True
        ):
            goal = np.asarray(run["initial_conditions"]["goal_pose"])
            steps = [plan["step"] for plan in run["plans"]]
            states = [
                plan["actual_state"]["relative_position_m"]
                + plan["actual_state"]["relative_velocity_m_s"]
                + plan["actual_state"]["body_to_world_quaternion"]
                + plan["actual_state"]["body_angular_velocity_rad_s"]
                for plan in run["plans"]
            ]
            steps.append(run["episode_end"]["step"])
            states.append(run["final_conditions"]["relative_state"])
            states = np.asarray(states)
            times = np.asarray(steps) * 0.05
            quaternion_dot = np.abs(states[:, 6:10] @ goal[3:7])
            values = (
                np.linalg.norm(states[:, :3] - goal[:3], axis=1),
                np.linalg.norm(states[:, 3:6], axis=1),
                np.degrees(2 * np.arccos(np.clip(quaternion_dot, 0, 1))),
                np.degrees(np.linalg.norm(states[:, 10:13], axis=1)),
            )
            marker = "x" if run["episode_end"]["collision"] else "o"
            for ax, series in zip(axes[:, column], values, strict=True):
                ax.plot(times, series, color=color, linestyle=style, linewidth=1.1)
                ax.plot(times[-1], series[-1], marker, color=color, markersize=4)

        axes[0, column].set_title(title, fontsize=9)
        axes[0, column].set_yscale("log")
        axes[2, column].set_yscale("symlog", linthresh=0.1)
        axes[3, column].set_yscale("symlog", linthresh=0.01)
        for ax, threshold in zip(
            axes[:, column], (0.1, 0.5, 5, np.degrees(0.008727)), strict=True
        ):
            ax.axhline(threshold, color="0.25", linestyle=":", linewidth=0.9)
            ax.grid(True, which="major", color="0.88", linewidth=0.6)
            ax.tick_params(labelsize=8)
        axes[-1, column].set_xlabel("Simulated time (s)")

    for ax in axes[1:, 0]:
        ax.set_ylim(bottom=0)
    for ax, label in zip(
        axes[:, 0],
        (
            "Distance (m)\nlog scale",
            "Speed\n(m/s)",
            "Attitude error (deg)\nsymlog scale",
            "Body rate (deg/s)\nsymlog scale",
        ),
        strict=True,
    ):
        ax.set_ylabel(label, fontsize=8)
    fig.legend(
        handles=[
            Line2D([], [], color="#0072B2", linestyle="-", label="Oracle"),
            Line2D([], [], color="#D55E00", linestyle="--", label="OWM"),
            Line2D([], [], color="0.25", linestyle=":", label="Gate threshold"),
            Line2D([], [], color="0.25", marker="o", linestyle="None", label="Dock"),
            Line2D([], [], color="0.25", marker="x", linestyle="None", label="Collision"),
        ],
        loc="outside upper center",
        ncol=5,
        fontsize=8,
        frameon=False,
    )
    fig.savefig(ROOT / "matched_pair_range.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
