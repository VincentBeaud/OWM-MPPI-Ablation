"""Smoke-test the registered OWM ISS Gymnasium environment."""
import argparse
import os
from pathlib import Path

import gymnasium as gym
import numpy as np


def main() -> None:
    """Reset the environment, optionally step with constant forward thrust."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="Gymnasium reset seed")
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="number of constant-forward-thrust steps after reset (default: 0)",
    )
    parser.add_argument(
        "--forward-force",
        type=float,
        default=1600.0,
        metavar="NEWTONS",
        help=(
            "body +Z force toward the ISS, applied each step "
            "(default: 1600 N; use 0 for coasting)"
        ),
    )
    parser.add_argument(
        "--render",
        nargs="?",
        const=Path(__file__).resolve().parents[1] / "runs" / "smoke_test.mp4",
        type=Path,
        metavar="VIDEO",
        help="save an RGB render video (default: runs/smoke_test.mp4)",
    )
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be non-negative")
    if not np.isfinite(args.forward_force) or args.forward_force < 0:
        parser.error("--forward-force must be a finite, non-negative number")

    # Importing owm_envs.envs registers ISS-Docking-v1 with Gymnasium.
    import owm_envs.envs  # noqa: F401

    env = gym.make(
        "ISS-Docking-v1",
        render_mode="rgb_array" if args.render is not None else None,
    )
    video_writer = None
    try:
        force_limit = float(env.action_space.high[2])
        if args.forward_force > force_limit:
            parser.error(
                f"--forward-force must not exceed the action limit ({force_limit:g} N)"
            )

        if args.render is not None:
            # Avoid forking after JAX has started its worker threads.
            os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")
            import imageio.v2 as imageio

            args.render.parent.mkdir(parents=True, exist_ok=True)
            video_writer = imageio.get_writer(
                args.render,
                fps=env.metadata["render_fps"],
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=2,
            )

        observation, info = env.reset(seed=args.seed)
        observation = np.asarray(observation)
        print("environment: ISS-Docking-v1")
        print(f"seed: {args.seed}")
        print(f"observation: shape={observation.shape}, dtype={observation.dtype}")
        print(f"action space: {env.action_space}")
        print(f"timestep: {env.unwrapped.cfg.dt:g} s")
        print(f"forward force: {args.forward_force:g} N (body +Z, toward the ISS)")
        print(f"reset info keys: {sorted(info)}")

        if video_writer is not None:
            video_writer.append_data(env.render())

        # The first three channels are body-frame force; channel 2 is +Z.
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        action[2] = args.forward_force
        completed_steps = 0
        for step in range(args.steps):
            observation, reward, terminated, truncated, info = env.step(action)
            completed_steps += 1
            if video_writer is not None:
                video_writer.append_data(env.render())
            print(
                f"step {step + 1}: reward={reward:.6g}, "
                f"terminated={terminated}, truncated={truncated}, "
                f"success={info.get('success')}"
            )
            if terminated or truncated:
                break

        print(f"completed: {completed_steps} step(s)")
        if completed_steps:
            final_velocity = np.asarray(info["state"])[3:6]
            print(f"final relative speed: {np.linalg.norm(final_velocity):.6g} m/s")
        print(
            "result: environment reset/step path completed; "
            "no docking success implied"
        )
        if args.render is not None:
            print(f"video: {args.render}")
    finally:
        try:
            if video_writer is not None:
                video_writer.close()
        finally:
            env.close()


if __name__ == "__main__":
    main()
