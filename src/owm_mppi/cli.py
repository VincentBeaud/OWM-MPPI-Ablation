"""Command-line parsing and run-profile resolution for the MPPI runner."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from .experiment import DockingPortChoice, MPPIExperimentConfig


@dataclass(frozen=True)
class RunSettings:
    """Validated run settings with config paths resolved for this invocation."""

    profile: MPPIExperimentConfig
    run_config_path: Path
    env_config_path: Path
    experiment_name: str
    render_path: Path | None
    env_device: str
    checkpoint_path: Path | None = None
    checkpoint_step: int | None = None
    json_path: Path | None = None
    video_fps: int | None = None


@dataclass(frozen=True)
class RunCheckpoint:
    """Recorded simulator state and target used to start a fresh planner."""

    initial_state: dict[str, list[float]]
    target_pose: tuple[float, float, float, float, float, float, float]


def build_parser(project_root: Path) -> argparse.ArgumentParser:
    """Create the MPPI command-line parser."""
    parser = argparse.ArgumentParser(
        description="Run receding-horizon MPPI against the direct OWM ISS environment."
    )
    parser.add_argument(
        "--run-config",
        type=Path,
        default=(
            project_root
            / "experiments"
            / "oracle-multiport-sweep"
            / "config"
            / "run.toml"
        ),
        help=(
            "MPPI run TOML profile "
            "(default: experiments/oracle-multiport-sweep/config/run.toml)"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="override the run profile's environment and planner seed",
    )
    parser.add_argument(
        "--rollout-model",
        choices=("simulator", "owm"),
        default=None,
        help="MPPI rollout backend (default: the value in the run profile)",
    )
    parser.add_argument(
        "--model-repo",
        default=None,
        help="Hugging Face model repo or local quickdraw model directory",
    )
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Hugging Face revision (default: the pinned cooperative checkpoint)",
    )
    parser.add_argument(
        "--simulation-steps-per-action",
        type=int,
        default=None,
        help=(
            "simulator steps per MPPI action; defaults to the OWM checkpoint "
            "subsample (5) or one step for direct dynamics"
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="override the run profile's environment steps",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="override the run profile's MPPI planning horizon",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=None,
        help="override the run profile's number of sampled action sequences",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="override the run profile's MPPI softmax temperature",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=None,
        help="override the run profile's steps to execute before replanning",
    )
    parser.add_argument(
        "--force-std",
        type=float,
        default=None,
        metavar="NEWTONS",
        help="override the run profile's force perturbation standard deviation",
    )
    parser.add_argument(
        "--torque-std",
        type=float,
        default=None,
        metavar="NM",
        help="override the run profile's torque perturbation standard deviation",
    )
    parser.add_argument(
        "--noise-hold-steps",
        type=int,
        default=None,
        help="override how many rollout steps each sampled action perturbation is held",
    )
    parser.add_argument(
        "--noise-distance-scale-m",
        type=float,
        default=None,
        help="override the distance at which action-noise scale reaches its maximum",
    )
    parser.add_argument(
        "--noise-min-scale",
        type=float,
        default=None,
        help="override the minimum action-noise scale as a fraction of its maximum",
    )
    parser.add_argument(
        "--gpu-index",
        type=int,
        default=None,
        help=(
            "0-based GPU index for JAX computation; defaults to "
            "OWM_ENVS_GPU_INDEX, then JAX's automatic device selection"
        ),
    )
    parser.add_argument(
        "--env-device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help=(
            "device for the executed Gymnasium steps; auto uses CPU when MPPI "
            "planning is on GPU to avoid per-step device-transfer overhead"
        ),
    )
    parser.add_argument(
        "--initial-action",
        type=float,
        nargs=6,
        default=None,
        metavar=("FX", "FY", "FZ", "TX", "TY", "TZ"),
        help="override the run profile's initial body-frame force/torque action",
    )
    parser.add_argument(
        "--start-radius-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN_M", "MAX_M"),
        help="override the run profile's random initial-position radius range",
    )
    parser.add_argument(
        "--initial-position",
        type=float,
        nargs=3,
        default=None,
        metavar=("X_M", "Y_M", "Z_M"),
        help="set initial relative position in the world frame",
    )
    parser.add_argument(
        "--initial-velocity",
        type=float,
        nargs=3,
        default=None,
        metavar=("VX_M_S", "VY_M_S", "VZ_M_S"),
        help="set initial relative velocity in the world frame",
    )
    parser.add_argument(
        "--initial-attitude",
        type=float,
        nargs=4,
        default=None,
        metavar=("QW", "QX", "QY", "QZ"),
        help="set initial body-to-world attitude quaternion in wxyz order",
    )
    parser.add_argument(
        "--initial-angular-velocity",
        type=float,
        nargs=3,
        default=None,
        metavar=("WX_RAD_S", "WY_RAD_S", "WZ_RAD_S"),
        help="set initial body-frame angular velocity",
    )
    parser.add_argument(
        "--target-port",
        default=None,
        help=(
            "override the target port (choices: "
            + ", ".join(choice.value for choice in DockingPortChoice)
            + "); legacy environment IDs are also accepted"
        ),
    )
    parser.add_argument(
        "--target-pose",
        type=float,
        nargs=7,
        default=None,
        metavar=("X_M", "Y_M", "Z_M", "QW", "QX", "QY", "QZ"),
        help="override the target with [position xyz, quaternion wxyz]",
    )
    parser.add_argument(
        "--env-config",
        type=Path,
        default=None,
        help="override the environment/reward TOML path in the run profile",
    )
    parser.add_argument(
        "--checkpoint-json",
        type=Path,
        default=None,
        metavar="LOG",
        help="start from a state recorded in an MPPI JSON run log",
    )
    parser.add_argument(
        "--checkpoint-step",
        type=int,
        default=None,
        metavar="STEP",
        help=(
            "select a recorded replan step, or the final completed step, "
            "from --checkpoint-json"
        ),
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        metavar="NAME",
        help=(
            "name video and JSON outputs (default: unique timestamp); "
            "use letters, digits, dot, underscore, or hyphen"
        ),
    )
    parser.add_argument(
        "--render",
        nargs="?",
        const=Path("."),
        type=Path,
        metavar="VIDEO",
        help=(
            "save a rendered RGB video (default: config sibling "
            "results/<experiment-name>.mp4, otherwise runs/<experiment-name>.mp4; "
            "optionally provide an output path)"
        ),
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        metavar="LOG",
        help="save a JSON log without recording video; cannot be combined with --render",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=None,
        help="record simulator video at this frame rate (requires --render)",
    )
    return parser


def parse_args(
    project_root: Path, argv: Sequence[str] | None = None
) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Parse command-line arguments and return the parser for usage errors."""
    parser = build_parser(project_root)
    return parser, parser.parse_args(argv)


def load_run_settings(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> RunSettings:
    """Load the selected TOML profile, apply CLI overrides, and validate it."""
    run_config_path = args.run_config.expanduser().resolve()
    try:
        profile = MPPIExperimentConfig.from_toml(run_config_path)
    except (OSError, ValueError) as exc:
        parser.error(f"could not load run config {run_config_path}: {exc}")

    checkpoint_path: Path | None = None
    checkpoint_step: int | None = None
    if (args.checkpoint_json is None) != (args.checkpoint_step is None):
        parser.error("--checkpoint-json and --checkpoint-step must be used together")
    if args.checkpoint_json is not None:
        if args.checkpoint_step < 0:
            parser.error("--checkpoint-step must be non-negative")
        if any(
            value is not None
            for value in (
                args.initial_position,
                args.initial_velocity,
                args.initial_attitude,
                args.initial_angular_velocity,
                args.target_port,
                args.target_pose,
            )
        ):
            parser.error(
                "checkpoint state/target cannot be combined with initial-state "
                "or target overrides"
            )
        checkpoint_path = args.checkpoint_json.expanduser().resolve()
        checkpoint_step = args.checkpoint_step
        try:
            checkpoint = load_run_checkpoint(checkpoint_path, checkpoint_step)
            profile_values = profile.model_dump()
            profile_values["initial_state"] = checkpoint.initial_state
            profile_values["target_port"] = None
            profile_values["target_pose"] = checkpoint.target_pose
            profile = MPPIExperimentConfig.model_validate(profile_values)
        except (OSError, ValueError, json.JSONDecodeError, ValidationError) as exc:
            parser.error(f"could not load checkpoint: {exc}")

    profile = apply_cli_overrides(profile, args, parser)
    env_config_path = resolve_env_config_path(args, profile, run_config_path)
    experiment_name = resolve_experiment_name(args.experiment_name, parser)
    project_root = Path(__file__).resolve().parents[2]
    default_output_dir = (
        run_config_path.parent.parent / "results"
        if run_config_path.parent.name == "config"
        else project_root / "runs"
    )
    render_path = resolve_render_path(
        args.render,
        experiment_name,
        parser,
        default_output_dir=default_output_dir,
    )
    if args.json_output is not None and render_path is not None:
        parser.error("--json-output cannot be combined with --render")
    if args.video_fps is not None and (args.video_fps < 1 or render_path is None):
        parser.error("--video-fps must be positive and requires --render")
    json_path = None if args.json_output is None else args.json_output.expanduser()
    if json_path is not None:
        if json_path.suffix.lower() != ".json":
            parser.error("--json-output must have a .json extension")
        if json_path.exists():
            parser.error(f"experiment output already exists: {json_path}")
    return RunSettings(
        profile=profile,
        run_config_path=run_config_path,
        env_config_path=env_config_path,
        experiment_name=experiment_name,
        render_path=render_path,
        env_device=args.env_device,
        checkpoint_path=checkpoint_path,
        checkpoint_step=checkpoint_step,
        json_path=json_path,
        video_fps=args.video_fps,
    )


def load_run_checkpoint(path: Path, step: int) -> RunCheckpoint:
    """Load a replan snapshot or final state from a recorded run JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("run log root must be a JSON object")

    initial_conditions = data.get("initial_conditions")
    if not isinstance(initial_conditions, dict):
        raise ValueError("run log is missing initial_conditions")
    target_pose = initial_conditions.get("goal_pose")
    if not isinstance(target_pose, list) or len(target_pose) != 7:
        raise ValueError("run log initial_conditions is missing a 7-value goal_pose")

    plans = data.get("plans")
    if not isinstance(plans, list):
        raise ValueError("run log is missing the plans list")
    matches = [
        plan
        for plan in plans
        if isinstance(plan, dict)
        and isinstance(plan.get("step"), int)
        and not isinstance(plan.get("step"), bool)
        and plan["step"] == step
    ]
    if len(matches) > 1:
        raise ValueError(f"run log contains multiple checkpoints at step {step}")
    if matches:
        actual_state = matches[0].get("actual_state")
        if not isinstance(actual_state, dict):
            raise ValueError(f"checkpoint at step {step} has no actual_state")
        state = {
            "position_m": actual_state.get("relative_position_m"),
            "velocity_m_s": actual_state.get("relative_velocity_m_s"),
            "attitude_quaternion_wxyz": actual_state.get(
                "body_to_world_quaternion"
            ),
            "angular_velocity_rad_s": actual_state.get(
                "body_angular_velocity_rad_s"
            ),
        }
        missing = [name for name, value in state.items() if value is None]
        if missing:
            raise ValueError(
                f"checkpoint at step {step} is missing state fields: "
                f"{', '.join(missing)}"
            )
    else:
        final_conditions = data.get("final_conditions")
        if (
            not isinstance(final_conditions, dict)
            or final_conditions.get("completed_steps") != step
        ):
            available = sorted(
                {
                    plan["step"]
                    for plan in plans
                    if isinstance(plan, dict)
                    and isinstance(plan.get("step"), int)
                    and not isinstance(plan.get("step"), bool)
                }
            )
            final_step = (
                final_conditions.get("completed_steps")
                if isinstance(final_conditions, dict)
                else None
            )
            if isinstance(final_step, int) and not isinstance(final_step, bool):
                available.append(final_step)
            raise ValueError(
                f"step {step} is not recorded; available steps include "
                f"{available[:10]}{'...' if len(available) > 10 else ''}"
            )
        relative_state = final_conditions.get("relative_state")
        if not isinstance(relative_state, list) or len(relative_state) != 13:
            raise ValueError(
                f"final state at step {step} must contain 13 values"
            )
        state = {
            "position_m": relative_state[0:3],
            "velocity_m_s": relative_state[3:6],
            "attitude_quaternion_wxyz": relative_state[6:10],
            "angular_velocity_rad_s": relative_state[10:13],
        }

    return RunCheckpoint(
        initial_state=state,
        target_pose=tuple(target_pose),
    )


def apply_cli_overrides(
    profile: MPPIExperimentConfig,
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> MPPIExperimentConfig:
    """Merge explicit CLI options into the validated TOML profile."""
    profile_values = profile.model_dump()
    for name in (
        "rollout_model",
        "model_repo",
        "model_revision",
        "simulation_steps_per_action",
        "seed",
        "steps",
        "horizon",
        "candidates",
        "temperature",
        "chunk",
        "force_std",
        "torque_std",
        "noise_hold_steps",
        "noise_distance_scale_m",
        "noise_min_scale",
        "initial_action",
        "start_radius_range_m",
        "env_config",
    ):
        argument_name = (
            "start_radius_range" if name == "start_radius_range_m" else name
        )
        value = getattr(args, argument_name)
        if value is not None:
            profile_values[name] = value

    initial_state = profile.initial_state.model_dump(exclude_none=True)
    for name, argument in (
        ("position_m", args.initial_position),
        ("velocity_m_s", args.initial_velocity),
        ("attitude_quaternion_wxyz", args.initial_attitude),
        ("angular_velocity_rad_s", args.initial_angular_velocity),
    ):
        if argument is not None:
            initial_state[name] = argument
    profile_values["initial_state"] = initial_state

    if args.target_pose is not None and args.target_port is not None:
        parser.error("--target-port and --target-pose cannot be used together")
    if args.target_pose is not None:
        profile_values["target_port"] = None
        profile_values["target_pose"] = args.target_pose
    elif args.target_port is not None:
        profile_values["target_port"] = args.target_port
        profile_values["target_pose"] = None

    try:
        return MPPIExperimentConfig.model_validate(profile_values)
    except ValidationError as exc:
        parser.error(f"invalid MPPI run settings: {exc}")


def resolve_env_config_path(
    args: argparse.Namespace,
    profile: MPPIExperimentConfig,
    run_config_path: Path,
) -> Path:
    """Resolve CLI environment paths from cwd and profile paths from the TOML."""
    if args.env_config is not None:
        env_config_path = args.env_config.expanduser()
        if not env_config_path.is_absolute():
            env_config_path = Path.cwd() / env_config_path
    else:
        env_config_path = profile.env_config.expanduser()
        if not env_config_path.is_absolute():
            env_config_path = run_config_path.parent / env_config_path
    return env_config_path.resolve()


def resolve_experiment_name(
    requested_name: str | None, parser: argparse.ArgumentParser
) -> str:
    """Return a filesystem-safe user name or a unique timestamp name."""
    name = requested_name or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) is None:
        parser.error(
            "--experiment-name must start with a letter or digit and contain "
            "only letters, digits, dots, underscores, or hyphens"
        )
    return name


def resolve_render_path(
    requested_path: Path | None,
    experiment_name: str,
    parser: argparse.ArgumentParser,
    *,
    default_output_dir: Path,
) -> Path | None:
    """Resolve the video path and refuse to reuse either output artifact."""
    if requested_path is None:
        return None
    # argparse uses this sentinel when --render is supplied without a path.
    if requested_path == Path("."):
        render_path = default_output_dir / f"{experiment_name}.mp4"
    else:
        render_path = requested_path.expanduser()

    log_path = render_path.with_suffix(".json")
    if render_path.resolve() == log_path.resolve():
        parser.error("video and JSON log paths must be different")
    existing = [path for path in (render_path, log_path) if path.exists()]
    if existing:
        paths = ", ".join(str(path) for path in existing)
        parser.error(
            f"experiment output already exists: {paths}; choose another "
            "--experiment-name or --render path"
        )
    return render_path
