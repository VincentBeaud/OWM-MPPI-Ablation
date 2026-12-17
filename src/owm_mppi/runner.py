"""Environment setup, MPPI execution, and run reporting."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import imageio.v2 as imageio
import jax
import numpy as np
from pydantic import ValidationError

from owm_envs.envs.iss.config import ISSConfig

from .cli import RunSettings
from .experiment import docking_port_id
from .planner import (
    BatchedRolloutModel,
    DirectMPPI,
    MPPIResult,
    RolloutModel,
)
from .runtime import RuntimeDevices


@dataclass
class RunLogger:
    """Print run messages while retaining them for the video sidecar."""

    messages: list[str] = field(default_factory=list)

    def log(self, message: str) -> None:
        print(message)
        self.messages.append(message)


@dataclass(frozen=True)
class EpisodeStart:
    """Reset state and target information used by the planner."""

    state: np.ndarray
    goal_pose: np.ndarray
    target_port: str | None
    conditions: dict[str, object]
    model_frame: np.ndarray | None = None


@dataclass(frozen=True)
class EpisodeResult:
    """Final state and plan diagnostics from one simulation run."""

    state: np.ndarray
    info: dict[str, Any]
    completed_steps: int
    plans: list[dict[str, object]]
    episode_end: dict[str, object] | None


class StagnationEscapeTracker:
    """Activate a bounded escape bonus after sustained lack of range progress."""

    def __init__(
        self,
        initial_position: np.ndarray,
        goal_position: np.ndarray,
        *,
        window_steps: int,
        progress_threshold_m: float,
        minimum_distance_m: float,
        escape_distance_m: float,
    ):
        self.window_steps = window_steps
        self.progress_threshold_m = progress_threshold_m
        self.minimum_distance_m = minimum_distance_m
        self.escape_distance_m = escape_distance_m
        self._reference_distance = float(
            np.linalg.norm(initial_position - goal_position)
        )
        self._steps_without_progress = 0
        self._escape_anchor: np.ndarray | None = None
        self._escape_start_distance: float | None = None

    @property
    def escape_anchor(self) -> np.ndarray | None:
        return (
            None
            if self._escape_anchor is None
            else self._escape_anchor.copy()
        )

    def update(
        self, position: np.ndarray, goal_position: np.ndarray
    ) -> str | None:
        distance = float(np.linalg.norm(position - goal_position))
        if distance <= self.minimum_distance_m:
            was_active = self._escape_anchor is not None
            self._escape_anchor = None
            self._escape_start_distance = None
            self._reference_distance = distance
            self._steps_without_progress = 0
            return "cleared" if was_active else None

        if self._escape_anchor is not None:
            displacement = float(
                np.linalg.norm(position - self._escape_anchor)
            )
            made_progress = (
                self._escape_start_distance is not None
                and self._escape_start_distance - distance
                >= self.progress_threshold_m
            )
            if displacement >= self.escape_distance_m or made_progress:
                self._escape_anchor = None
                self._escape_start_distance = None
                self._reference_distance = distance
                self._steps_without_progress = 0
                return "cleared"
            return None

        if (
            self._reference_distance - distance
            >= self.progress_threshold_m
        ):
            self._reference_distance = distance
            self._steps_without_progress = 0
            return None

        self._steps_without_progress += 1
        if self._steps_without_progress >= self.window_steps:
            self._escape_anchor = position.copy()
            self._escape_start_distance = distance
            self._steps_without_progress = 0
            return "activated"
        return None


def create_environment(
    settings: RunSettings,
    runtime: RuntimeDevices,
    parser: argparse.ArgumentParser,
) -> tuple[gym.Env, ISSConfig]:
    """Load the selected environment config and construct the Gymnasium env."""
    cfg = ISSConfig.load(settings.env_config_path)
    cfg_values = cfg.model_dump()
    cfg_values["max_steps"] = settings.profile.steps
    cfg_values["physics"]["start_radius_range_m"] = (
        settings.profile.start_radius_range_m
    )
    if settings.profile.rollout_model == "owm":
        cfg_values["render_view"] = "DRAGON_FPV"
    port_id = docking_port_id(settings.profile.target_port)
    if port_id is not None:
        configured_port = next(
            (
                port
                for port in cfg.dock.ports
                if port.name == port_id
            ),
            None,
        )
        cfg_values["dock"]["ports"] = [
            configured_port.model_dump()
            if configured_port is not None
            else port_id
        ]
    try:
        cfg = ISSConfig.model_validate(cfg_values)
    except ValidationError as exc:
        parser.error(str(exc))

    with jax.default_device(runtime.environment_device):
        env = gym.make(
            "ISS-Docking-v1",
            cfg=cfg,
            render_mode=(
                "rgb_array"
                if (
                    settings.render_path is not None
                    or settings.profile.rollout_model == "owm"
                )
                else None
            ),
        )
    return env, cfg


def build_reset_options(settings: RunSettings) -> dict[str, object]:
    """Translate the validated target and initial-state profile into reset options."""
    profile = settings.profile
    options: dict[str, object] = {}
    if profile.target_port is not None:
        options["dock_port"] = docking_port_id(profile.target_port)
    elif profile.target_pose is not None:
        options["dock_pose"] = profile.target_pose
    initial_state = profile.initial_state.model_dump(exclude_none=True)
    if initial_state:
        options["initial_state"] = initial_state
    return options


def create_video_writer(
    env: gym.Env, render_path: Path | None, video_fps: int | None = None
) -> Any | None:
    """Create the optional MP4 writer after ensuring its parent directory exists."""
    if render_path is None:
        return None
    fps = env.metadata["render_fps"] if video_fps is None else video_fps
    if fps < 1 or fps > env.metadata["render_fps"]:
        raise ValueError("video frame rate must be between 1 and the simulator frame rate")
    render_path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(
        render_path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=2,
    )


def owm_reconstruction_path(render_path: Path) -> Path:
    """Name the predicted-camera video beside the run's ordinary video and JSON."""
    return render_path.with_name(
        f"{render_path.stem}-owm-reconstruction{render_path.suffix}"
    )


def create_owm_reconstruction_writer(
    env: gym.Env, render_path: Path | None, steps_per_model_action: int
) -> tuple[Any | None, Path | None]:
    if render_path is None:
        return None, None
    reconstruction_path = owm_reconstruction_path(render_path)
    if reconstruction_path.exists():
        raise FileExistsError(
            f"OWM reconstruction video already exists: {reconstruction_path}"
        )
    reconstruction_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        reconstruction_path,
        fps=env.metadata["render_fps"] / steps_per_model_action,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=2,
    )
    return writer, reconstruction_path


def reset_episode(
    env: gym.Env,
    settings: RunSettings,
    runtime: RuntimeDevices,
    reset_options: dict[str, object],
    video_writer: Any | None,
) -> tuple[EpisodeStart, dict[str, Any]]:
    """Reset the environment and capture its initial state and goal pose."""
    with jax.default_device(runtime.environment_device):
        observation, info = env.reset(
            seed=settings.profile.seed, options=reset_options or None
        )
    selected_target_port = info.get(
        "dock_port", docking_port_id(settings.profile.target_port)
    )
    if selected_target_port is not None:
        selected_target_port = str(selected_target_port)
    state = np.asarray(observation[:13], dtype=np.float32)
    goal_pose = np.asarray(info["goal_pose"], dtype=np.float32)
    model_frame = None
    if video_writer is not None or settings.profile.rollout_model == "owm":
        model_frame = env.render()
        if video_writer is not None:
            video_writer.append_data(model_frame)

    return (
        EpisodeStart(
            state=state,
            goal_pose=goal_pose,
            target_port=selected_target_port,
            conditions={
                "relative_state": state.tolist(),
                "relative_position_m": state[:3].tolist(),
                "relative_velocity_m_s": state[3:6].tolist(),
                "goal_pose": goal_pose.tolist(),
                "target_port": selected_target_port,
            },
            model_frame=model_frame,
        ),
        info,
    )


def build_action_std(settings: RunSettings, env: gym.Env) -> np.ndarray:
    """Build and validate independent force/torque noise scales."""
    profile = settings.profile
    action_std = np.array(
        [profile.force_std] * 3 + [profile.torque_std] * 3,
        dtype=np.float32,
    )
    if np.any(action_std > np.asarray(env.action_space.high)):
        raise ValueError(
            "noise standard deviations must not exceed the action limits"
        )
    return action_std


def build_initial_action(settings: RunSettings, env: gym.Env) -> np.ndarray:
    """Build and validate the nominal action used to initialize the plan."""
    initial_action = np.asarray(settings.profile.initial_action, dtype=np.float32)
    if np.any(initial_action < env.action_space.low) or np.any(
        initial_action > env.action_space.high
    ):
        raise ValueError("initial action must be within the environment action limits")
    return initial_action


def create_planner(
    env: gym.Env,
    settings: RunSettings,
    action_std: np.ndarray,
    *,
    rollout_model: RolloutModel | BatchedRolloutModel | None = None,
) -> DirectMPPI:
    """Create a planner with an injected model or the environment dynamics."""
    task_env = env.unwrapped
    profile = settings.profile
    model_action_repeat = getattr(
        rollout_model, "simulation_steps_per_model_step", None
    )
    if (
        profile.rollout_model == "owm"
        and model_action_repeat is not None
        and profile.simulation_steps_per_action is not None
        and profile.simulation_steps_per_action != model_action_repeat
    ):
        raise ValueError(
            "OWM action cadence must match the checkpoint subsample "
            f"({model_action_repeat}), got "
            f"{profile.simulation_steps_per_action}"
        )
    simulation_steps_per_action = profile.simulation_steps_per_action
    if simulation_steps_per_action is None:
        simulation_steps_per_action = int(
            getattr(rollout_model, "simulation_steps_per_model_step", 1)
        )
    return DirectMPPI(
        task_env.dynamics if rollout_model is None else rollout_model,
        task_env.cfg,
        env.action_space.low,
        env.action_space.high,
        horizon=profile.horizon,
        num_samples=profile.candidates,
        temperature=profile.temperature,
        action_std=action_std,
        noise_hold_steps=profile.noise_hold_steps,
        noise_distance_scale_m=profile.noise_distance_scale_m,
        noise_min_scale=profile.noise_min_scale,
        noise_close_in_min_scale=profile.noise_close_in_min_scale,
        stagnation_escape_distance_m=profile.stagnation_escape_distance_m,
        stagnation_escape_weight=profile.stagnation_escape_weight,
        simulation_steps_per_action=simulation_steps_per_action,
        rollout_scoring=profile.rollout_scoring,
    )


def build_run_parameters(
    settings: RunSettings,
    runtime: RuntimeDevices,
    initial_action: np.ndarray,
    target_port: str | None,
    simulation_steps_per_action: int | None = None,
) -> dict[str, object]:
    """Build the effective configuration recorded in the JSON sidecar."""
    profile = settings.profile
    if simulation_steps_per_action is None:
        simulation_steps_per_action = profile.simulation_steps_per_action or (
            5 if profile.rollout_model == "owm" else 1
        )
    return {
        "seed": profile.seed,
        "steps": profile.steps,
        "horizon": profile.horizon,
        "candidates": profile.candidates,
        "temperature": profile.temperature,
        "chunk": profile.chunk,
        "force_std_newtons": profile.force_std,
        "torque_std_nm": profile.torque_std,
        "noise_hold_steps": profile.noise_hold_steps,
        "noise_distance_scale_m": profile.noise_distance_scale_m,
        "noise_min_scale": profile.noise_min_scale,
        "noise_close_in_min_scale": profile.noise_close_in_min_scale,
        "stagnation_window_steps": profile.stagnation_window_steps,
        "stagnation_progress_threshold_m": (
            profile.stagnation_progress_threshold_m
        ),
        "stagnation_min_distance_m": profile.stagnation_min_distance_m,
        "stagnation_escape_distance_m": profile.stagnation_escape_distance_m,
        "stagnation_escape_weight": profile.stagnation_escape_weight,
        "gpu_index": runtime.gpu_index,
        "jax_backend": runtime.backend,
        "jax_devices": [str(device) for device in runtime.devices],
        "environment_device": str(runtime.environment_device),
        "environment_device_mode": settings.env_device,
        "initial_action": initial_action.tolist(),
        "env_config": str(settings.env_config_path),
        "run_config": str(settings.run_config_path),
        "experiment_name": settings.experiment_name,
        "checkpoint_json": (
            str(settings.checkpoint_path)
            if settings.checkpoint_path is not None
            else None
        ),
        "checkpoint_step": settings.checkpoint_step,
        "start_radius_range_m": list(profile.start_radius_range_m),
        "initial_state_overrides": profile.initial_state.model_dump(
            exclude_none=True
        ),
        "target_port": target_port,
        "target_port_choice": (
            profile.target_port.value if profile.target_port is not None else None
        ),
        "target_pose_override": (
            None if profile.target_port is not None else profile.target_pose
        ),
        "rollout_model": profile.rollout_model,
        "model_repo": (
            profile.model_repo if profile.rollout_model == "owm" else None
        ),
        "model_revision": (
            profile.model_revision if profile.rollout_model == "owm" else None
        ),
        "model_simulation_steps_per_step": (
            simulation_steps_per_action
        ),
        "simulation_steps_per_action": simulation_steps_per_action,
        "rollout_scoring": profile.rollout_scoring,
    }


def log_run_header(
    logger: RunLogger,
    settings: RunSettings,
    runtime: RuntimeDevices,
    start: EpisodeStart,
    simulation_steps_per_action: int | None = None,
) -> None:
    """Print the effective scenario, planner, state, and device settings."""
    profile = settings.profile
    logger.log("environment: ISS-Docking-v1")
    logger.log(f"experiment: {settings.experiment_name}")
    logger.log(f"rollout model: {profile.rollout_model}")
    if profile.rollout_model == "owm":
        logger.log(
            f"OWM checkpoint: {profile.model_repo}"
            + (
                f"@{profile.model_revision}"
                if profile.model_revision is not None
                else ""
            )
        )
        logger.log(
            "simulator steps per MPPI action: "
            f"{simulation_steps_per_action or profile.simulation_steps_per_action or 5}"
        )
    logger.log(f"run config: {settings.run_config_path}")
    logger.log(f"reward config: {settings.env_config_path}")
    logger.log(f"start radius range: {profile.start_radius_range_m} m")
    if settings.checkpoint_path is not None:
        logger.log(
            f"starting from checkpoint: {settings.checkpoint_path} "
            f"at step {settings.checkpoint_step}"
        )
    if profile.target_port is not None:
            logger.log(
                f"target port: {profile.target_port.value} "
                f"({docking_port_id(profile.target_port)})"
            )
    elif profile.target_pose is not None:
        logger.log("target: custom pose")
    elif start.target_port is not None:
        logger.log(
            f"target port: {start.target_port} (selected by environment config)"
        )
    else:
        logger.log("target: environment config pose")
    logger.log(f"seed: {profile.seed}")
    logger.log(f"episode step limit: {profile.steps}")
    logger.log(
        f"MPPI: horizon={profile.horizon}, candidates={profile.candidates}, "
        f"temperature={profile.temperature:g}, replan_chunk={profile.chunk}"
    )
    logger.log(
        f"noise std: force={profile.force_std:g} N, "
        f"torque={profile.torque_std:g} Nm; "
        f"distance scale={profile.noise_distance_scale_m:g} m, "
        f"minimum scale={profile.noise_min_scale:g}, "
        f"close-in minimum={profile.noise_close_in_min_scale:g}, "
        f"hold={profile.noise_hold_steps} step(s)"
    )
    logger.log(
        f"stagnation escape: trigger after "
        f"{profile.stagnation_window_steps} step(s) with less than "
        f"{profile.stagnation_progress_threshold_m:g} m progress; "
        f"min range={profile.stagnation_min_distance_m:g} m, "
        f"escape distance={profile.stagnation_escape_distance_m:g} m, "
        f"bonus={profile.stagnation_escape_weight:g}"
    )
    logger.log(
        f"initial relative position="
        f"{np.array2string(start.state[:3], precision=2)} m"
    )
    logger.log(
        "initial relative velocity: "
        f"{np.array2string(start.state[3:6], precision=3)} m/s"
    )
    logger.log(
        "initial body-to-world quaternion: "
        f"{np.array2string(start.state[6:10], precision=4)}"
    )
    logger.log(
        "initial body angular velocity: "
        f"{np.array2string(start.state[10:13], precision=5)} rad/s"
    )
    logger.log(
        f"JAX backend: {runtime.backend}; devices: "
        f"{', '.join(str(device) for device in runtime.devices)}"
    )
    logger.log(
        f"executed environment steps: {runtime.environment_device} "
        f"(mode={settings.env_device})"
    )


def actual_state_log(state: np.ndarray) -> dict[str, list[float]]:
    """Return a readable snapshot of the current simulator state."""
    return {
        "relative_position_m": state[:3].tolist(),
        "relative_velocity_m_s": state[3:6].tolist(),
        "body_to_world_quaternion": state[6:10].tolist(),
        "body_angular_velocity_rad_s": state[10:13].tolist(),
    }


def run_planning_loop(
    env: gym.Env,
    planner: DirectMPPI,
    start: EpisodeStart,
    initial_info: dict[str, Any],
    settings: RunSettings,
    runtime: RuntimeDevices,
    video_writer: Any | None,
    logger: RunLogger,
    reconstruction_video_writer: Any | None = None,
) -> EpisodeResult:
    """Plan, execute each receding-horizon prefix, and collect diagnostics."""
    profile = settings.profile
    state = start.state
    goal_pose = start.goal_pose
    model_action_repeat = planner.simulation_steps_per_action
    if model_action_repeat < 1:
        raise ValueError("model simulation-step repeat must be positive")
    if hasattr(planner.rollout_model, "initialize_context"):
        if start.model_frame is None:
            raise RuntimeError("OWM rollout requires an initial camera frame")
        planner.rollout_model.initialize_context(state, start.model_frame)
    nominal_actions = np.repeat(
        np.asarray(profile.initial_action, dtype=np.float32)[None, :],
        profile.horizon,
        axis=0,
    )
    # Keep planner sampling reproducible without coupling it to Gymnasium reset.
    key = jax.random.PRNGKey(profile.seed)
    plan_logs: list[dict[str, object]] = []
    episode_end: dict[str, object] | None = None
    completed_steps = 0
    info = initial_info
    terminated = False
    truncated = False
    stagnation = StagnationEscapeTracker(
        state[:3],
        goal_pose[:3],
        window_steps=profile.stagnation_window_steps,
        progress_threshold_m=profile.stagnation_progress_threshold_m,
        minimum_distance_m=profile.stagnation_min_distance_m,
        escape_distance_m=profile.stagnation_escape_distance_m,
    )

    while completed_steps < profile.steps:
        key, plan_key = jax.random.split(key)
        escape_anchor = stagnation.escape_anchor
        result: MPPIResult = planner.plan(
            state,
            goal_pose,
            nominal_actions,
            plan_key,
            stagnation_escape_anchor=escape_anchor,
        )
        reconstructed_frames = None
        if reconstruction_video_writer is not None:
            reconstruct_camera = getattr(
                planner.rollout_model, "reconstruct_camera", None
            )
            if reconstruct_camera is None:
                raise TypeError(
                    "OWM reconstruction output requires a rollout model with "
                    "reconstruct_camera()"
                )
            reconstructed_frames = reconstruct_camera(
                state,
                result.actions[: min(profile.chunk, result.actions.shape[0])][
                    None, ...
                ],
            )[0]
        count = min(
            profile.chunk,
            (profile.steps - completed_steps + model_action_repeat - 1)
            // model_action_repeat,
        )
        plan_logs.append(
            {
                "step": completed_steps,
                "actual_state": actual_state_log(state),
                "best_return": float(result.returns.max()),
                "return_min": float(result.returns.min()),
                "return_std": float(result.returns.std()),
                "effective_sample_size": result.effective_sample_size,
                "best_candidate_terms": result.best_candidate_terms,
                "distance_noise_scale": result.distance_noise_scale,
                "noise_scale": result.noise_scale,
                "speed_cap_m_s": result.speed_cap_m_s,
                "predicted_collision_rollouts": (
                    result.predicted_collision_rollouts
                ),
                "collision_resampled": result.collision_resampled,
                "stagnation_escape_active": escape_anchor is not None,
                "force_noise_std_newtons": (
                    profile.force_std * result.noise_scale
                ),
                "torque_noise_std_nm": (
                    profile.torque_std * result.noise_scale
                ),
            }
        )
        state_summary = (
            f"position_m={np.array2string(state[:3], precision=3)}, "
            f"velocity_m_s={np.array2string(state[3:6], precision=4)}, "
            f"quaternion={np.array2string(state[6:10], precision=5)}, "
            "angular_velocity_rad_s="
            f"{np.array2string(state[10:13], precision=6)}"
        )
        term_summary = ", ".join(
            f"{name}={value:+.3g}"
            for name, value in result.best_candidate_terms.items()
        )
        logger.log(
            f"plan at step {completed_steps}: "
            f"best_return={result.returns.max():.6g}, "
            f"noise_scale={result.noise_scale:.3g}, "
            f"distance_noise_scale={result.distance_noise_scale:.3g}, "
            f"speed_cap_m_s={result.speed_cap_m_s:.3g}, "
            f"predicted_collision_rollouts="
            f"{result.predicted_collision_rollouts}, "
            f"collision_resampled={result.collision_resampled}, "
            f"actual_state=[{state_summary}], "
            f"best_candidate_terms=[{term_summary}]"
        )

        for action_index, action in enumerate(result.actions[:count]):
            model_frame = None
            model_frame_step = -1
            repeated_steps = min(
                model_action_repeat, profile.steps - completed_steps
            )
            for _ in range(repeated_steps):
                with jax.default_device(runtime.environment_device):
                    observation, _, terminated, truncated, info = env.step(action)
                state = np.asarray(observation[:13], dtype=np.float32)
                completed_steps += 1
                stagnation_event = stagnation.update(state[:3], goal_pose[:3])
                if stagnation_event is not None:
                    logger.log(
                        f"stagnation escape {stagnation_event} "
                        f"at step {completed_steps}"
                    )
                if video_writer is not None and (
                    completed_steps * (settings.video_fps or env.metadata["render_fps"])
                    // env.metadata["render_fps"]
                    > (completed_steps - 1)
                    * (settings.video_fps or env.metadata["render_fps"])
                    // env.metadata["render_fps"]
                ):
                    model_frame = env.render()
                    model_frame_step = completed_steps
                    video_writer.append_data(model_frame)
                if terminated or truncated:
                    break
            if hasattr(planner.rollout_model, "record_transition"):
                if model_frame is None or model_frame_step != completed_steps:
                    model_frame = env.render()
                planner.rollout_model.record_transition(action, state, model_frame)
            if (
                reconstruction_video_writer is not None
                and reconstructed_frames is not None
                and action_index < len(reconstructed_frames)
            ):
                reconstruction_video_writer.append_data(
                    reconstructed_frames[action_index]
                )
            if terminated or truncated:
                break

        # Shift the unexecuted suffix forward and zero-fill the exposed tail.
        nominal_actions = np.concatenate(
            [
                result.actions[count:],
                np.zeros(
                    (count, env.action_space.shape[0]), dtype=np.float32
                ),
            ],
            axis=0,
        )
        if terminated or truncated:
            episode_end = {
                "step": completed_steps,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "success": info.get("success"),
                "collision": info.get("collision"),
                "escaped": info.get("escaped"),
            }
            logger.log(
                f"episode ended at step {completed_steps}: "
                f"terminated={terminated}, truncated={truncated}, "
                f"success={info.get('success')}"
            )
            break

    return EpisodeResult(
        state=state,
        info=info,
        completed_steps=completed_steps,
        plans=plan_logs,
        episode_end=episode_end,
    )


def log_run_result(logger: RunLogger, result: EpisodeResult) -> bool:
    """Print the final run summary and return the success flag."""
    final_success = result.info.get("success", False)
    logger.log(f"completed: {result.completed_steps} step(s)")
    logger.log(
        f"final relative position: "
        f"{np.array2string(result.state[:3], precision=3)} m"
    )
    logger.log(
        f"final relative velocity: "
        f"{np.array2string(result.state[3:6], precision=3)} m/s"
    )
    logger.log(f"success: {final_success}")
    return final_success


def write_video_sidecar(
    settings: RunSettings,
    cfg: ISSConfig,
    parameters: dict[str, object],
    start: EpisodeStart,
    result: EpisodeResult,
    final_success: bool,
    logger: RunLogger,
    reconstruction_video_path: Path | None = None,
) -> None:
    """Write configuration and episode diagnostics to the selected JSON path."""
    render_path = settings.render_path
    json_path = settings.json_path
    if json_path is None and render_path is not None:
        json_path = render_path.with_suffix(".json")
    if json_path is None:
        return
    run_log = {
        "environment": "ISS-Docking-v1",
        "experiment_name": settings.experiment_name,
        "parameters": parameters,
        "reward_configuration": {
            "weights": cfg.reward_weights.model_dump(mode="json"),
            "shaping": cfg.reward_shaping.model_dump(mode="json"),
            "collision_terminates": cfg.collision_terminates,
        },
        "initial_conditions": start.conditions,
        "plans": result.plans,
        "episode_end": result.episode_end,
        "final_conditions": {
            "completed_steps": result.completed_steps,
            "relative_state": result.state.tolist(),
            "relative_position_m": result.state[:3].tolist(),
            "relative_velocity_m_s": result.state[3:6].tolist(),
            "success": final_success,
        },
        "video": str(render_path) if render_path is not None else None,
        "printed_output": logger.messages,
    }
    if reconstruction_video_path is not None:
        run_log["owm_reconstruction_video"] = str(reconstruction_video_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(run_log, indent=2) + "\n")


def run_experiment(
    settings: RunSettings,
    runtime: RuntimeDevices,
    parser: argparse.ArgumentParser,
    *,
    rollout_model: RolloutModel | BatchedRolloutModel | None = None,
) -> None:
    """Run MPPI with the environment dynamics or an injected rollout model."""
    started_at = time.perf_counter()
    env, cfg = create_environment(settings, runtime, parser)
    video_writer = None
    reconstruction_video_writer = None
    reconstruction_video_path = None
    try:
        if rollout_model is None and settings.profile.rollout_model == "owm":
            from .owm_model import load_owm_rollout, local_model_path

            model_device = (
                f"cuda:{runtime.gpu_index or 0}"
                if runtime.backend == "gpu"
                else "cpu"
            )
            rollout_model = load_owm_rollout(
                local_model_path(settings.profile.model_repo),
                settings.profile.model_revision,
                model_device,
                settings.profile.seed,
            )
        logger = RunLogger()
        try:
            action_std = build_action_std(settings, env)
            initial_action = build_initial_action(settings, env)
        except ValueError as exc:
            parser.error(str(exc))
        video_writer = create_video_writer(env, settings.render_path, settings.video_fps)
        start, initial_info = reset_episode(
            env,
            settings,
            runtime,
            build_reset_options(settings),
            video_writer,
        )
        planner = create_planner(
            env, settings, action_std, rollout_model=rollout_model
        )
        if settings.profile.rollout_model == "owm":
            (
                reconstruction_video_writer,
                reconstruction_video_path,
            ) = create_owm_reconstruction_writer(
                env,
                settings.render_path,
                planner.simulation_steps_per_action,
            )
        parameters = build_run_parameters(
            settings,
            runtime,
            initial_action,
            start.target_port,
            planner.simulation_steps_per_action,
        )
        if settings.render_path is not None:
            parameters["video_fps"] = settings.video_fps or env.metadata["render_fps"]
        log_run_header(
            logger, settings, runtime, start, planner.simulation_steps_per_action
        )
        result = run_planning_loop(
            env,
            planner,
            start,
            initial_info,
            settings,
            runtime,
            video_writer,
            logger,
            reconstruction_video_writer,
        )
        final_success = log_run_result(logger, result)
        parameters["wall_time_seconds"] = time.perf_counter() - started_at
        if settings.render_path is not None:
            logger.log(f"video: {settings.render_path}")
            logger.log(
                f"JSON log: {settings.render_path.with_suffix('.json')}"
            )
            if reconstruction_video_path is not None:
                logger.log(
                    f"OWM reconstructed camera: {reconstruction_video_path}"
                )
        elif settings.json_path is not None:
            logger.log(f"JSON log: {settings.json_path}")
        if settings.render_path is not None or settings.json_path is not None:
            write_video_sidecar(
                settings,
                cfg,
                parameters,
                start,
                result,
                final_success,
                logger,
                reconstruction_video_path,
            )
    finally:
        try:
            if reconstruction_video_writer is not None:
                reconstruction_video_writer.close()
            if video_writer is not None:
                video_writer.close()
        finally:
            env.close()
