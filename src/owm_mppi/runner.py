"""Environment setup, MPPI execution, and run reporting."""

from __future__ import annotations

import argparse
import json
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
from .planner import DirectMPPI, MPPIResult, RolloutModel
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
            render_mode="rgb_array" if settings.render_path is not None else None,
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


def create_video_writer(env: gym.Env, render_path: Path | None) -> Any | None:
    """Create the optional MP4 writer after ensuring its parent directory exists."""
    if render_path is None:
        return None
    render_path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(
        render_path,
        fps=env.metadata["render_fps"],
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=2,
    )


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
    if video_writer is not None:
        video_writer.append_data(env.render())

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
    rollout_model: RolloutModel | None = None,
) -> DirectMPPI:
    """Create a planner with an injected model or the environment dynamics."""
    task_env = env.unwrapped
    profile = settings.profile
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
    )


def build_run_parameters(
    settings: RunSettings,
    runtime: RuntimeDevices,
    initial_action: np.ndarray,
    target_port: str | None,
) -> dict[str, object]:
    """Build the effective configuration recorded in the JSON sidecar."""
    profile = settings.profile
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
    }


def log_run_header(
    logger: RunLogger,
    settings: RunSettings,
    runtime: RuntimeDevices,
    start: EpisodeStart,
) -> None:
    """Print the effective scenario, planner, state, and device settings."""
    profile = settings.profile
    logger.log("environment: ISS-Docking-v1")
    logger.log(f"experiment: {settings.experiment_name}")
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
) -> EpisodeResult:
    """Plan, execute each receding-horizon prefix, and collect diagnostics."""
    profile = settings.profile
    state = start.state
    goal_pose = start.goal_pose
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
        count = min(profile.chunk, profile.steps - completed_steps)
        plan_logs.append(
            {
                "step": completed_steps,
                "actual_state": actual_state_log(state),
                "best_return": float(result.returns.max()),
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

        for action in result.actions[:count]:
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
            if video_writer is not None:
                video_writer.append_data(env.render())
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
) -> None:
    """Write configuration, episode diagnostics, and output beside the video."""
    render_path = settings.render_path
    if render_path is None:
        return
    json_path = render_path.with_suffix(".json")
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
        "video": str(render_path),
        "printed_output": logger.messages,
    }
    json_path.write_text(json.dumps(run_log, indent=2) + "\n", encoding="utf-8")


def run_experiment(
    settings: RunSettings,
    runtime: RuntimeDevices,
    parser: argparse.ArgumentParser,
    *,
    rollout_model: RolloutModel | None = None,
) -> None:
    """Run MPPI with the environment dynamics or an injected rollout model."""
    env, cfg = create_environment(settings, runtime, parser)
    video_writer = None
    try:
        logger = RunLogger()
        try:
            action_std = build_action_std(settings, env)
            initial_action = build_initial_action(settings, env)
        except ValueError as exc:
            parser.error(str(exc))
        video_writer = create_video_writer(env, settings.render_path)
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
        parameters = build_run_parameters(
            settings, runtime, initial_action, start.target_port
        )
        log_run_header(logger, settings, runtime, start)
        result = run_planning_loop(
            env,
            planner,
            start,
            initial_info,
            settings,
            runtime,
            video_writer,
            logger,
        )
        final_success = log_run_result(logger, result)
        if settings.render_path is not None:
            logger.log(f"video: {settings.render_path}")
            logger.log(
                f"JSON log: {settings.render_path.with_suffix('.json')}"
            )
            write_video_sidecar(
                settings,
                cfg,
                parameters,
                start,
                result,
                final_success,
                logger,
            )
    finally:
        try:
            if video_writer is not None:
                video_writer.close()
        finally:
            env.close()
