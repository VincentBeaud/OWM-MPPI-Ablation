import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from owm_envs.envs.iss.config import ISSConfig

from owm_mppi import runner
from owm_mppi.cli import RunSettings
from owm_mppi.experiment import (
    DockingPortChoice,
    MPPIExperimentConfig,
    docking_port_id,
)
from owm_mppi.runtime import RuntimeDevices


def test_stagnation_escape_activates_then_clears_after_displacement():
    tracker = runner.StagnationEscapeTracker(
        np.asarray([0.0, 0.0, 0.0]),
        np.asarray([10.0, 0.0, 0.0]),
        window_steps=3,
        progress_threshold_m=0.25,
        minimum_distance_m=5.0,
        escape_distance_m=1.0,
    )
    position = np.asarray([0.0, 0.0, 0.0])
    goal = np.asarray([10.0, 0.0, 0.0])

    assert tracker.update(position, goal) is None
    assert tracker.update(position, goal) is None
    assert tracker.update(position, goal) == "activated"
    np.testing.assert_array_equal(tracker.escape_anchor, position)
    assert tracker.update(np.asarray([0.0, 0.5, 0.0]), goal) is None
    assert tracker.update(np.asarray([0.0, 1.0, 0.0]), goal) == "cleared"
    assert tracker.escape_anchor is None


def test_stagnation_escape_resets_on_progress_and_is_disabled_near_port():
    tracker = runner.StagnationEscapeTracker(
        np.asarray([0.0, 0.0, 0.0]),
        np.asarray([10.0, 0.0, 0.0]),
        window_steps=2,
        progress_threshold_m=0.25,
        minimum_distance_m=5.0,
        escape_distance_m=1.0,
    )
    goal = np.asarray([10.0, 0.0, 0.0])

    assert tracker.update(np.asarray([0.0, 0.0, 0.0]), goal) is None
    assert tracker.update(np.asarray([0.3, 0.0, 0.0]), goal) is None
    assert tracker.update(np.asarray([0.3, 0.0, 0.0]), goal) is None
    assert tracker.update(np.asarray([0.3, 0.0, 0.0]), goal) == "activated"

    near_port = np.asarray([6.0, 0.0, 0.0])
    assert tracker.update(near_port, goal) == "cleared"
    for _ in range(5):
        assert tracker.update(near_port, goal) is None


def test_create_environment_uses_profile_steps_as_environment_limit(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    captured = {}
    fake_env = object()

    def fake_make(env_id, *, cfg, render_mode):
        captured["env_id"] = env_id
        captured["cfg"] = cfg
        captured["render_mode"] = render_mode
        return fake_env

    monkeypatch.setattr(runner.gym, "make", fake_make)
    cpu = jax.devices("cpu")[0]
    settings = RunSettings(
        profile=MPPIExperimentConfig(steps=20_000, target_port=None),
        run_config_path=root / "run.toml",
        env_config_path=(
            root
            / "experiments"
            / "oracle-multiport-sweep"
            / "config"
            / "reward.toml"
        ),
        experiment_name="step-limit-test",
        render_path=None,
        env_device="cpu",
    )
    runtime = RuntimeDevices(
        gpu_index=None,
        devices=[cpu],
        backend="cpu",
        environment_device=cpu,
    )

    env, cfg = runner.create_environment(
        settings, runtime, argparse.ArgumentParser()
    )
    expected_cfg = ISSConfig.load(settings.env_config_path)

    assert env is fake_env
    assert cfg.max_steps == 20_000
    assert captured["cfg"].max_steps == 20_000
    assert cfg.reward_weights == expected_cfg.reward_weights
    assert cfg.reward_shaping == expected_cfg.reward_shaping


def test_sweep_profile_configures_stagnation_and_close_in_noise():
    root = Path(__file__).resolve().parents[1]
    profile = MPPIExperimentConfig.from_toml(
        root
        / "experiments"
        / "oracle-multiport-sweep"
        / "config"
        / "run.toml"
    )

    assert profile.stagnation_window_steps == 200
    assert profile.stagnation_escape_weight == 3.0
    assert profile.noise_close_in_min_scale == 0.1
    assert profile.target_port is DockingPortChoice.HARMONY_FORWARD_PMA2


@pytest.mark.parametrize(
    ("choice", "canonical_id"),
    [
        ("harmony_forward_pma2", "harmony_fwd_pma2"),
        ("harmony_zenith", "harmony_zenith_cbm"),
        ("harmony_nadir", "harmony_nadir_cbm"),
        ("zvezda_aft", "zvezda_aft"),
        ("poisk_zenith", "poisk_zenith"),
        ("pirs_nadir", "pirs_nadir"),
        ("rassvet_nadir", "rassvet_nadir"),
        ("unity_nadir", "unity_nadir_cbm"),
    ],
)
def test_readable_port_choices_map_to_environment_ids(choice, canonical_id):
    profile = MPPIExperimentConfig(target_port=choice)
    assert docking_port_id(profile.target_port) == canonical_id


def test_port_choice_accepts_legacy_environment_id():
    profile = MPPIExperimentConfig(target_port="harmony_fwd_pma2")
    assert profile.target_port is DockingPortChoice.HARMONY_FORWARD_PMA2


def test_invalid_port_choice_is_rejected():
    with pytest.raises(ValueError):
        MPPIExperimentConfig(target_port="unknown_port")


def test_create_planner_accepts_an_injected_rollout_model(monkeypatch):
    captured = {}
    custom_model = object()

    class PlannerFactory:
        def __init__(self, rollout_model, *_args, **_kwargs):
            captured["rollout_model"] = rollout_model

    monkeypatch.setattr(runner, "DirectMPPI", PlannerFactory)
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(dynamics=object(), cfg=ISSConfig()),
        action_space=SimpleNamespace(
            low=np.full(6, -1.0, dtype=np.float32),
            high=np.full(6, 1.0, dtype=np.float32),
        ),
    )
    settings = RunSettings(
        profile=MPPIExperimentConfig(),
        run_config_path=Path("run.toml"),
        env_config_path=Path("reward.toml"),
        experiment_name="model-injection-test",
        render_path=None,
        env_device="cpu",
    )

    runner.create_planner(
        env,
        settings,
        np.ones(6, dtype=np.float32),
        rollout_model=custom_model,
    )

    assert captured["rollout_model"] is custom_model


def test_planning_loop_executes_each_action_for_configured_repeat_count():
    class FakeEnvironment:
        action_space = SimpleNamespace(shape=(6,))

        def __init__(self):
            self.steps = 0

        def step(self, action):
            assert action.shape == (6,)
            self.steps += 1
            return state, 0.0, False, False, {"success": False}

    class FakePlanner:
        simulation_steps_per_action = 5
        rollout_model = object()

        def plan(self, *_args, **_kwargs):
            return runner.MPPIResult(
                actions=np.zeros((2, 6), dtype=np.float32),
                returns=np.zeros(2, dtype=np.float32),
                effective_sample_size=1.0,
                best_candidate_terms={},
                distance_noise_scale=1.0,
                noise_scale=1.0,
                speed_cap_m_s=1.0,
                predicted_collision_rollouts=0,
                collision_resampled=False,
            )

    state = np.asarray(
        [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    env = FakeEnvironment()
    cpu = jax.devices("cpu")[0]
    settings = RunSettings(
        profile=MPPIExperimentConfig(
            steps=12,
            horizon=2,
            chunk=2,
            target_port=None,
        ),
        run_config_path=Path("run.toml"),
        env_config_path=Path("reward.toml"),
        experiment_name="action-repeat-test",
        render_path=None,
        env_device="cpu",
    )
    runtime = RuntimeDevices(
        gpu_index=None,
        devices=[cpu],
        backend="cpu",
        environment_device=cpu,
    )
    start = runner.EpisodeStart(
        state=state,
        goal_pose=np.asarray(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32
        ),
        target_port=None,
        conditions={},
    )

    result = runner.run_planning_loop(
        env,
        FakePlanner(),
        start,
        {"success": False},
        settings,
        runtime,
        None,
        runner.RunLogger(),
    )

    assert env.steps == 12
    assert result.completed_steps == 12


def test_reduced_video_fps_keeps_model_context_on_action_boundaries():
    class FakeEnvironment:
        action_space = SimpleNamespace(shape=(6,))
        metadata = {"render_fps": 20}

        def __init__(self):
            self.steps = 0

        def step(self, action):
            self.steps += 1
            observation = state.copy()
            observation[0] = self.steps
            return observation, 0.0, False, False, {"success": False}

        def render(self):
            return self.steps

    class FakeModel:
        def __init__(self):
            self.transitions = []

        def initialize_context(self, *_args):
            pass

        def record_transition(self, action, observation, frame):
            self.transitions.append((observation[0], frame))

    class FakePlanner:
        simulation_steps_per_action = 5

        def __init__(self):
            self.rollout_model = FakeModel()

        def plan(self, *_args, **_kwargs):
            return runner.MPPIResult(
                actions=np.zeros((2, 6), dtype=np.float32),
                returns=np.zeros(2, dtype=np.float32),
                effective_sample_size=1.0,
                best_candidate_terms={},
                distance_noise_scale=1.0,
                noise_scale=1.0,
                speed_cap_m_s=1.0,
                predicted_collision_rollouts=0,
                collision_resampled=False,
            )

    state = np.array([10, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    env = FakeEnvironment()
    planner = FakePlanner()
    frames = []
    writer = SimpleNamespace(append_data=frames.append)
    cpu = jax.devices("cpu")[0]
    settings = RunSettings(
        profile=MPPIExperimentConfig(steps=10, horizon=2, chunk=2, target_port=None),
        run_config_path=Path("run.toml"),
        env_config_path=Path("reward.toml"),
        experiment_name="video-fps-test",
        render_path=Path("video.mp4"),
        env_device="cpu",
        video_fps=3,
    )
    runtime = RuntimeDevices(None, [cpu], "cpu", cpu)
    start = runner.EpisodeStart(state, np.zeros(7), None, {}, 0)

    runner.run_planning_loop(
        env, planner, start, {"success": False}, settings, runtime, writer, runner.RunLogger()
    )

    assert frames == [7]
    assert planner.rollout_model.transitions == [(5, 5), (10, 10)]


def test_video_writer_rejects_frame_rate_above_simulator_rate(tmp_path):
    env = SimpleNamespace(metadata={"render_fps": 20})
    with pytest.raises(ValueError, match="video frame rate"):
        runner.create_video_writer(env, tmp_path / "video.mp4", 21)


def test_json_output_is_saved_without_video_and_not_overwritten(tmp_path):
    settings = RunSettings(
        profile=MPPIExperimentConfig(),
        run_config_path=Path("run.toml"),
        env_config_path=Path("reward.toml"),
        experiment_name="json-test",
        render_path=None,
        json_path=tmp_path / "results" / "run.json",
        env_device="cpu",
    )
    state = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    start = runner.EpisodeStart(state, np.zeros(7), None, {}, None)
    result = runner.EpisodeResult(state, {"success": False}, 0, [], None)

    runner.write_video_sidecar(
        settings, ISSConfig(), {}, start, result, False, runner.RunLogger()
    )
    saved = json.loads(settings.json_path.read_text())
    assert saved["video"] is None
    assert saved["final_conditions"]["success"] is False
    with pytest.raises(FileExistsError):
        runner.write_video_sidecar(
            settings, ISSConfig(), {}, start, result, False, runner.RunLogger()
        )
