import json
from pathlib import Path

import pytest

from owm_mppi.cli import load_run_checkpoint, load_run_settings, parse_args
from owm_mppi.experiment import DockingPortChoice


def write_run_log(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "initial_conditions": {
                    "goal_pose": [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]
                },
                "plans": [
                    {
                        "step": 8,
                        "actual_state": {
                            "relative_position_m": [10.0, 20.0, 30.0],
                            "relative_velocity_m_s": [1.0, 2.0, 3.0],
                            "body_to_world_quaternion": [1.0, 0.0, 0.0, 0.0],
                            "body_angular_velocity_rad_s": [0.1, 0.2, 0.3],
                        },
                    }
                ],
                "final_conditions": {
                    "completed_steps": 16,
                    "relative_state": [
                        40.0,
                        50.0,
                        60.0,
                        4.0,
                        5.0,
                        6.0,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.4,
                        0.5,
                        0.6,
                    ],
                },
            }
        ),
        encoding="utf-8",
    )


def test_loads_replan_state_and_target_from_run_log(tmp_path):
    log_path = tmp_path / "run.json"
    write_run_log(log_path)

    checkpoint = load_run_checkpoint(log_path, 8)

    assert checkpoint.initial_state == {
        "position_m": [10.0, 20.0, 30.0],
        "velocity_m_s": [1.0, 2.0, 3.0],
        "attitude_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "angular_velocity_rad_s": [0.1, 0.2, 0.3],
    }
    assert checkpoint.target_pose == (1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0)


def test_loads_final_state_when_selected_step_is_episode_end(tmp_path):
    log_path = tmp_path / "run.json"
    write_run_log(log_path)

    checkpoint = load_run_checkpoint(log_path, 16)

    assert checkpoint.initial_state["position_m"] == [40.0, 50.0, 60.0]
    assert checkpoint.initial_state["velocity_m_s"] == [4.0, 5.0, 6.0]


def test_rejects_unrecorded_checkpoint_step(tmp_path):
    log_path = tmp_path / "run.json"
    write_run_log(log_path)

    with pytest.raises(ValueError, match="step 12 is not recorded"):
        load_run_checkpoint(log_path, 12)


def test_default_run_config_uses_existing_sweep_profile():
    project_root = Path(__file__).resolve().parents[1]
    parser, args = parse_args(project_root, [])

    settings = load_run_settings(args, parser)

    assert settings.run_config_path == (
        project_root / "experiments" / "oracle-multiport-sweep" / "config" / "run.toml"
    )
    assert settings.env_config_path.is_file()


def test_cli_checkpoint_starts_from_saved_state_and_target(tmp_path):
    log_path = tmp_path / "run.json"
    write_run_log(log_path)
    project_root = Path(__file__).resolve().parents[1]
    parser, args = parse_args(
        project_root,
        ["--checkpoint-json", str(log_path), "--checkpoint-step", "8"],
    )

    settings = load_run_settings(args, parser)

    assert settings.profile.initial_state.position_m == (10.0, 20.0, 30.0)
    assert settings.profile.target_port is None
    assert settings.profile.target_pose == (1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0)
    assert settings.checkpoint_path == log_path.resolve()
    assert settings.checkpoint_step == 8


def test_cli_accepts_readable_port_choice():
    project_root = Path(__file__).resolve().parents[1]
    parser, args = parse_args(
        project_root,
        ["--target-port", "unity_nadir"],
    )

    settings = load_run_settings(args, parser)

    assert settings.profile.target_port is DockingPortChoice.UNITY_NADIR


def test_cli_selects_pinned_owm_rollouts_and_native_cadence():
    project_root = Path(__file__).resolve().parents[1]
    parser, args = parse_args(
        project_root,
        [
            "--rollout-model",
            "owm",
            "--model-repo",
            "sislaboratory/owm-wm-coop",
            "--model-revision",
            "checkpoint-sha",
            "--simulation-steps-per-action",
            "5",
        ],
    )

    settings = load_run_settings(args, parser)

    assert settings.profile.rollout_model == "owm"
    assert settings.profile.model_repo == "sislaboratory/owm-wm-coop"
    assert settings.profile.model_revision == "checkpoint-sha"
    assert settings.profile.simulation_steps_per_action == 5


def test_render_without_path_uses_selected_experiment_results():
    project_root = Path(__file__).resolve().parents[1]
    freeze_config = (
        project_root
        / "experiments"
        / "oracle-multiport-sweep"
        / "config"
        / "run.toml"
    )
    parser, args = parse_args(
        project_root,
        [
            "--run-config",
            str(freeze_config),
            "--render",
            "--experiment-name",
            "default-results-location-test",
        ],
    )

    settings = load_run_settings(args, parser)

    assert settings.render_path == (
        project_root
        / "experiments"
        / "oracle-multiport-sweep"
        / "results"
        / "default-results-location-test.mp4"
    )


def test_json_output_without_video_and_existing_output_rejected(tmp_path):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "run.json"
    parser, args = parse_args(root, ["--json-output", str(output)])
    settings = load_run_settings(args, parser)
    assert settings.json_path == output
    assert settings.render_path is None

    output.write_text("{}")
    with pytest.raises(SystemExit):
        load_run_settings(args, parser)
