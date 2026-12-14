import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import ValidationError

from owm_envs.envs.common.config import (
    DockConfig,
    RewardShapingConfig,
    RewardWeights,
)
from owm_envs.envs.common.events import Events
from owm_envs.envs.iss.config import ISSConfig

from owm_mppi.experiment import MPPIExperimentConfig
from owm_mppi.planner import (
    DirectMPPI,
    _distance_noise_scale,
    _overspeed_noise_scale,
    _sample_action_noise,
    _stagnation_escape_bonus,
)


def test_noise_scale_tracks_distance_and_respects_floor_and_ceiling():
    actual = _distance_noise_scale(
        jnp.asarray([0.0, 0.6, 10.0, 20.0, 50.0]),
        distance_scale_m=20.0,
        minimum_scale=0.03,
    )

    np.testing.assert_allclose(actual, [0.03, 0.03, 0.5, 1.0, 1.0])


def test_overspeed_restores_action_exploration_up_to_full_scale():
    actual = _overspeed_noise_scale(
        distance_noise_scale=jnp.asarray([0.3, 0.3, 0.3]),
        speed_m_s=jnp.asarray([0.12, 0.18, 0.24]),
        speed_cap_m_s=jnp.asarray([0.12, 0.12, 0.12]),
    )

    np.testing.assert_allclose(actual, [0.3, 0.65, 1.0])


def test_planner_boosts_noise_when_overspeed_against_scaled_cap():
    class FixedStepDynamics:
        def step(self, state, _action, _goal_pose):
            events = Events(
                collision=jnp.asarray(False),
                docked=jnp.asarray(False),
                escaped=jnp.asarray(False),
            )
            return state, events

    cfg = ISSConfig(
        dock=DockConfig(
            position=(0.0, 0.0, 0.0),
            quaternion=(1.0, 0.0, 0.0, 0.0),
        ),
        reward_weights=RewardWeights(
            position=0.0,
            velocity=0.0,
            attitude=0.0,
            body_rate=0.0,
            collision=0.0,
            dock_success=0.0,
            escape=0.0,
            progress=0.0,
            proximity=0.0,
            alignment=0.0,
            effort=0.0,
            near_position=0.0,
            speed_cap=0.0,
        ),
        reward_shaping=RewardShapingConfig(
            speed_cap_braking_accel_m_s2=0.03,
            speed_cap_max_m_s=0.4,
            speed_cap_far_m_s=1.0,
            speed_cap_far_distance_m=10.0,
            speed_cap_contact_m_s=0.1,
        ),
    )
    planner = DirectMPPI(
        FixedStepDynamics(),
        cfg,
        action_low=np.full(6, -1.0, dtype=np.float32),
        action_high=np.full(6, 1.0, dtype=np.float32),
        horizon=1,
        num_samples=2,
        temperature=0.3,
        action_std=np.ones(6, dtype=np.float32),
    )
    state = np.asarray(
        [6.0, 0.0, 0.0, 0.33, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    result = planner.plan(
        state,
        np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.zeros((1, 6), dtype=np.float32),
        jax.random.PRNGKey(0),
    )

    assert result.distance_noise_scale == pytest.approx(0.3)
    assert result.speed_cap_m_s == pytest.approx(0.19, abs=1e-5)
    assert result.noise_scale == pytest.approx(0.815, abs=1e-2)
    assert result.predicted_collision_rollouts == 0
    assert result.collision_resampled is False

    far_state = state.copy()
    far_state[:3] = [11.0, 0.0, 0.0]
    far_state[3:6] = 0.0
    far_result = planner.plan(
        far_state,
        np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.zeros((1, 6), dtype=np.float32),
        jax.random.PRNGKey(2),
    )
    assert far_result.speed_cap_m_s == pytest.approx(1.0)

    close_in_state = state.copy()
    close_in_state[:3] = [1.0, 0.0, 0.0]
    close_in_state[3:6] = 0.0
    close_in_result = planner.plan(
        close_in_state,
        np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.zeros((1, 6), dtype=np.float32),
        jax.random.PRNGKey(1),
    )
    assert close_in_result.distance_noise_scale == pytest.approx(0.1)
    assert close_in_result.noise_scale == pytest.approx(0.1)


def test_predicted_collision_triggers_full_noise_resample():
    class CollisionOnNonzeroThrustDynamics:
        def step(self, state, action, _goal_pose):
            events = Events(
                collision=jnp.linalg.norm(action[:3]) > 1e-8,
                docked=jnp.asarray(False),
                escaped=jnp.asarray(False),
            )
            return state, events

    cfg = ISSConfig(
        dock=DockConfig(
            position=(0.0, 0.0, 0.0),
            quaternion=(1.0, 0.0, 0.0, 0.0),
        ),
        reward_weights=RewardWeights(
            position=0.0,
            velocity=0.0,
            attitude=0.0,
            body_rate=0.0,
            collision=-1000.0,
            dock_success=0.0,
            escape=0.0,
            progress=0.0,
            proximity=0.0,
            alignment=0.0,
            effort=0.0,
            near_position=0.0,
            speed_cap=0.0,
        ),
        reward_shaping=RewardShapingConfig(
            speed_cap_braking_accel_m_s2=0.03,
            speed_cap_max_m_s=0.4,
            speed_cap_contact_m_s=0.1,
        ),
    )
    planner = DirectMPPI(
        CollisionOnNonzeroThrustDynamics(),
        cfg,
        action_low=np.full(6, -1000.0, dtype=np.float32),
        action_high=np.full(6, 1000.0, dtype=np.float32),
        horizon=1,
        num_samples=8,
        temperature=0.3,
        action_std=np.ones(6, dtype=np.float32),
    )
    state = np.asarray(
        [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    result = planner.plan(
        state,
        np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.zeros((1, 6), dtype=np.float32),
        jax.random.PRNGKey(0),
    )

    assert result.collision_resampled is True
    assert result.noise_scale == pytest.approx(1.0)
    assert result.predicted_collision_rollouts >= 8
    assert result.returns.shape == (16,)


def test_action_noise_is_held_for_configured_steps_including_partial_tail():
    noise = _sample_action_noise(
        jax.random.PRNGKey(0),
        num_samples=3,
        horizon=10,
        action_std=jnp.ones((2,)),
        hold_steps=4,
    )
    values = np.asarray(noise)

    assert values.shape == (3, 10, 2)
    np.testing.assert_array_equal(
        values[:, :4], np.repeat(values[:, 0:1], 4, axis=1)
    )
    np.testing.assert_array_equal(
        values[:, 4:8], np.repeat(values[:, 4:5], 4, axis=1)
    )
    np.testing.assert_array_equal(
        values[:, 8:], np.repeat(values[:, 8:9], 2, axis=1)
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("noise_hold_steps", 0),
        ("noise_distance_scale_m", 0),
        ("noise_min_scale", 0),
        ("noise_min_scale", 1.01),
        ("noise_close_in_min_scale", 0),
        ("noise_close_in_min_scale", 1.01),
        ("stagnation_window_steps", 0),
        ("stagnation_progress_threshold_m", 0),
        ("stagnation_min_distance_m", -1),
        ("stagnation_escape_distance_m", 0),
        ("stagnation_escape_weight", -1),
    ],
)
def test_noise_profile_rejects_invalid_values(field, value):
    with pytest.raises(ValidationError):
        MPPIExperimentConfig(**{field: value})


def test_stagnation_escape_bonus_rewards_safe_displacement_only():
    actual = _stagnation_escape_bonus(
        jnp.asarray(
            [
                [0.5, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
            ]
        ),
        escape_anchor=jnp.zeros((3,)),
        safe_rollouts=jnp.asarray([True, True, False]),
        weight=3.0,
        distance_m=1.0,
    )

    np.testing.assert_allclose(actual, [1.5, 3.0, 0.0])


@pytest.mark.parametrize(("collision", "expected_bonus"), [(False, 0.6), (True, 0.0)])
def test_planner_escape_bonus_is_jitted_and_suppressed_on_collision(
    collision, expected_bonus
):
    class FixedStepDynamics:
        def step(self, state, _action, _goal_pose):
            next_state = state.at[0].add(0.1)
            events = Events(
                collision=jnp.asarray(collision),
                docked=jnp.asarray(False),
                escaped=jnp.asarray(False),
            )
            return next_state, events

    weights = RewardWeights(
        position=0.0,
        velocity=0.0,
        attitude=0.0,
        body_rate=0.0,
        collision=-1000.0,
        dock_success=0.0,
        escape=0.0,
        progress=0.0,
        proximity=0.0,
        alignment=0.0,
        effort=0.0,
        near_position=0.0,
        speed_cap=0.0,
    )
    cfg = ISSConfig(
        dock=DockConfig(
            position=(0.0, 0.0, 0.0),
            quaternion=(1.0, 0.0, 0.0, 0.0),
        ),
        reward_weights=weights,
    )
    planner = DirectMPPI(
        FixedStepDynamics(),
        cfg,
        action_low=np.full(6, -1.0, dtype=np.float32),
        action_high=np.full(6, 1.0, dtype=np.float32),
        horizon=2,
        num_samples=2,
        temperature=0.3,
        action_std=np.zeros(6, dtype=np.float32),
        stagnation_escape_distance_m=1.0,
        stagnation_escape_weight=3.0,
    )
    state = np.asarray(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    result = planner.plan(
        state,
        np.asarray([10.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.zeros((2, 6), dtype=np.float32),
        jax.random.PRNGKey(0),
        stagnation_escape_anchor=state[:3],
    )

    assert result.best_candidate_terms["stagnation_escape"] == pytest.approx(
        expected_bonus
    )
    assert result.distance_noise_scale == pytest.approx(0.5)
    assert result.noise_scale == pytest.approx(1.0 if collision else 0.5)
    assert result.collision_resampled is collision
    assert result.predicted_collision_rollouts == (4 if collision else 0)
    assert result.speed_cap_m_s > 0.0
