from types import SimpleNamespace

import numpy as np
import pytest

try:
    import torch
except ImportError:
    torch = None

import jax
import jax.numpy as jnp
from owm_envs.envs.common.config import RewardWeights
from owm_envs.envs.common.events import Events
from owm_envs.envs.iss.config import ISSConfig

from owm_mppi.owm_model import OWMModelRollout
from owm_mppi.planner import DirectMPPI
from owm_mppi.runner import create_planner


class IdentityNormalizer:
    def norm_obs(self, value):
        return value

    def norm_act(self, value):
        return value

    def denorm_obs(self, value):
        return value


class RecordingModel:
    layout = [("proprio", 1), ("image", 32)]

    def imagine_shared(
        self, context, actions, *, horizon, K, heads, norm
    ):
        self.context = context
        self.actions = actions
        self.horizon = horizon
        self.K = K
        self.heads = heads
        self.norm = norm
        return {
            "proprio": torch.zeros((K, horizon, 13), device=actions.device),
            "image": torch.full(
                (K, horizon, 128, 128, 3),
                0.5,
                device=actions.device,
            ),
        }


def _adapter():
    model_config = SimpleNamespace(
        data=SimpleNamespace(P=8, subsample=5),
        model=SimpleNamespace(
            modalities=[SimpleNamespace(name="image", img_size=128)]
        ),
    )
    model = RecordingModel()
    return (
        OWMModelRollout(
            model, IdentityNormalizer(), model_config, "cpu"
        ),
        model,
    )


@pytest.mark.skipif(torch is None, reason="torch is optional for simulator-only runs")
def test_owm_batches_candidates_with_context_frames_and_action_history():
    rollout, model = _adapter()
    initial_state = np.arange(13, dtype=np.float32)
    image = np.zeros((32, 64, 3), dtype=np.uint8)
    rollout.initialize_context(initial_state, image)
    next_state = initial_state + 1
    action = np.full(6, 0.25, dtype=np.float32)
    rollout.record_transition(action, next_state, image)

    candidates = np.full((4, 3, 6), 0.1, dtype=np.float32)
    predictions = rollout.rollout_candidates(
        next_state, candidates, np.zeros(7, dtype=np.float32)
    )

    assert predictions.shape == (4, 3, 13)
    assert model.context["proprio"].shape == (1, 2, 13)
    assert model.context["image"].shape == (1, 2, 128, 128, 3)
    assert model.actions.shape == (4, 4, 6)
    torch.testing.assert_close(
        model.actions[:, 0], torch.full((4, 6), 1.25)
    )
    torch.testing.assert_close(
        model.actions[:, 1:], torch.full((4, 3, 6), 0.5)
    )
    assert model.K == 4
    assert model.heads == ["proprio"]
    np.testing.assert_array_equal(candidates, np.full_like(candidates, 0.1))

    reconstructed = rollout.reconstruct_camera(
        next_state, candidates[:, :2]
    )
    assert reconstructed.shape == (4, 2, 128, 128, 3)
    assert reconstructed.dtype == np.uint8
    np.testing.assert_array_equal(reconstructed, np.full_like(reconstructed, 128))
    assert model.heads == ["image"]


@pytest.mark.skipif(torch is None, reason="torch is optional for simulator-only runs")
def test_owm_rejects_context_misalignment_and_bad_model_state_shape():
    rollout, _ = _adapter()
    state = np.zeros(13, dtype=np.float32)
    rollout.initialize_context(state, np.zeros((128, 128, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="does not match"):
        rollout.rollout_candidates(
            np.ones(13, dtype=np.float32),
            np.zeros((2, 1, 6), dtype=np.float32),
            np.zeros(7, dtype=np.float32),
        )


def test_planner_scores_batched_owm_trajectories_with_shared_task_events():
    class FixedTrajectoryModel:
        def rollout_candidates(self, state, actions, _goal_pose):
            return np.broadcast_to(
                state, (actions.shape[0], actions.shape[1], 13)
            ).copy()

    planner = DirectMPPI(
        FixedTrajectoryModel(),
        ISSConfig(),
        action_low=np.full(6, -1.0, dtype=np.float32),
        action_high=np.full(6, 1.0, dtype=np.float32),
        horizon=2,
        num_samples=3,
        temperature=0.3,
        action_std=np.zeros(6, dtype=np.float32),
        simulation_steps_per_action=5,
    )
    state = np.asarray(
        [100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    goal = np.asarray(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32
    )

    result = planner.plan(
        state,
        goal,
        np.zeros((2, 6), dtype=np.float32),
        jax.random.PRNGKey(0),
    )

    assert result.returns.shape == (3,)
    assert np.all(np.isfinite(result.returns))


def test_owm_action_cadence_must_match_checkpoint_subsample():
    settings = SimpleNamespace(
        profile=SimpleNamespace(
            rollout_model="owm", simulation_steps_per_action=4
        )
    )
    env = SimpleNamespace(unwrapped=object())
    model = SimpleNamespace(simulation_steps_per_model_step=5)

    with pytest.raises(ValueError, match="must match the checkpoint subsample"):
        create_planner(env, settings, np.zeros(6), rollout_model=model)


def test_matched_endpoint_scoring_matches_identical_batched_predictions():
    class StepModel:
        def step(self, state, _action, _goal):
            return state.at[0].add(-0.015625), Events(
                collision=jnp.asarray(False),
                docked=jnp.asarray(False),
                escaped=jnp.asarray(False),
            )

    class BatchedModel:
        def rollout_candidates(self, state, actions, _goal):
            states = np.broadcast_to(
                state, (actions.shape[0], actions.shape[1], 13)
            ).copy()
            states[:, :, 0] -= 0.078125 * np.arange(1, actions.shape[1] + 1)
            return states

    kwargs = dict(
        cfg=ISSConfig(reward_weights=RewardWeights(progress=-100.0)),
        action_low=np.full(6, -1.0, dtype=np.float32),
        action_high=np.full(6, 1.0, dtype=np.float32),
        horizon=2,
        num_samples=2,
        action_std=np.zeros(6, dtype=np.float32),
        simulation_steps_per_action=5,
    )
    direct = DirectMPPI(StepModel(), rollout_scoring="matched_endpoint", **kwargs)
    batched = DirectMPPI(BatchedModel(), rollout_scoring="matched_endpoint", **kwargs)
    per_step = DirectMPPI(StepModel(), **kwargs)
    state = np.array([100, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    goal = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
    actions = np.zeros((2, 6), dtype=np.float32)
    key = jax.random.PRNGKey(0)

    oracle_result = direct.plan(state, goal, actions, key)
    model_result = batched.plan(state, goal, actions, key)
    per_step_result = per_step.plan(state, goal, actions, key)

    np.testing.assert_allclose(oracle_result.returns, model_result.returns, rtol=1e-5)
    assert model_result.best_candidate_terms["progress"] > 0
    assert model_result.best_candidate_terms["progress"] == pytest.approx(
        per_step_result.best_candidate_terms["progress"], rel=1e-4, abs=1e-5
    )

