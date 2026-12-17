"""MPPI planning against a JAX-compatible docking rollout model.

Each planning call samples action sequences around a nominal plan, rolls them
through the rollout model, and returns their reward-weighted average.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from owm_envs.envs.iss.config import ISSConfig
from owm_envs.envs.common.events import EventChecker, Events
from owm_envs.envs.common.reward import (
    DockingRewardTerms,
    docking_speed_cap_m_s,
    docking_reward_terms,
)


class RolloutModel(Protocol):
    """JAX-compatible one-step state and event model used by MPPI rollouts.

    A learned-model adapter should return the canonical 13-value docking state
    and use the shared task event checker for collision, docking, and escape.
    """

    def step(
        self,
        state: jax.Array,
        action: jax.Array,
        goal_pose: jax.Array,
    ) -> tuple[jax.Array, Events]: ...


class BatchedRolloutModel(Protocol):
    """Non-JAX model that predicts complete candidate trajectories in batches."""

    def rollout_candidates(
        self,
        state: np.ndarray,
        action_sequences: np.ndarray,
        goal_pose: np.ndarray,
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class MPPIResult:
    """Weighted plan update plus per-candidate scores and weight concentration.

    ``effective_sample_size`` ranges from 1 (one candidate dominates) to the
    number of candidates (all contribute equally). ``distance_noise_scale`` is
    the nominal range-based scale; ``noise_scale`` includes any overspeed
    exploration boost.
    """

    actions: np.ndarray
    returns: np.ndarray
    effective_sample_size: float
    best_candidate_terms: dict[str, float]
    distance_noise_scale: float
    noise_scale: float
    speed_cap_m_s: float
    predicted_collision_rollouts: int
    collision_resampled: bool


def _sample_action_noise(
    key: jax.Array,
    num_samples: int,
    horizon: int,
    action_std: jnp.ndarray,
    hold_steps: int,
) -> jnp.ndarray:
    """Sample per-candidate perturbations and hold each for ``hold_steps``."""
    block_count = (horizon + hold_steps - 1) // hold_steps
    block_noise = jax.random.normal(
        key, (num_samples, block_count, action_std.shape[0])
    )
    block_noise = block_noise * action_std[None, None, :]
    return jnp.repeat(block_noise, hold_steps, axis=1)[:, :horizon, :]


def _distance_noise_scale(
    distance_m: jnp.ndarray,
    distance_scale_m: float,
    minimum_scale: float,
) -> jnp.ndarray:
    """Reduce exploration with range, bounded by configured scale limits."""
    return jnp.clip(distance_m / distance_scale_m, minimum_scale, 1.0)


def _overspeed_noise_scale(
    distance_noise_scale: jnp.ndarray,
    speed_m_s: jnp.ndarray,
    speed_cap_m_s: jnp.ndarray,
) -> jnp.ndarray:
    """Restore exploration as needed to find controls that reduce overspeed."""
    overspeed_fraction = jnp.clip(
        (speed_m_s - speed_cap_m_s) / jnp.maximum(speed_cap_m_s, 1e-6),
        0.0,
        1.0,
    )
    return distance_noise_scale + (
        1.0 - distance_noise_scale
    ) * overspeed_fraction


def _stagnation_escape_bonus(
    final_positions: jnp.ndarray,
    escape_anchor: jnp.ndarray,
    safe_rollouts: jnp.ndarray,
    weight: float,
    distance_m: float,
) -> jnp.ndarray:
    """Reward bounded displacement from a stalled state, but never a collision."""
    displacement = jnp.linalg.norm(final_positions - escape_anchor[None, :], axis=1)
    fraction = jnp.clip(displacement / distance_m, 0.0, 1.0)
    return weight * fraction * safe_rollouts.astype(jnp.float32)


class DirectMPPI:
    """Sample and score ISS action sequences using an injected rollout model.

    Actions have shape ``(horizon, 6)``: three body-frame forces followed by
    three body-frame torques. Rollouts use the same event checks and reward as
    the Gymnasium environment. The default rollout model is the direct ISS
    simulator; a learned model can be injected through the same transition
    contract. For candidate ``k``, the score is the
    undiscounted return ``R_k = sum_t r_t``, where each ``r_t`` is
    ``docking_reward(next_state, action, events, cfg, goal_pose, state)``.
    The planner maximizes this return; there is no separate MPPI loss
    function. The reward's terms live in ``owm_envs.envs.common.reward`` and
    their weights and shaping scales come from ``ISSConfig``. Its speed cap
    tightens with the range-based exploration scale, and overspeed restores
    sampling noise so corrective actions remain discoverable. Exploration has
    a configurable floor inside the reward's near-position range.

    Candidate weights are ``softmax(R_k / temperature)`` and the updated
    sequence is their weighted action-sequence mean. This is the score and
    update described in the paper's MPPI equation. This implementation does
    not load or train a learned model itself.
    """

    def __init__(
        self,
        rollout_model: RolloutModel | BatchedRolloutModel,
        cfg: ISSConfig,
        action_low: np.ndarray,
        action_high: np.ndarray,
        *,
        horizon: int = 64,
        num_samples: int = 128,
        temperature: float = 0.3,
        action_std: np.ndarray,
        noise_hold_steps: int = 1,
        noise_distance_scale_m: float = 20.0,
        noise_min_scale: float = 0.03,
        noise_close_in_min_scale: float = 0.1,
        stagnation_escape_distance_m: float = 1.0,
        stagnation_escape_weight: float = 3.0,
        simulation_steps_per_action: int = 1,
        rollout_scoring: Literal["standard", "matched_endpoint"] = "standard",
    ):
        """Create a planner.

        ``action_std`` gives the independent Gaussian perturbation scale for
        each action channel; its shape must match the environment's action
        vector.
        """
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        if num_samples < 1:
            raise ValueError("num_samples must be at least 1")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if noise_hold_steps < 1:
            raise ValueError("noise_hold_steps must be at least 1")
        if simulation_steps_per_action < 1:
            raise ValueError("simulation_steps_per_action must be at least 1")
        if rollout_scoring not in ("standard", "matched_endpoint"):
            raise ValueError("invalid rollout scoring mode")
        if not np.isfinite(noise_distance_scale_m) or noise_distance_scale_m <= 0:
            raise ValueError("noise_distance_scale_m must be finite and positive")
        if not np.isfinite(noise_min_scale) or not 0 < noise_min_scale <= 1:
            raise ValueError("noise_min_scale must be in the interval (0, 1]")
        if (
            not np.isfinite(noise_close_in_min_scale)
            or not 0 < noise_close_in_min_scale <= 1
        ):
            raise ValueError("noise_close_in_min_scale must be in the interval (0, 1]")
        if (
            not np.isfinite(stagnation_escape_distance_m)
            or stagnation_escape_distance_m <= 0
        ):
            raise ValueError(
                "stagnation_escape_distance_m must be finite and positive"
            )
        if (
            not np.isfinite(stagnation_escape_weight)
            or stagnation_escape_weight < 0
        ):
            raise ValueError(
                "stagnation_escape_weight must be finite and non-negative"
            )

        low = np.asarray(action_low, dtype=np.float32)
        high = np.asarray(action_high, dtype=np.float32)
        std = np.asarray(action_std, dtype=np.float32)
        if low.ndim != 1 or high.shape != low.shape or std.shape != low.shape:
            raise ValueError("action bounds and standard deviations must be matching vectors")
        if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
            raise ValueError("action bounds must be finite")
        if np.any(low >= high):
            raise ValueError("each action lower bound must be below its upper bound")
        if not np.all(np.isfinite(std)) or np.any(std < 0):
            raise ValueError("action standard deviations must be finite and non-negative")

        self.horizon = horizon
        self.num_samples = num_samples
        self.temperature = float(temperature)
        self.rollout_model = rollout_model
        self.cfg = cfg
        self.simulation_steps_per_action = simulation_steps_per_action
        self.rollout_scoring = rollout_scoring
        self.noise_hold_steps = noise_hold_steps
        self.noise_distance_scale_m = float(noise_distance_scale_m)
        self.noise_min_scale = float(noise_min_scale)
        self.noise_close_in_min_scale = float(noise_close_in_min_scale)
        self.stagnation_escape_distance_m = float(stagnation_escape_distance_m)
        self.stagnation_escape_weight = float(stagnation_escape_weight)
        self.action_dim = low.size
        self._low = jnp.asarray(low)
        self._high = jnp.asarray(high)
        self._std = jnp.asarray(std)

        # A single scan scores one candidate sequence; vmap evaluates all
        # candidates together so the simulator can batch their rollouts.
        def score_sequence(initial_state, actions, goal_pose, speed_cap_scale):
            def advance(carry, action):
                def repeat_step(carry, _):
                    (
                        state,
                        total_return,
                        done,
                        total_terms,
                        escape_safe,
                        collision_seen,
                    ) = carry
                    next_state, events = rollout_model.step(
                        state, action, goal_pose
                    )
                    reward_terms = docking_reward_terms(
                        next_state,
                        action,
                        events,
                        cfg,
                        goal_pose,
                        state,
                        speed_cap_scale=speed_cap_scale,
                    )
                    reward = reward_terms.total()
                    term_values = jnp.asarray(
                        jnp.stack(reward_terms), dtype=jnp.float32
                    )
                    terminated = (
                        (events.collision & cfg.collision_terminates)
                        | events.docked
                        | events.escaped
                    )
                    escape_safe = (
                        escape_safe
                        & ~events.collision
                        & ~events.docked
                        & ~events.escaped
                    )
                    collision_seen = collision_seen | (~done & events.collision)
                    total_return = total_return + jnp.where(
                        done, 0.0, reward
                    )
                    total_terms = total_terms + jnp.where(
                        done, jnp.zeros_like(term_values), term_values
                    )
                    state = jnp.where(done, state, next_state)
                    return (
                        state,
                        total_return,
                        done | terminated,
                        total_terms,
                        escape_safe,
                        collision_seen,
                    ), None

                return jax.lax.scan(
                    repeat_step,
                    carry,
                    xs=None,
                    length=simulation_steps_per_action,
                )

            initial = (
                initial_state.astype(jnp.float32),
                jnp.float32(0.0),
                jnp.bool_(False),
                jnp.zeros((len(DockingRewardTerms._fields),), dtype=jnp.float32),
                jnp.bool_(True),
                jnp.bool_(False),
            )
            (
                final_state,
                total_return,
                _,
                total_terms,
                escape_safe,
                collision_seen,
            ), _ = jax.lax.scan(advance, initial, actions)
            return (
                total_return,
                total_terms,
                final_state,
                escape_safe,
                collision_seen,
            )

        self._score_candidates = jax.jit(
            jax.vmap(score_sequence, in_axes=(None, 0, None, None))
        )

        event_checker = EventChecker(cfg)
        model_step_repeat = simulation_steps_per_action

        def score_model_sequence(
            initial_state, actions, predicted_states, goal_pose, speed_cap_scale
        ):
            def advance(carry, inputs):
                (
                    state,
                    total_return,
                    done,
                    total_terms,
                    escape_safe,
                    collision_seen,
                ) = carry
                action, next_state = inputs
                events = event_checker.events(state, next_state, goal_pose)
                reward_terms = docking_reward_terms(
                    next_state,
                    action,
                    events,
                    cfg,
                    goal_pose,
                    state,
                    speed_cap_scale=speed_cap_scale,
                )
                term_values = jnp.asarray(
                    jnp.stack(reward_terms), dtype=jnp.float32
                )
                if model_step_repeat > 1:
                    term_values = term_values.at[:10].multiply(model_step_repeat)
                    progress_index = DockingRewardTerms._fields.index("progress")
                    term_values = term_values.at[progress_index].set(
                        reward_terms.progress
                    )
                reward = jnp.sum(term_values)
                terminated = (
                    (events.collision & cfg.collision_terminates)
                    | events.docked
                    | events.escaped
                )
                escape_safe = (
                    escape_safe
                    & ~events.collision
                    & ~events.docked
                    & ~events.escaped
                )
                collision_seen = collision_seen | (~done & events.collision)
                total_return = total_return + jnp.where(done, 0.0, reward)
                total_terms = total_terms + jnp.where(
                    done, jnp.zeros_like(term_values), term_values
                )
                state = jnp.where(done, state, next_state)
                return (
                    state,
                    total_return,
                    done | terminated,
                    total_terms,
                    escape_safe,
                    collision_seen,
                ), None

            initial = (
                initial_state.astype(jnp.float32),
                jnp.float32(0.0),
                jnp.bool_(False),
                jnp.zeros((len(DockingRewardTerms._fields),), dtype=jnp.float32),
                jnp.bool_(True),
                jnp.bool_(False),
            )
            (
                final_state,
                total_return,
                _,
                total_terms,
                escape_safe,
                collision_seen,
            ), _ = jax.lax.scan(advance, initial, (actions, predicted_states))
            return (
                total_return,
                total_terms,
                final_state,
                escape_safe,
                collision_seen,
            )

        self._score_model_candidates = jax.jit(
            jax.vmap(score_model_sequence, in_axes=(None, 0, 0, None, None))
        )

        if rollout_scoring == "matched_endpoint" and hasattr(rollout_model, "step"):
            def predict_endpoints(initial_state, actions, goal_pose):
                def advance(state, action):
                    def repeat_step(current, _):
                        next_state, _ = rollout_model.step(current, action, goal_pose)
                        return next_state, None

                    next_state, _ = jax.lax.scan(
                        repeat_step, state, xs=None, length=simulation_steps_per_action
                    )
                    return next_state, next_state

                _, predicted = jax.lax.scan(advance, initial_state, actions)
                return predicted

            def score_endpoint_sequence(initial_state, actions, goal_pose, speed_cap_scale):
                predicted = predict_endpoints(initial_state, actions, goal_pose)
                return score_model_sequence(
                    initial_state, actions, predicted, goal_pose, speed_cap_scale
                )

            self._score_endpoint_candidates = jax.jit(
                jax.vmap(score_endpoint_sequence, in_axes=(None, 0, None, None))
            )

    def plan(
        self,
        state: np.ndarray,
        goal_pose: np.ndarray,
        nominal_actions: np.ndarray,
        key: jax.Array,
        stagnation_escape_anchor: np.ndarray | None = None,
    ) -> MPPIResult:
        """Return the weighted plan update and scores for the sampled rollouts.

        ``state`` is the 13-value relative state and ``goal_pose`` is the
        target's position and quaternion. The random key controls sampling and
        should be advanced by the caller between planning calls.
        """
        state = np.asarray(state, dtype=np.float32)
        goal_pose = np.asarray(goal_pose, dtype=np.float32)
        nominal = np.asarray(nominal_actions, dtype=np.float32)
        expected_shape = (self.horizon, self.action_dim)
        if state.shape != (13,):
            raise ValueError("state must have shape (13,)")
        if goal_pose.shape != (7,):
            raise ValueError("goal_pose must have shape (7,)")
        if nominal.shape != expected_shape:
            raise ValueError(f"nominal_actions must have shape {expected_shape}")
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(goal_pose)):
            raise ValueError("state and goal_pose must contain only finite values")
        if not np.all(np.isfinite(nominal)):
            raise ValueError("nominal_actions must contain only finite values")
        if stagnation_escape_anchor is None:
            escape_anchor = state[:3]
            escape_weight = 0.0
        else:
            escape_anchor = np.asarray(
                stagnation_escape_anchor, dtype=np.float32
            )
            if escape_anchor.shape != (3,) or not np.all(
                np.isfinite(escape_anchor)
            ):
                raise ValueError(
                    "stagnation_escape_anchor must be a finite position vector"
                )
            escape_weight = self.stagnation_escape_weight

        distance = jnp.linalg.norm(
            jnp.asarray(state[:3]) - jnp.asarray(goal_pose[:3])
        )
        distance_noise_scale = _distance_noise_scale(
            distance,
            self.noise_distance_scale_m,
            self.noise_min_scale,
        )
        close_in_noise_floor = jnp.where(
            distance <= self.cfg.reward_shaping.near_position_range_m,
            self.noise_close_in_min_scale,
            self.noise_min_scale,
        )
        distance_noise_scale = jnp.maximum(
            distance_noise_scale, close_in_noise_floor
        )
        speed_cap_m_s = docking_speed_cap_m_s(
            distance, self.cfg, distance_noise_scale
        )
        speed = jnp.linalg.norm(jnp.asarray(state[3:6]))
        noise_scale = _overspeed_noise_scale(
            distance_noise_scale, speed, speed_cap_m_s
        )
        def sample_and_score(sample_key, sample_noise_scale):
            # Correlate perturbations over short blocks to avoid step-to-step
            # action chatter, while retaining independent candidate sequences.
            noise = _sample_action_noise(
                sample_key,
                self.num_samples,
                self.horizon,
                self._std * sample_noise_scale,
                self.noise_hold_steps,
            )
            sampled_actions = jnp.clip(
                jnp.asarray(nominal)[None, :, :] + noise,
                self._low,
                self._high,
            )
            if hasattr(self.rollout_model, "rollout_candidates"):
                predicted_states = np.asarray(
                    self.rollout_model.rollout_candidates(
                        state,
                        np.asarray(sampled_actions, dtype=np.float32),
                        goal_pose,
                    ),
                    dtype=np.float32,
                )
                expected_states_shape = (
                    sampled_actions.shape[0],
                    self.horizon,
                    13,
                )
                if predicted_states.shape != expected_states_shape:
                    raise ValueError(
                        "batched rollout model returned states with shape "
                        f"{predicted_states.shape}; expected {expected_states_shape}"
                    )
                if not np.all(np.isfinite(predicted_states)):
                    raise ValueError(
                        "batched rollout model returned non-finite states"
                    )
                scores = self._score_model_candidates(
                    jnp.asarray(state),
                    sampled_actions,
                    jnp.asarray(predicted_states),
                    jnp.asarray(goal_pose),
                    distance_noise_scale,
                )
            elif self.rollout_scoring == "matched_endpoint":
                scores = self._score_endpoint_candidates(
                    jnp.asarray(state),
                    sampled_actions,
                    jnp.asarray(goal_pose),
                    distance_noise_scale,
                )
            else:
                scores = self._score_candidates(
                    jnp.asarray(state),
                    sampled_actions,
                    jnp.asarray(goal_pose),
                    distance_noise_scale,
                )
            return sampled_actions, scores

        candidates, scores = sample_and_score(key, noise_scale)
        (
            base_returns,
            term_returns,
            final_states,
            safe_rollouts,
            collision_rollouts,
        ) = scores
        collision_resampled = False
        predicted_collision_rollouts = int(
            np.count_nonzero(np.asarray(collision_rollouts))
        )
        if predicted_collision_rollouts and float(noise_scale) < 1.0:
            retry_noise_scale = jnp.float32(1.0)
            retry_candidates, retry_scores = sample_and_score(
                jax.random.fold_in(key, 1),
                retry_noise_scale,
            )
            (
                retry_returns,
                retry_terms,
                retry_final_states,
                retry_safe_rollouts,
                retry_collision_rollouts,
            ) = retry_scores
            candidates = jnp.concatenate(
                (candidates, retry_candidates), axis=0
            )
            base_returns = jnp.concatenate((base_returns, retry_returns), axis=0)
            term_returns = jnp.concatenate((term_returns, retry_terms), axis=0)
            final_states = jnp.concatenate(
                (final_states, retry_final_states), axis=0
            )
            safe_rollouts = jnp.concatenate(
                (safe_rollouts, retry_safe_rollouts), axis=0
            )
            predicted_collision_rollouts += int(
                np.count_nonzero(np.asarray(retry_collision_rollouts))
            )
            noise_scale = retry_noise_scale
            collision_resampled = True

        escape_bonus = _stagnation_escape_bonus(
            final_states[:, :3],
            jnp.asarray(escape_anchor),
            safe_rollouts,
            escape_weight,
            self.stagnation_escape_distance_m,
        )
        returns = base_returns + escape_bonus
        returns_np = np.asarray(returns, dtype=np.float32)
        term_returns_np = np.asarray(term_returns, dtype=np.float32)
        escape_bonus_np = np.asarray(escape_bonus, dtype=np.float32)
        best_index = int(np.argmax(returns_np))
        best_candidate_terms = {
            name: float(value)
            for name, value in zip(
                DockingRewardTerms._fields,
                term_returns_np[best_index],
                strict=True,
            )
        }
        best_candidate_terms["stagnation_escape"] = float(
            escape_bonus_np[best_index]
        )

        # MPPI weights favor higher-return candidates:
        # w_k ∝ exp((R_k - max(R)) / temperature). Subtracting max(R) avoids
        # overflow without changing the normalized weights.
        weights = jax.nn.softmax(
            (returns - jnp.max(returns)) / self.temperature
        )

        # The weighted candidate mean becomes the nominal plan for execution
        # and, after shifting, the warm start for the next planning call.
        updated_actions = jnp.sum(weights[:, None, None] * candidates, axis=0)
        effective_sample_size = 1.0 / jnp.sum(weights * weights)

        return MPPIResult(
            actions=np.asarray(updated_actions, dtype=np.float32),
            returns=returns_np,
            effective_sample_size=float(effective_sample_size),
            best_candidate_terms=best_candidate_terms,
            distance_noise_scale=float(distance_noise_scale),
            noise_scale=float(noise_scale),
            speed_cap_m_s=float(speed_cap_m_s),
            predicted_collision_rollouts=predicted_collision_rollouts,
            collision_resampled=collision_resampled,
        )
