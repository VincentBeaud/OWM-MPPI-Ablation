"""Adapter for the published multimodal OWM docking world model."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


class OWMModelRollout:
    """Batch candidate rollouts through quickdraw's pretrained OWM model.

    The model is trained on five 20 Hz transitions per learned transition.
    Its predicted states are scored by DirectMPPI's shared docking reward and
    event checker; the live Gymnasium environment still executes every action.
    """

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        model_config: Any,
        device: str,
    ):
        import torch

        self._torch = torch
        self.model = model
        self.normalizer = normalizer
        self.model_config = model_config
        self.device = torch.device(device)
        self.context_length = int(model_config.data.P)
        self.simulation_steps_per_model_step = int(model_config.data.subsample)
        if self.simulation_steps_per_model_step < 1:
            raise ValueError("OWM checkpoint subsample must be positive")
        data_config = model_config.data
        action_aggregate = (
            data_config.get("action_aggregate", "sum")
            if hasattr(data_config, "get")
            else getattr(data_config, "action_aggregate", "sum")
        )
        if action_aggregate != "sum":
            raise ValueError(
                "OWM rollouts currently require the checkpoint's "
                f"sum action aggregation, got {action_aggregate!r}"
            )
        self.image_size = self._find_image_size(model_config)
        core = getattr(model, "_orig_mod", model)
        self.image_head = next(
            (name for name, _ in core.layout if name != "proprio"), None
        )
        if self.image_head is None:
            raise ValueError("the selected OWM checkpoint has no image modality")
        if self.image_size != 128:
            raise ValueError(
                f"the live ISS camera is configured for 128x128, but the "
                f"checkpoint expects {self.image_size}x{self.image_size}"
            )
        self._states: deque[np.ndarray] = deque(maxlen=self.context_length)
        self._frames: deque[np.ndarray] = deque(maxlen=self.context_length)
        self._actions: deque[np.ndarray] = deque(
            maxlen=max(0, self.context_length - 1)
        )

    @staticmethod
    def _find_image_size(model_config: Any) -> int:
        for modality in model_config.model.modalities:
            if modality.name == "image":
                return int(modality.img_size)
        raise ValueError("the selected OWM checkpoint has no image modality")

    @classmethod
    def load(
        cls,
        model_repo: str,
        model_revision: str | None,
        device: str,
        seed: int,
    ) -> OWMModelRollout:
        try:
            from quickdraw import load_pretrained
        except ImportError as exc:
            raise ImportError(
                "OWM rollouts require the quickdraw package. Install the "
                "pinned quickdraw dependency described in the README."
            ) from exc

        checkpoint_path = cls._configure_normalizer_subset(
            model_repo, model_revision
        )
        torch_device = "cpu" if device == "cpu" else device
        model, normalizer, model_config = load_pretrained(
            checkpoint_path,
            device=torch_device,
            revision=None,
        )
        import torch

        torch.manual_seed(seed)
        if torch_device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        return cls(model, normalizer, model_config, torch_device)

    @staticmethod
    def _configure_normalizer_subset(
        model_repo: str, model_revision: str | None
    ) -> str:
        """Apply the checkpoint's observation subset before Quickdraw loads its stats."""
        from huggingface_hub import snapshot_download
        from omegaconf import OmegaConf
        from quickdraw.data.dataset import set_obs_keep

        model_path = Path(model_repo).expanduser()
        if not model_path.is_dir():
            model_path = Path(
                snapshot_download(
                    repo_id=model_repo,
                    repo_type="model",
                    revision=model_revision,
                )
            )
        config_path = model_path / "config.resolved.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"OWM checkpoint is missing {config_path.name}: {model_path}"
            )
        model_config = OmegaConf.load(config_path)
        observation_subset = model_config.data.get("obs_keep")
        if observation_subset is not None:
            set_obs_keep([int(index) for index in observation_subset])
        return str(model_path)

    @classmethod
    def resize_frame(cls, frame: np.ndarray, size: int) -> np.ndarray:
        """Return the camera frame in the model's RGB uint8 input format."""
        from PIL import Image

        image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8)

    def initialize_context(self, state: np.ndarray, frame: np.ndarray) -> None:
        self._states.clear()
        self._frames.clear()
        self._actions.clear()
        self._states.append(self._validate_state(state))
        self._frames.append(self._validate_frame(frame))

    def record_transition(
        self, action: np.ndarray, state: np.ndarray, frame: np.ndarray
    ) -> None:
        if not self._states:
            raise RuntimeError("initialize_context must be called before recording")
        action_array = np.asarray(action, dtype=np.float32)
        if action_array.shape != (6,) or not np.all(np.isfinite(action_array)):
            raise ValueError("action must be a finite six-value vector")
        self._actions.append(
            action_array * self.simulation_steps_per_model_step
        )
        self._states.append(self._validate_state(state))
        self._frames.append(self._validate_frame(frame))

    def rollout_candidates(
        self,
        state: np.ndarray,
        action_sequences: np.ndarray,
        goal_pose: np.ndarray,
    ) -> np.ndarray:
        """Predict ``(candidate, horizon, 13)`` canonical docking states."""
        del goal_pose  # the learned transition model is not goal-conditioned
        states, context, model_actions, actions = self._prepare_inputs(
            state, action_sequences
        )
        torch = self._torch
        with torch.no_grad():
            prediction = self.model.imagine_shared(
                context,
                model_actions,
                horizon=actions.shape[1],
                K=actions.shape[0],
                heads=["proprio"],
                norm=self.normalizer,
            )["proprio"]
        physical_states = self.normalizer.denorm_obs(prediction)
        result = physical_states.detach().float().cpu().numpy()
        expected_shape = (actions.shape[0], actions.shape[1], 13)
        if result.shape != expected_shape:
            raise ValueError(
                f"OWM returned states with shape {result.shape}; "
                f"expected {expected_shape}"
            )
        if not np.all(np.isfinite(result)):
            raise ValueError("OWM returned non-finite predicted states")
        return result

    def reconstruct_camera(
        self, state: np.ndarray, action_sequences: np.ndarray
    ) -> np.ndarray:
        """Decode predicted RGB frames for candidate action sequences."""
        _, context, model_actions, actions = self._prepare_inputs(
            state, action_sequences
        )
        torch = self._torch
        with torch.no_grad():
            prediction = self.model.imagine_shared(
                context,
                model_actions,
                horizon=actions.shape[1],
                K=actions.shape[0],
                heads=[self.image_head],
                norm=self.normalizer,
            )[self.image_head]
        result = prediction.detach().float().cpu().numpy()
        if result.ndim != 5:
            raise ValueError(
                f"OWM returned camera frames with shape {result.shape}; "
                "expected (candidate, horizon, height, width, channels)"
            )
        if result.shape[-1] != 3 and result.shape[2] == 3:
            result = np.moveaxis(result, 2, -1)
        expected_shape = (
            actions.shape[0],
            actions.shape[1],
            self.image_size,
            self.image_size,
            3,
        )
        if result.shape != expected_shape:
            raise ValueError(
                f"OWM returned camera frames with shape {result.shape}; "
                f"expected {expected_shape}"
            )
        if not np.all(np.isfinite(result)):
            raise ValueError("OWM returned non-finite reconstructed camera frames")
        return np.rint(np.clip(result, 0.0, 1.0) * 255).astype(np.uint8)

    def _prepare_inputs(
        self, state: np.ndarray, action_sequences: np.ndarray
    ) -> tuple[Any, dict[str, Any], Any, np.ndarray]:
        if not self._states:
            raise RuntimeError("initialize_context must be called before planning")
        state_array = self._validate_state(state)
        if not np.allclose(state_array, self._states[-1], rtol=0.0, atol=1e-5):
            raise ValueError("planner state does not match the latest OWM context")
        actions = np.asarray(action_sequences, dtype=np.float32)
        if actions.ndim != 3 or actions.shape[-1] != 6:
            raise ValueError("action_sequences must have shape (K, H, 6)")
        if not np.all(np.isfinite(actions)):
            raise ValueError("action_sequences must contain only finite values")

        torch = self._torch
        states = torch.as_tensor(
            np.stack(self._states)[None, ...], device=self.device
        )
        frames = torch.as_tensor(
            np.stack(self._frames)[None, ...],
            device=self.device,
            dtype=torch.float32,
        ).div_(255.0)
        context = {
            "proprio": self.normalizer.norm_obs(states),
            self.image_head: frames,
        }

        candidate_tensor = torch.as_tensor(
            actions, device=self.device, dtype=torch.float32
        ) * self.simulation_steps_per_model_step
        history = (
            torch.as_tensor(
                np.stack(self._actions),
                device=self.device,
                dtype=torch.float32,
            )
            if self._actions
            else torch.empty((0, 6), device=self.device, dtype=torch.float32)
        )
        if history.shape[0] != states.shape[1] - 1:
            raise RuntimeError("OWM state/action history is not aligned")
        history = history.unsqueeze(0).expand(actions.shape[0], -1, -1)
        model_actions = self.normalizer.norm_act(
            torch.cat((history, candidate_tensor), dim=1)
        )
        return states, context, model_actions, actions

    def _validate_state(self, state: np.ndarray) -> np.ndarray:
        value = np.asarray(state, dtype=np.float32)
        if value.shape != (13,) or not np.all(np.isfinite(value)):
            raise ValueError("OWM state must be a finite 13-value vector")
        return value.copy()

    def _validate_frame(self, frame: np.ndarray) -> np.ndarray:
        value = self.resize_frame(frame, self.image_size)
        if value.shape != (self.image_size, self.image_size, 3):
            raise ValueError("OWM camera frame must be an RGB image")
        return value.copy()


def load_owm_rollout(
    model_repo: str,
    model_revision: str | None,
    device: str,
    seed: int,
) -> OWMModelRollout:
    """Load OWM after JAX device selection, keeping imports lazy for simulator runs."""
    return OWMModelRollout.load(model_repo, model_revision, device, seed)


def local_model_path(model_repo: str) -> str:
    """Resolve local model folders without rewriting Hugging Face model IDs."""
    path = Path(model_repo).expanduser()
    return str(path.resolve()) if path.is_dir() else model_repo
