"""Validated TOML settings for reproducible MPPI experiment runs."""

from __future__ import annotations

import tomllib
from enum import Enum
from pathlib import Path
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

Vector3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
Quaternion = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
TargetPose = tuple[
    FiniteFloat,
    FiniteFloat,
    FiniteFloat,
    FiniteFloat,
    FiniteFloat,
    FiniteFloat,
    FiniteFloat,
]


class DockingPortChoice(str, Enum):
    """Readable profile values mapped to the environment's canonical port IDs."""

    HARMONY_FORWARD_PMA2 = "harmony_forward_pma2"
    HARMONY_ZENITH = "harmony_zenith"
    HARMONY_NADIR = "harmony_nadir"
    ZVEZDA_AFT = "zvezda_aft"
    POISK_ZENITH = "poisk_zenith"
    PIRS_NADIR = "pirs_nadir"
    RASSVET_NADIR = "rassvet_nadir"
    UNITY_NADIR = "unity_nadir"


_PORT_ID_BY_CHOICE = {
    DockingPortChoice.HARMONY_FORWARD_PMA2: "harmony_fwd_pma2",
    DockingPortChoice.HARMONY_ZENITH: "harmony_zenith_cbm",
    DockingPortChoice.HARMONY_NADIR: "harmony_nadir_cbm",
    DockingPortChoice.ZVEZDA_AFT: "zvezda_aft",
    DockingPortChoice.POISK_ZENITH: "poisk_zenith",
    DockingPortChoice.PIRS_NADIR: "pirs_nadir",
    DockingPortChoice.RASSVET_NADIR: "rassvet_nadir",
    DockingPortChoice.UNITY_NADIR: "unity_nadir_cbm",
}
_LEGACY_PORT_CHOICES = {
    port_id: choice for choice, port_id in _PORT_ID_BY_CHOICE.items()
}


def docking_port_id(choice: DockingPortChoice | None) -> str | None:
    """Resolve a profile choice to the environment's canonical port name."""
    return None if choice is None else _PORT_ID_BY_CHOICE[choice]


class InitialStateOverrides(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    position_m: Vector3 | None = None
    velocity_m_s: Vector3 | None = None
    attitude_quaternion_wxyz: Quaternion | None = None
    angular_velocity_rad_s: Vector3 | None = None

    @field_validator("attitude_quaternion_wxyz")
    @classmethod
    def attitude_must_be_nonzero(
        cls, value: Quaternion | None
    ) -> Quaternion | None:
        if value is not None and sum(
            component * component for component in value
        ) <= 1e-16:
            raise ValueError("attitude quaternion must have non-zero norm")
        return value


class MPPIExperimentConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rollout_model: Literal["simulator", "owm"] = "simulator"
    model_repo: str = "sislaboratory/owm-wm-coop"
    model_revision: str | None = "3ef1bd3ca30496deb6a91db15b13dbc1f1f349f7"
    simulation_steps_per_action: int | None = Field(default=None, ge=1)
    rollout_scoring: Literal["standard", "matched_endpoint"] = "standard"
    seed: int = 0
    steps: int = Field(default=7200, ge=1)
    horizon: int = Field(default=64, ge=1)
    candidates: int = Field(default=128, ge=1)
    temperature: FiniteFloat = Field(default=0.3, gt=0)
    chunk: int = Field(default=8, ge=1)
    force_std: FiniteFloat = Field(default=800.0, ge=0)
    torque_std: FiniteFloat = Field(default=1000.0, ge=0)
    noise_hold_steps: int = Field(default=8, ge=1)
    noise_distance_scale_m: FiniteFloat = Field(default=20.0, gt=0)
    noise_min_scale: FiniteFloat = Field(default=0.03, gt=0, le=1)
    noise_close_in_min_scale: FiniteFloat = Field(default=0.1, gt=0, le=1)
    stagnation_window_steps: int = Field(default=200, ge=1)
    stagnation_progress_threshold_m: FiniteFloat = Field(default=0.25, gt=0)
    stagnation_min_distance_m: FiniteFloat = Field(default=5.0, ge=0)
    stagnation_escape_distance_m: FiniteFloat = Field(default=1.0, gt=0)
    stagnation_escape_weight: FiniteFloat = Field(default=3.0, ge=0)
    initial_action: tuple[
        FiniteFloat,
        FiniteFloat,
        FiniteFloat,
        FiniteFloat,
        FiniteFloat,
        FiniteFloat,
    ] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    env_config: Path = Path("reward.toml")
    start_radius_range_m: tuple[FiniteFloat, FiniteFloat] = (100.0, 225.0)
    target_port: DockingPortChoice | None = DockingPortChoice.HARMONY_FORWARD_PMA2
    target_pose: TargetPose | None = None
    initial_state: InitialStateOverrides = Field(default_factory=InitialStateOverrides)

    @field_validator("target_port", mode="before")
    @classmethod
    def accept_legacy_port_ids(cls, value: object) -> object:
        if isinstance(value, str):
            return _LEGACY_PORT_CHOICES.get(value, value)
        return value

    @field_validator("start_radius_range_m")
    @classmethod
    def start_radius_range_is_ordered(
        cls, value: tuple[FiniteFloat, FiniteFloat]
    ) -> tuple[FiniteFloat, FiniteFloat]:
        low, high = value
        if low < 0 or high < low:
            raise ValueError("start_radius_range_m must satisfy 0 <= min <= max")
        return value

    @field_validator("target_pose")
    @classmethod
    def target_pose_has_valid_quaternion(
        cls, value: TargetPose | None
    ) -> TargetPose | None:
        if value is not None:
            norm = sum(component * component for component in value[3:]) ** 0.5
            if norm <= 1e-8:
                raise ValueError("target_pose quaternion must have non-zero norm")
            return (*value[:3], *(component / norm for component in value[3:]))
        return value

    @model_validator(mode="after")
    def only_one_target_source(self) -> Self:
        if self.target_port is not None and self.target_pose is not None:
            raise ValueError("configure target_port or target_pose, not both")
        return self

    @classmethod
    def from_toml(cls, path: str | Path) -> Self:
        with Path(path).open("rb") as stream:
            return cls.model_validate(tomllib.load(stream))
