"""Direct-dynamics MPPI controller for the OWM ISS docking environment.

The planner exports load lazily so CLI and profile imports can run before
JAX's device has been selected.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .planner import (
        BatchedRolloutModel,
        DirectMPPI,
        MPPIResult,
        RolloutModel,
    )

__all__ = ["BatchedRolloutModel", "DirectMPPI", "MPPIResult", "RolloutModel"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    planner = import_module(".planner", __name__)
    value = getattr(planner, name)
    globals()[name] = value
    return value
