"""JAX device setup performed before importing the planner and ISS dynamics."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import jax

from owm_envs._jax_config import pin_gpu
from owm_envs.render.device import resolve_gpu_index


@dataclass(frozen=True)
class RuntimeDevices:
    """Selected JAX backend and execution device for one MPPI run."""

    gpu_index: int | None
    devices: list[jax.Device]
    backend: str
    environment_device: jax.Device


def configure_runtime(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> RuntimeDevices:
    """Pin the requested GPU and choose the executed environment-step device."""
    try:
        gpu_index = resolve_gpu_index(args.gpu_index)
    except ValueError as exc:
        parser.error(str(exc))
    if gpu_index is not None and gpu_index < 0:
        parser.error("--gpu-index must be non-negative")
    try:
        pin_gpu(gpu_index)
    except RuntimeError as exc:
        parser.error(str(exc))

    try:
        devices = jax.devices("gpu") if gpu_index is not None else jax.devices()
    except RuntimeError as exc:
        if gpu_index is None:
            raise
        parser.error(
            f"GPU index {gpu_index} was requested, but JAX could not initialize "
            f"a GPU: {exc}. In WSL/Linux, run `uv sync` in outofthisworldmodel-envs "
            "to install the locked CUDA 12 JAX backend."
        )
    if gpu_index is not None and not devices:
        parser.error(f"GPU index {gpu_index} was requested, but JAX found no GPU")

    backend = jax.default_backend()
    if gpu_index is not None and backend != "gpu":
        parser.error(
            f"GPU index {gpu_index} was requested, but JAX selected {backend!r}"
        )
    if args.env_device == "gpu" and backend != "gpu":
        parser.error("--env-device gpu requires an available JAX GPU")

    if args.env_device == "gpu":
        environment_device = devices[0]
    elif args.env_device == "cpu" or backend == "gpu":
        environment_device = jax.devices("cpu")[0]
    else:
        environment_device = devices[0]

    return RuntimeDevices(
        gpu_index=gpu_index,
        devices=devices,
        backend=backend,
        environment_device=environment_device,
    )
