"""Run receding-horizon MPPI against the direct OWM ISS environment."""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

envs_src_override = os.environ.get("OWM_ENVS_SRC")
if envs_src_override:
    envs_source_roots = [Path(envs_src_override).expanduser()]
else:
    workspace_parent = PROJECT_ROOT.parent
    envs_source_roots = [
        workspace_parent / "outofthisworldmodel-envs" / "src",
        *(path.parent for path in workspace_parent.glob("*/src/owm_envs")),
    ]

for envs_source_root in dict.fromkeys(path.resolve() for path in envs_source_roots):
    if (envs_source_root / "owm_envs").is_dir():
        # Support the sibling environment checkout without requiring an
        # editable install into the selected Python environment.
        sys.path.insert(0, str(envs_source_root))
        break
else:
    if envs_src_override:
        raise FileNotFoundError(
            "OWM_ENVS_SRC must point to the source directory containing "
            f"owm_envs; not found: {envs_src_override}"
        )

from owm_mppi.cli import load_run_settings, parse_args  # noqa: E402


if __name__ == "__main__":
    parser, args = parse_args(PROJECT_ROOT)
    settings = load_run_settings(args, parser)
    from owm_mppi.runtime import configure_runtime  # noqa: E402

    runtime = configure_runtime(args, parser)
    if settings.render_path is not None:
        os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")

    # Import the planner only after GPU pinning; its dynamics imports can
    # initialize JAX's backend.
    from owm_mppi.runner import run_experiment  # noqa: E402

    run_experiment(settings, runtime, parser)
