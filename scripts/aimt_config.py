"""Shared command-line paths and JSON configuration for the AIMT scripts."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROJECT_DIR = ROOT / "working_data"
DEFAULT_RAW_DIR = ROOT / "source_data" / "Video_V"


def add_common_args(parser, raw=False):
    parser.add_argument("--project-dir", type=Path, default=DEFAULT_PROJECT_DIR,
                        help="Directory for intermediate images, labels and metadata")
    parser.add_argument("--config", type=Path, default=None,
                        help="JSON file containing stage-specific parameter overrides")
    if raw:
        parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
                            help="Root directory for visible source videos")
        parser.add_argument("--json-dir", type=Path, default=None,
                            help="Directory containing converted MATLAB JSON annotations")
        parser.add_argument("--json-in-video-dir", action="store_true",
                            help="Read annotations beside each source video")


def apply_stage_config(namespace, config_path, stage, allowed_keys):
    """Set only named parameters for a stage; leave unspecified defaults intact."""
    if config_path is None:
        return
    with Path(config_path).open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("The configuration root must be a JSON object")
    settings = data.get(stage, {})
    if not isinstance(settings, dict):
        raise ValueError(f"Configuration for {stage} must be a JSON object")
    unknown = set(settings) - set(allowed_keys)
    if unknown:
        raise ValueError(f"Unknown {stage} settings: {', '.join(sorted(unknown))}")
    for key, value in settings.items():
        if key in ("ADD_PLAN", "ADD_RATIOS") and value is not None:
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be a JSON object")
            value = {int(k): v for k, v in value.items()}
        namespace[key] = value
