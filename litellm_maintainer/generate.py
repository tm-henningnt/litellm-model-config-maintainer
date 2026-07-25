"""The Generator's write adapter.

Writes a config document, produced by `plan`, to the Generated Config
path as YAML, and reads the config already there before a new write
replaces it. This module is an adapter: it performs the one read and
the one write, and holds no decision. The safety checks that decide
whether to write at all — snapshot, removal-share refusal, rollback,
the envelope-downgrade report — live in `litellm_maintainer.safety`.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import yaml

HEADER = (
    "# GENERATED FILE. Do not edit by hand.\n"
    "#\n"
    "# litellm_maintainer writes this file. A hand edit is lost on the\n"
    "# next run. Edit the Policy instead: see CONTEXT.md.\n"
)


def render_config(config: dict[str, Any]) -> str:
    """Render a config document to YAML text, with the generated-by header."""
    body = yaml.safe_dump(config, sort_keys=False, default_flow_style=False)
    return f"{HEADER}\n{body}"


def write_config(config: dict[str, Any], path: Path) -> None:
    """Write `config` to `path` as YAML, with the generated-by header.

    Create the parent directory when it does not exist yet.

    Write atomically: a temporary file in the same directory, then a
    rename onto `path`, the same discipline `health.write_health`
    applies. The Generated Config is the one file the proxy's
    `--reload` watcher reads, so a plain in-place write that dies
    half-way would hand the proxy a truncated YAML document — and the
    next run would read that truncated file as "no previous config",
    which silently disarms the removal-share safety rail.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = render_config(config)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        os.unlink(tmp_name)
        raise


def read_previous_config(path: Path) -> dict[str, Any] | None:
    """Read the Generated Config already at `path`, before a new write.

    Returns `None` when `path` does not exist yet (the first run ever)
    or does not parse as YAML. Never raises: a previous config this
    reader cannot make sense of gives the safety rail nothing to
    compare against, which is the same as a first run, not a reason to
    stop the new run.

    `litellm_maintainer.safety.detect_envelope_downgrades` and
    `removed_aliases` read this value. Nothing here strips the
    `HEADER` comment first; `yaml.safe_load` ignores YAML comments on
    its own.
    """
    try:
        raw_text = path.read_text()
    except FileNotFoundError:
        return None
    try:
        document = yaml.safe_load(raw_text)
    except yaml.YAMLError:
        return None
    if not isinstance(document, dict):
        return None
    return document
