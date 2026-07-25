"""The Generator's write adapter.

Writes a config document, produced by `plan`, to the Generated Config
path as YAML. This module is an adapter: it performs the one write and
holds no decision. Snapshots, safety refusals and rollback belong to a
later ticket; this module does not build them.
"""

from __future__ import annotations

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
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_config(config))
