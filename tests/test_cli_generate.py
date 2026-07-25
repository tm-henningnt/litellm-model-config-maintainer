"""Tests for the `generate` command's refusal gate.

`plan` can refuse. It then returns an empty config alongside the
refusal text. The command must not write that empty config over the
Generated Config.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from litellm_maintainer.cli import main

FIXTURES = Path(__file__).parent / "fixtures"


def _policy_raw(declared):
    return {
        "providers": {},
        "quality": {"minimum_coding_score": 18},
        "approved_candidates": [],
        "naming": {"alias_prefix": "claude-", "provider_labels": {}, "alias_overrides": {}},
        "withheld": {},
        "declared": declared,
        "pacing": {"default": {"concurrency": 1, "minimum_interval_seconds": 1}},
        "schedule": {
            "enabled": True,
            "interval_minutes": 60,
            "require_proxy": True,
            "maximum_staleness_hours": 24,
        },
        "safety": {"maximum_removal_share": 0.25, "snapshot_count": 10},
    }


def _write(path: Path, data) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


def _empty_feed(path: Path) -> Path:
    path.write_text(json.dumps({"schema_version": "test", "providers": [], "models": []}))
    return path


def test_generate_writes_a_config_when_plan_does_not_refuse(tmp_path):
    policy_path = _write(
        tmp_path / "policy.yaml",
        _policy_raw([{"alias": "claude-one", "litellm_params": {"model": "anthropic/one"}}]),
    )
    feed_path = _empty_feed(tmp_path / "feed.json")
    out_path = tmp_path / "out.yaml"

    exit_code = main(
        ["generate", "--feed", str(feed_path), "--policy", str(policy_path), "--out", str(out_path)]
    )

    assert exit_code == 0
    written = yaml.safe_load(out_path.read_text())
    assert [e["model_name"] for e in written["model_list"]] == ["claude-one"]


def test_generate_writes_nothing_when_plan_refuses(tmp_path):
    """A refused result must never reach the Generated Config. Before
    this gate the command wrote `plan`'s empty config, so a detected
    Alias collision replaced every Alias with none.
    """
    policy_path = _write(
        tmp_path / "policy.yaml",
        _policy_raw(
            [
                {"alias": "claude-clash", "litellm_params": {"model": "anthropic/first"}},
                {"alias": "claude-clash", "litellm_params": {"model": "anthropic/second"}},
            ]
        ),
    )
    feed_path = _empty_feed(tmp_path / "feed.json")
    out_path = tmp_path / "out.yaml"
    out_path.write_text("model_list: [{model_name: claude-existing, litellm_params: {}}]\n")

    exit_code = main(
        ["generate", "--feed", str(feed_path), "--policy", str(policy_path), "--out", str(out_path)]
    )

    assert exit_code == 1
    # The previous file survives untouched.
    survived = yaml.safe_load(out_path.read_text())
    assert [e["model_name"] for e in survived["model_list"]] == ["claude-existing"]
