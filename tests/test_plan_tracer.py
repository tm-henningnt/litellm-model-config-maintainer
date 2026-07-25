"""Tests for `plan`, ticket 05: the tracer slice.

Assert external behaviour: which Offerings the baseline filter admits,
what a generated OpenCode Go entry looks like, and that `plan` is pure.
Fixtures are the frozen `tests/fixtures/feed-audited.json` and the
operator's real Policy at `/Users/hentol/.config/litellm-maintainer/
policy.yaml`. Both are read-only inputs; this test writes nothing to
either.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from litellm_maintainer.feed import load_feed
from litellm_maintainer.generate import HEADER, render_config, write_config
from litellm_maintainer.plan import plan
from litellm_maintainer.policy import load_policy

FIXTURES = Path(__file__).parent / "fixtures"
FEED_PATH = FIXTURES / "feed-audited.json"
EXPECTED_CONFIG_PATH = FIXTURES / "expected-config.yaml"
OPERATOR_POLICY_PATH = Path("/Users/hentol/.config/litellm-maintainer/policy.yaml")

OPENCODE_GO_BASE_URL = "https://opencode.ai/zen/go/v1"

# The seven Aliases the frozen config writes with the anthropic-shaped
# prefix and the `/messages` base URL. Ticket 05 must move every one of
# them to the generic `openai/` prefix and the plain OpenCode Go base
# URL — one of the intended differences ticket 10 expects.
ANTHROPIC_PREFIXED_ALIASES = (
    "claude-opencode-go-minimax-m3",
    "claude-opencode-go-minimax-m2.7",
    "claude-opencode-go-minimax-m2.5",
    "claude-opencode-go-qwen3.7-max",
    "claude-opencode-go-qwen3.7-plus",
    "claude-opencode-go-qwen3.6-plus",
    "claude-opencode-go-qwen3.5-plus",
)


@pytest.fixture(scope="module")
def feed():
    return load_feed(FEED_PATH)


@pytest.fixture(scope="module")
def policy():
    return load_policy(OPERATOR_POLICY_PATH)


@pytest.fixture(scope="module")
def frozen_config():
    with open(EXPECTED_CONFIG_PATH) as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def frozen_opencode_go_entries(frozen_config):
    return {
        entry["model_name"]: entry["litellm_params"]
        for entry in frozen_config["model_list"]
        if entry["model_name"].startswith("claude-opencode-go-")
    }


@pytest.fixture(scope="module")
def plan_result(feed, policy):
    now = datetime(2026, 7, 25, tzinfo=timezone.utc)
    return plan(feed=feed, policy=policy, health={}, now=now)


@pytest.fixture(scope="module")
def generated_entries(plan_result):
    return {
        entry["model_name"]: entry["litellm_params"]
        for entry in plan_result.config["model_list"]
    }


def _offering(feed, offering_id: str):
    offering = feed.offering(offering_id)
    assert offering is not None, f"fixture offering {offering_id!r} not found"
    return offering


# --- The baseline filter --------------------------------------------


def test_an_offering_without_tool_use_does_not_appear(feed, policy):
    offering_id = "openrouter:google/gemini-3.1-flash-lite-image"
    offering = _offering(feed, offering_id)
    assert "tool_use" not in offering.capabilities

    now = datetime(2026, 7, 25, tzinfo=timezone.utc)
    result = plan(feed=feed, policy=policy, health={}, now=now)
    admitted_ids = set(result.report.admitted)
    assert offering_id not in admitted_ids


@pytest.mark.parametrize(
    "offering_id, excluded_capability",
    [
        ("gemini:gemini-2.5-flash-image", "image_generation"),
        ("qwencloud:qwen3-tts-vd-2026-01-26", "text_to_speech"),
        ("qwencloud:fun-asr-mtl", "speech_to_text"),
        ("gemini:gemini-embedding-001", "embeddings"),
    ],
)
def test_an_offering_with_an_excluded_capability_does_not_appear(
    feed, policy, offering_id, excluded_capability
):
    offering = _offering(feed, offering_id)
    assert excluded_capability in offering.capabilities

    now = datetime(2026, 7, 25, tzinfo=timezone.utc)
    result = plan(feed=feed, policy=policy, health={}, now=now)
    admitted_ids = set(result.report.admitted)
    assert offering_id not in admitted_ids


# --- The generic OpenCode Go translation rule ------------------------


def test_every_generated_opencode_go_entry_uses_the_generic_openai_prefix(generated_entries):
    opencode_go_entries = {
        name: params
        for name, params in generated_entries.items()
        if name.startswith("claude-opencode-go-")
    }
    assert opencode_go_entries, "expected at least one generated OpenCode Go entry"

    for model_name, litellm_params in opencode_go_entries.items():
        assert litellm_params["model"].startswith("openai/"), model_name
        assert litellm_params["api_base"] == OPENCODE_GO_BASE_URL, model_name
        assert litellm_params["api_key"] == "os.environ/OPENCODE_API_KEY", model_name


# --- The generated-by header -----------------------------------------


def test_the_written_file_carries_the_generated_header(tmp_path, plan_result):
    out_path = tmp_path / "generated-config.yaml"
    write_config(plan_result.config, out_path)
    written = out_path.read_text()
    assert written.startswith(HEADER)
    assert "generated" in written.lower()
    assert "do not edit by hand" in written.lower()


def test_render_config_carries_the_generated_header(plan_result):
    rendered = render_config(plan_result.config)
    assert rendered.startswith(HEADER)


# --- The acceptance test: OpenCode Go matches the frozen config ------


def test_generated_opencode_go_entries_match_the_frozen_config_with_one_difference(
    frozen_opencode_go_entries, generated_entries
):
    """Every generated OpenCode Go entry matches the frozen config.

    The one intended difference: the seven Aliases in
    `ANTHROPIC_PREFIXED_ALIASES` move from the `anthropic/` prefix and
    the `/messages` base URL to the generic `openai/` prefix and the
    plain OpenCode Go base URL. Every other field — every Alias, every
    other `litellm_params` — matches exactly.
    """
    generated_opencode_go = {
        name: params
        for name, params in generated_entries.items()
        if name.startswith("claude-opencode-go-")
    }

    # All 22 named Offerings minus the 2 Withheld (mimo-v2-omni,
    # mimo-v2-pro) leaves 20 admitted OpenCode Go Aliases, matching the
    # 20 active (non-commented) OpenCode Go blocks in the frozen config.
    assert len(generated_opencode_go) == 20
    assert set(generated_opencode_go) == set(frozen_opencode_go_entries)

    for model_name, generated_params in generated_opencode_go.items():
        frozen_params = frozen_opencode_go_entries[model_name]

        if model_name in ANTHROPIC_PREFIXED_ALIASES:
            assert frozen_params["model"].startswith("anthropic/"), model_name
            assert frozen_params["api_base"].endswith("/messages"), model_name
            expected_provider_model_id = frozen_params["model"].removeprefix("anthropic/")
            assert generated_params["model"] == f"openai/{expected_provider_model_id}", model_name
            assert generated_params["api_base"] == OPENCODE_GO_BASE_URL, model_name
        else:
            assert frozen_params["model"].startswith("openai/"), model_name
            assert generated_params["model"] == frozen_params["model"], model_name
            assert generated_params["api_base"] == frozen_params["api_base"], model_name

        assert generated_params["api_key"] == frozen_params["api_key"], model_name


def test_the_two_502ing_offerings_stay_withheld(generated_entries):
    assert "claude-opencode-go-mimo-v2-omni" not in generated_entries
    assert "claude-opencode-go-mimo-v2-pro" not in generated_entries


# --- Purity -----------------------------------------------------------


def test_plan_is_pure_same_inputs_same_result(feed, policy):
    now = datetime(2026, 7, 25, tzinfo=timezone.utc)
    first = plan(feed=feed, policy=policy, health={}, now=now)
    second = plan(feed=feed, policy=policy, health={}, now=now)
    assert first.config == second.config
    assert first.report == second.report
    assert first.refusal == second.refusal


def test_plan_writes_nothing(feed, policy, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    now = datetime(2026, 7, 25, tzinfo=timezone.utc)
    plan(feed=feed, policy=policy, health={}, now=now)
    assert list(tmp_path.iterdir()) == []
