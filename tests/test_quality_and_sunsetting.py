"""Tests for ticket 07: the quality gate, Candidates, and Sunsetting.

Assert external behaviour: which Offering ids `plan` puts in
`report.admitted`, `report.candidates`, `report.sunsetting` and
`report.excluded`, and which Aliases end up in the Generated Config. A
test name states a rule an operator would recognise (spec's "What
makes a good test here").

Two fixture sources feed these tests. Most build a small synthetic
Feed document in memory, so the exact boundary under test is visible
in the test itself. The tests about the real four Sunsetting Offerings
read `tests/fixtures/feed-current.json` and the operator's own Policy
at `/Users/hentol/.config/litellm-maintainer/policy.yaml`, both
read-only.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from litellm_maintainer.feed import Feed, load_feed, parse_feed
from litellm_maintainer.plan import plan
from litellm_maintainer.policy import load_policy, parse_policy
from litellm_maintainer.reduce import OfferingHealth

FIXTURES = Path(__file__).parent / "fixtures"
FEED_CURRENT_PATH = FIXTURES / "feed-current.json"
OPERATOR_POLICY_PATH = Path("/Users/hentol/.config/litellm-maintainer/policy.yaml")

NOW = datetime(2026, 7, 25, tzinfo=timezone.utc)

# The four OpenCode Go Offerings the operator runs today, marked
# `retired` and `hidden` in `feed-current.json`. Verified directly
# against the fixture (see the ticket report): none of the four
# carries the `coding` capability flag, and each carries a
# Feed-recorded `availability.last_success_at`.
SUNSETTING_OFFERING_IDS = {
    "opencode-go:glm-5",
    "opencode-go:kimi-k2.5",
    "opencode-go:minimax-m2.5",
    "opencode-go:qwen3.5-plus",
}


@pytest.fixture(scope="module")
def feed_current() -> Feed:
    return load_feed(FEED_CURRENT_PATH)


@pytest.fixture(scope="module")
def operator_policy():
    return load_policy(OPERATOR_POLICY_PATH)


# --- Synthetic Feed and Policy builders ---------------------------------
#
# `opencode-go` is the provider id for every synthetic Offering below.
# It already has a registered translation rule (the generic
# OpenAI-compatible one) and a credential fallback
# (`translate.CREDENTIAL_FALLBACKS`), so a synthetic Offering
# translates without a Feed-published `authentication.credential_hint`.


def _offering_raw(
    *,
    id: str,
    provider_model_id: str,
    coding_score: float | None,
    status: str = "available",
    visibility: str = "listed",
    capabilities: tuple[str, ...] = ("tool_use",),
    last_success_at: str | None = None,
) -> dict[str, Any]:
    return {
        "id": id,
        "provider": {"id": "opencode-go"},
        "provider_model_id": provider_model_id,
        "capabilities": list(capabilities),
        "endpoint": {
            "base_url": "https://opencode-go.example/v1",
            "model": provider_model_id,
        },
        "pricing": {"kind": "subscription_included"},
        "availability": {
            "status": status,
            "last_checked_at": "2026-07-25T00:00:00Z",
            "last_success_at": last_success_at,
            "stale_after_seconds": 86400,
        },
        "quality": {"coding_score": coding_score},
        "policy": {"visibility": visibility, "tags": []},
    }


def _feed_with(*offerings: dict[str, Any]) -> Feed:
    raw = {
        "schema_version": "test",
        "providers": [
            {
                "id": "opencode-go",
                "name": "OpenCode Go",
                "default_base_url": "https://opencode-go.example/v1",
                "authentication": {},
            }
        ],
        "models": [copy.deepcopy(o) for o in offerings],
    }
    return parse_feed(raw)


def _policy_raw(**overrides: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "providers": {"opencode-go": {"mode": "all"}},
        "quality": {"minimum_coding_score": 18},
        "approved_candidates": [],
        "naming": {
            "alias_prefix": "claude-",
            "provider_labels": {"opencode-go": "opencode-go"},
            "alias_overrides": {},
        },
        "withheld": {},
        "declared": [],
        "pacing": {"default": {"concurrency": 1, "minimum_interval_seconds": 1}},
        "schedule": {
            "enabled": True,
            "interval_minutes": 60,
            "require_proxy": True,
            "maximum_staleness_hours": 24,
        },
        "safety": {"maximum_removal_share": 0.25, "snapshot_count": 10},
    }
    raw.update(overrides)
    return raw


def _policy(**overrides: Any):
    return parse_policy(_policy_raw(**overrides))


# --- The quality gate and the threshold boundary ------------------------


def test_an_offering_scoring_at_the_threshold_is_admitted():
    feed = _feed_with(
        _offering_raw(id="opencode-go:at-threshold", provider_model_id="at-threshold", coding_score=18)
    )
    result = plan(feed=feed, policy=_policy(), health={}, now=NOW)
    assert "opencode-go:at-threshold" in result.report.admitted
    aliases = {e["model_name"] for e in result.config["model_list"]}
    assert "claude-opencode-go-at-threshold" in aliases


def test_an_offering_scoring_below_the_threshold_does_not_appear():
    feed = _feed_with(
        _offering_raw(
            id="opencode-go:below-threshold", provider_model_id="below-threshold", coding_score=17.99
        )
    )
    result = plan(feed=feed, policy=_policy(), health={}, now=NOW)
    assert "opencode-go:below-threshold" not in result.report.admitted
    assert result.config["model_list"] == []


# --- Candidates -----------------------------------------------------------


def test_an_unscored_offering_becomes_a_candidate_reported_never_added_never_dropped():
    feed = _feed_with(
        _offering_raw(id="opencode-go:unscored", provider_model_id="unscored", coding_score=None)
    )
    policy = _policy()

    # Run twice: `plan` is pure, so a Candidate that Policy has not
    # approved is reported on every run, never added and never
    # silently dropped from one run to the next.
    first = plan(feed=feed, policy=policy, health={}, now=NOW)
    second = plan(feed=feed, policy=policy, health={}, now=NOW)

    for result in (first, second):
        assert "opencode-go:unscored" in result.report.candidates
        assert "opencode-go:unscored" not in result.report.admitted


def test_an_approved_candidate_appears_in_the_generated_config():
    feed = _feed_with(
        _offering_raw(
            id="opencode-go:approved-candidate",
            provider_model_id="approved-candidate",
            coding_score=None,
        )
    )
    policy = _policy(approved_candidates=["opencode-go:approved-candidate"])
    result = plan(feed=feed, policy=policy, health={}, now=NOW)

    assert "opencode-go:approved-candidate" in result.report.admitted
    aliases = {e["model_name"] for e in result.config["model_list"]}
    assert "claude-opencode-go-approved-candidate" in aliases


# --- The `coding` capability flag neither gates nor grants ----------------


def test_an_unscored_offering_carrying_the_coding_flag_is_still_a_candidate_not_auto_admitted():
    feed = _feed_with(
        _offering_raw(
            id="opencode-go:unscored-with-flag",
            provider_model_id="unscored-with-flag",
            coding_score=None,
            capabilities=("tool_use", "coding"),
        )
    )
    result = plan(feed=feed, policy=_policy(), health={}, now=NOW)

    assert "opencode-go:unscored-with-flag" in result.report.candidates
    assert "opencode-go:unscored-with-flag" not in result.report.admitted


def test_the_four_sunsetting_offerings_the_operator_runs_lack_the_coding_flag_and_still_appear(
    feed_current, operator_policy
):
    result = plan(feed=feed_current, policy=operator_policy, health={}, now=NOW)

    for offering_id in SUNSETTING_OFFERING_IDS:
        offering = feed_current.offering(offering_id)
        assert offering is not None, f"fixture offering {offering_id!r} not found"
        assert "coding" not in offering.capabilities, offering_id
        assert offering_id in result.report.admitted, offering_id
        assert offering_id in result.report.sunsetting, offering_id


def test_requiring_the_coding_capability_is_not_applied(feed_current, operator_policy):
    """An admitted Offering that lacks the `coding` flag exists. If the
    flag ever gated admission, this would be empty."""
    result = plan(feed=feed_current, policy=operator_policy, health={}, now=NOW)

    admitted_without_flag = [
        offering_id
        for offering_id in result.report.admitted
        if "coding" not in feed_current.offering(offering_id).capabilities
    ]
    assert admitted_without_flag, "expected at least one admitted Offering with no 'coding' flag"


# --- Selection reads listed Offerings -------------------------------------


def test_a_hidden_offering_that_is_not_sunsetting_does_not_appear():
    feed = _feed_with(
        _offering_raw(
            id="opencode-go:hidden-not-sunsetting",
            provider_model_id="hidden-not-sunsetting",
            coding_score=20,
            status="available",
            visibility="hidden",
        )
    )
    result = plan(feed=feed, policy=_policy(), health={}, now=NOW)
    assert "opencode-go:hidden-not-sunsetting" not in result.report.admitted


# --- Sunsetting -------------------------------------------------------------


def test_an_offering_recorded_as_working_which_the_feed_now_reports_leaving_is_kept_and_reported_sunsetting():
    feed = _feed_with(
        _offering_raw(
            id="opencode-go:leaving-but-worked",
            provider_model_id="leaving-but-worked",
            coding_score=20,
            status="retired",
            visibility="hidden",
        )
    )
    health = {
        "opencode-go:leaving-but-worked": OfferingHealth(
            excluded=False,
            last_success_at=datetime(2026, 7, 24, tzinfo=timezone.utc),
            last_attempt_at=datetime(2026, 7, 24, tzinfo=timezone.utc),
        )
    }
    result = plan(feed=feed, policy=_policy(), health=health, now=NOW)

    assert "opencode-go:leaving-but-worked" in result.report.admitted
    assert "opencode-go:leaving-but-worked" in result.report.sunsetting


def test_an_offering_that_has_never_worked_does_not_become_sunsetting():
    """`status=retired` alone is not enough. No Health State record and
    no Feed-recorded `last_success_at` means no evidence it ever
    worked, so it stays an ordinary (non-Sunsetting) Offering. It is
    `listed` here, so it is still admitted through the ordinary path —
    Sunsetting is not why it appears."""
    feed = _feed_with(
        _offering_raw(
            id="opencode-go:leaving-never-worked",
            provider_model_id="leaving-never-worked",
            coding_score=20,
            status="retired",
            visibility="listed",
            last_success_at=None,
        )
    )
    result = plan(feed=feed, policy=_policy(), health={}, now=NOW)

    assert "opencode-go:leaving-never-worked" in result.report.admitted
    assert "opencode-go:leaving-never-worked" not in result.report.sunsetting


def test_a_sunsetting_offering_that_stops_answering_is_excluded_by_the_ordinary_path():
    feed = _feed_with(
        _offering_raw(
            id="opencode-go:sunsetting-then-fails",
            provider_model_id="sunsetting-then-fails",
            coding_score=20,
            status="retired",
            visibility="hidden",
        )
    )
    health = {
        "opencode-go:sunsetting-then-fails": OfferingHealth(
            excluded=True,
            reason="gone",
            bucket="gone",
            last_success_at=datetime(2026, 7, 20, tzinfo=timezone.utc),
            last_attempt_at=datetime(2026, 7, 24, tzinfo=timezone.utc),
            failure_count=1,
        )
    }
    result = plan(feed=feed, policy=_policy(), health=health, now=NOW)

    assert "opencode-go:sunsetting-then-fails" not in result.report.admitted
    assert "opencode-go:sunsetting-then-fails" in result.report.excluded
    assert "opencode-go:sunsetting-then-fails" not in result.report.sunsetting


def test_staleness_is_judged_on_last_success_at_never_on_last_attempt_at():
    """A record with a fresh `last_attempt_at` but no `last_success_at`
    must not read as Sunsetting-eligible. Reading `last_attempt_at`
    instead would wrongly treat a recent failing attempt as evidence
    the Offering still works."""
    feed = _feed_with(
        _offering_raw(
            id="opencode-go:fresh-attempt-no-success",
            provider_model_id="fresh-attempt-no-success",
            coding_score=20,
            status="retired",
            visibility="listed",
            last_success_at=None,
        )
    )
    health = {
        "opencode-go:fresh-attempt-no-success": OfferingHealth(
            excluded=False,
            last_success_at=None,
            last_attempt_at=datetime(2026, 7, 24, tzinfo=timezone.utc),
            failure_count=2,
        )
    }
    result = plan(feed=feed, policy=_policy(), health=health, now=NOW)

    assert "opencode-go:fresh-attempt-no-success" not in result.report.sunsetting
