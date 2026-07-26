"""Tests for `litellm_maintainer.doctor`.

`diagnose` is pure: every test builds its own Policy, Feed and Health
State in memory (`policy.parse_policy`, `feed.parse_feed`, a plain dict
of `reduce.OfferingHealth`) and passes them straight in. No test reads
a file or the network.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from litellm_maintainer.doctor import Check, Diagnosis, diagnose, render_text
from litellm_maintainer.feed import parse_feed
from litellm_maintainer.policy import parse_policy
from litellm_maintainer.reduce import OfferingHealth

NOW = datetime(2026, 7, 26, 12, 0, 0, tzinfo=timezone.utc)


def _feed_raw():
    return {
        "schema_version": "1",
        "feed": {"generated_at": "2026-07-26T00:00:00Z"},
        "providers": [
            {
                "id": "openrouter",
                "name": "OpenRouter",
                "default_base_url": "https://openrouter.ai/api/v1",
                "authentication": {"credential_hint": "OPENROUTER_API_KEY"},
            },
        ],
        "models": [
            {
                "id": "openrouter:vendor/coder-large",
                "provider": {"id": "openrouter"},
                "provider_model_id": "vendor/coder-large",
                "capabilities": ["tool_use"],
                "endpoint": {},
                "pricing": {"kind": "free"},
                "availability": {"status": "available"},
                "quality": {"coding_score": 40},
                "policy": {"visibility": "public"},
            },
        ],
    }


def _policy_raw(**overrides):
    raw = {
        "providers": {"openrouter": {"mode": "all"}},
        "quality": {"minimum_coding_score": 20},
        "approved_candidates": [],
        "naming": {
            "provider_labels": {"openrouter": "openrouter"},
            "alias_overrides": {},
            "alias_prefix": "claude-",
        },
        "withheld": {},
        "declared": [],
        "pacing": {"default": {"concurrency": 2, "minimum_interval_seconds": 5}},
        "schedule": {
            "enabled": True,
            "interval_minutes": 60,
            "require_proxy": True,
            "maximum_staleness_hours": 24,
        },
        "safety": {"maximum_removal_share": 0.25, "snapshot_count": 10},
        "feed": {"url": "https://example.invalid/feed.json", "maximum_age_hours": 24},
    }
    raw.update(overrides)
    return raw


@pytest.fixture
def feed():
    return parse_feed(_feed_raw())


@pytest.fixture
def policy():
    return parse_policy(_policy_raw())


def _healthy_record() -> OfferingHealth:
    return OfferingHealth(
        excluded=False,
        last_success_at=NOW - timedelta(hours=1),
        last_attempt_at=NOW - timedelta(hours=1),
        failure_count=0,
    )


def _all_ok_kwargs(policy, feed):
    return dict(
        policy=policy,
        feed=feed,
        health={"openrouter:vendor/coder-large": _healthy_record()},
        feed_document_metadata={"generated_at": "2026-07-26T00:00:00Z"},
        environ={"OPENROUTER_API_KEY": "set"},
        proxy_ok=True,
        now=NOW,
    )


def test_every_check_passing_gives_diagnosis_ok_true(policy, feed):
    diagnosis = diagnose(**_all_ok_kwargs(policy, feed))
    assert diagnosis.ok is True


def test_one_failing_check_gives_diagnosis_ok_false(policy, feed):
    kwargs = _all_ok_kwargs(policy, feed)
    kwargs["proxy_ok"] = False
    diagnosis = diagnose(**kwargs)
    assert diagnosis.ok is False


def test_missing_credential_variable_produces_a_failed_check_naming_it(policy, feed):
    kwargs = _all_ok_kwargs(policy, feed)
    kwargs["environ"] = {}
    diagnosis = diagnose(**kwargs)
    check = next(c for c in diagnosis.checks if c.name == "credential.openrouter")
    assert check.ok is False
    assert "OPENROUTER_API_KEY" in check.detail


def test_set_credential_variable_produces_a_passing_check(policy, feed):
    diagnosis = diagnose(**_all_ok_kwargs(policy, feed))
    check = next(c for c in diagnosis.checks if c.name == "credential.openrouter")
    assert check.ok is True


def test_stale_feed_document_produces_a_failed_check_naming_its_age(policy, feed):
    kwargs = _all_ok_kwargs(policy, feed)
    kwargs["feed_document_metadata"] = {"generated_at": "2026-07-01T00:00:00Z"}
    diagnosis = diagnose(**kwargs)
    check = next(c for c in diagnosis.checks if c.name == "feed_document.age")
    assert check.ok is False
    assert "h ago" in check.detail or "generated_at" in check.detail


def test_fresh_feed_document_produces_a_passing_check(policy, feed):
    diagnosis = diagnose(**_all_ok_kwargs(policy, feed))
    check = next(c for c in diagnosis.checks if c.name == "feed_document.age")
    assert check.ok is True


def test_proxy_ok_false_produces_a_failed_check_and_does_not_raise(policy, feed):
    kwargs = _all_ok_kwargs(policy, feed)
    kwargs["proxy_ok"] = False
    diagnosis = diagnose(**kwargs)
    check = next(c for c in diagnosis.checks if c.name == "proxy.reachable")
    assert check.ok is False


def test_empty_health_state_produces_a_failed_check_naming_probe(policy, feed):
    kwargs = _all_ok_kwargs(policy, feed)
    kwargs["health"] = {}
    diagnosis = diagnose(**kwargs)
    check = next(c for c in diagnosis.checks if c.name == "health_state.populated")
    assert check.ok is False
    assert check.remedy is not None
    assert "probe" in check.remedy


def test_provider_with_no_health_state_record_produces_a_failed_check_naming_it(policy, feed):
    kwargs = _all_ok_kwargs(policy, feed)
    kwargs["health"] = {}
    diagnosis = diagnose(**kwargs)
    check = next(c for c in diagnosis.checks if c.name == "health_state.probed.openrouter")
    assert check.ok is False
    assert "openrouter" in check.detail


def test_withheld_entry_for_offering_absent_from_feed_produces_a_failed_check(feed):
    policy = parse_policy(
        _policy_raw(withheld={"openrouter:vendor/no-longer-published": "reason"})
    )
    kwargs = _all_ok_kwargs(policy, feed)
    diagnosis = diagnose(**kwargs)
    check = next(
        c for c in diagnosis.checks if c.name == "withheld.openrouter:vendor/no-longer-published"
    )
    assert check.ok is False


def test_every_failed_check_carries_a_non_empty_remedy(policy, feed):
    kwargs = _all_ok_kwargs(policy, feed)
    kwargs["environ"] = {}
    kwargs["proxy_ok"] = False
    kwargs["health"] = {}
    kwargs["feed_document_metadata"] = {}
    diagnosis = diagnose(**kwargs)
    for check in diagnosis.checks:
        if not check.ok:
            assert check.remedy


def test_render_text_runs_on_an_empty_and_a_full_diagnosis(policy, feed):
    empty = Diagnosis(checks=())
    assert render_text(empty)

    full = diagnose(**_all_ok_kwargs(policy, feed))
    assert render_text(full)

    kwargs = _all_ok_kwargs(policy, feed)
    kwargs["proxy_ok"] = False
    failing = diagnose(**kwargs)
    text = render_text(failing)
    assert "FAIL" in text


def test_as_dict_output_is_json_serialisable(policy, feed):
    diagnosis = diagnose(**_all_ok_kwargs(policy, feed))
    json.dumps(diagnosis.as_dict())
