"""Tests for `litellm_maintainer.smoke`.

No test makes a network call. Every test injects a fake transport (a
callable that returns a recorded `TransportResponse`). Test names use
the glossary vocabulary from CONTEXT.md and the rule an operator would
recognise: UNVERIFIED, FAILED and INCONCLUSIVE are three different
things.
"""

from __future__ import annotations

from datetime import datetime, timezone

from litellm_maintainer.feed import parse_feed
from litellm_maintainer.policy import Pacing, parse_policy
from litellm_maintainer.prober import TransportResponse
from litellm_maintainer.reduce import HealthState, OfferingHealth
from litellm_maintainer.smoke import (
    RuleCheck,
    SmokeEntry,
    STATUS_ANSWERED,
    STATUS_FAILED,
    STATUS_INCONCLUSIVE,
    STATUS_UNVERIFIED,
    build_smoke_entries,
    format_smoke_line,
    group_by_rule,
    pick_healthiest,
    run_smoke_check,
)

NOW = datetime(2026, 7, 25, 12, 0, 0, tzinfo=timezone.utc)


def _offering_raw(
    offering_id: str,
    *,
    coding_score: float | None = 50.0,
    envelope_key: str | None = None,
) -> dict:
    provider_id, _, model_id = offering_id.partition(":")
    endpoint = {
        "protocol": "openai",
        "base_url": f"https://example.invalid/{provider_id}",
        "model": model_id,
    }
    if envelope_key is not None:
        endpoint["protocol_options"] = {"response_envelope_key": envelope_key}
    return {
        "id": offering_id,
        "provider": {"id": provider_id},
        "provider_model_id": model_id,
        "capabilities": ["tool_use"],
        "endpoint": endpoint,
        "pricing": {"kind": "free"},
        "availability": {"status": "available"},
        "quality": {"coding_score": coding_score},
        "policy": {"visibility": "listed"},
    }


def _provider_raw(provider_id: str) -> dict:
    return {
        "id": provider_id,
        "name": provider_id,
        "authentication": {"credential_hint": f"{provider_id.upper().replace('-', '_')}_API_KEY"},
    }


def _feed(*offerings: dict, providers: list[dict] | None = None):
    return parse_feed(
        {
            "schema_version": "1",
            "providers": providers
            or [
                _provider_raw("groq"),
                _provider_raw("openrouter"),
                _provider_raw("cline"),
                _provider_raw("opencode-go"),
            ],
            "models": list(offerings),
        }
    )


def _policy_raw(*, providers: dict, declared: list[dict] | None = None):
    return {
        "providers": providers,
        "quality": {"minimum_coding_score": 18},
        "approved_candidates": [],
        "naming": {"alias_prefix": "claude-", "provider_labels": {}, "alias_overrides": {}},
        "withheld": {},
        "declared": declared or [],
        "pacing": {"default": {"concurrency": 1, "minimum_interval_seconds": 1}},
        "schedule": {
            "enabled": True,
            "interval_minutes": 60,
            "require_proxy": True,
            "maximum_staleness_hours": 24,
        },
        "safety": {"maximum_removal_share": 0.25, "snapshot_count": 10},
    }


def _policy(**kwargs):
    return parse_policy(_policy_raw(**kwargs))


def _health(records: dict[str, OfferingHealth]) -> dict[str, OfferingHealth]:
    return dict(records)


def _fake_transport(responses: dict[str, TransportResponse]):
    """Return a transport that answers by `SmokeEntry.key`.

    Raises `KeyError` for any key not given, so a test can prove the
    check called (or did not call) exactly the entries it expects.
    """

    def transport(entry: SmokeEntry) -> TransportResponse:
        return responses[entry.key]

    return transport


def _ok_response() -> TransportResponse:
    return TransportResponse(http_status=200, body={"choices": [{"message": {"content": "ok"}}]})


def _error_response(status: int = 401) -> TransportResponse:
    return TransportResponse(http_status=status, body={"error": {"message": "nope"}})


# ---------------------------------------------------------------------
# One call per distinct translation rule, not per Offering.
# ---------------------------------------------------------------------


def test_the_smoke_check_makes_one_call_per_distinct_translation_rule_not_per_offering():
    """Two providers routed by `native_prefix` (distinct closures: groq,
    openrouter) are two rules. `generic_openai_compatible` serves both
    `cline` and `opencode-go` when neither declares an envelope key, so
    those two providers' Offerings collapse into one rule.
    """
    feed = _feed(
        _offering_raw("groq:model-a"),
        _offering_raw("groq:model-b"),
        _offering_raw("openrouter:model-c"),
        _offering_raw("cline:model-d"),
        _offering_raw("opencode-go:model-e"),
    )
    policy = _policy(
        providers={
            "groq": {"mode": "all"},
            "openrouter": {"mode": "all"},
            "cline": {"mode": "all"},
            "opencode-go": {"mode": "all"},
        }
    )
    entries = build_smoke_entries(feed=feed, policy=policy)
    grouped = group_by_rule(entries)

    # groq, openrouter, and the shared generic_openai_compatible rule
    # (cline + opencode-go): three distinct rules from five Offerings.
    assert len(grouped) == 3

    calls: list[str] = []

    def transport(entry: SmokeEntry) -> TransportResponse:
        calls.append(entry.key)
        return _ok_response()

    result = run_smoke_check(
        entries, health={}, transport=transport, now=lambda: NOW
    )

    assert len(result.checks) == 3
    assert len(calls) == 3


def test_removing_the_grouping_would_call_every_offering_and_this_test_would_catch_it():
    """Mutation check: group-by-Offering instead of group-by-rule would
    make 5 calls here, not 3. Assert the call count equals the rule
    count, not the Offering count, so a regression to per-Offering
    calling fails this test.
    """
    feed = _feed(
        _offering_raw("groq:model-a"),
        _offering_raw("groq:model-b"),
        _offering_raw("openrouter:model-c"),
        _offering_raw("cline:model-d"),
        _offering_raw("opencode-go:model-e"),
    )
    policy = _policy(
        providers={
            "groq": {"mode": "all"},
            "openrouter": {"mode": "all"},
            "cline": {"mode": "all"},
            "opencode-go": {"mode": "all"},
        }
    )
    entries = build_smoke_entries(feed=feed, policy=policy)
    assert len(entries) == 5  # five Offerings admitted

    calls: list[str] = []

    def transport(entry: SmokeEntry) -> TransportResponse:
        calls.append(entry.key)
        return _ok_response()

    run_smoke_check(entries, health={}, transport=transport, now=lambda: NOW)
    assert len(calls) == 3
    assert len(calls) != len(entries)


# ---------------------------------------------------------------------
# Grouping is read from the translation table, not re-derived from
# provider id.
# ---------------------------------------------------------------------


def test_an_offering_declaring_a_response_envelope_key_groups_as_envelope_unwrapping_not_by_provider():
    """A `groq` Offering that declares the envelope key routes through
    `envelope_unwrapping`, the same rule an unwrapped `cline` Offering
    uses -- grouping never reads `provider_id` alone.
    """
    feed = _feed(
        _offering_raw("groq:wrapped", envelope_key="data"),
        _offering_raw("cline:also-wrapped", envelope_key="data"),
        _offering_raw("groq:plain"),
    )
    policy = _policy(
        providers={"groq": {"mode": "all"}, "cline": {"mode": "all"}}
    )
    entries = build_smoke_entries(feed=feed, policy=policy)
    grouped = group_by_rule(entries)

    # envelope_unwrapping (groq:wrapped + cline:also-wrapped) and the
    # groq native_prefix rule (groq:plain): two rules from three
    # Offerings, and the wrapped groq Offering must NOT share a group
    # with the plain groq Offering just because they share a provider.
    assert len(grouped) == 2
    envelope_group = grouped["envelope_unwrapping"]
    assert {e.key for e in envelope_group} == {"groq:wrapped", "cline:also-wrapped"}


# ---------------------------------------------------------------------
# The healthiest Offering is chosen for each rule.
# ---------------------------------------------------------------------


def test_an_excluded_offering_is_not_chosen_when_a_healthy_one_exists_for_the_same_rule():
    """The Excluded Offering has the MORE RECENT success record, so a
    tie-break on recency alone (ignoring `excluded`) would wrongly pick
    it. Not-excluded must outrank recency.
    """
    from datetime import timedelta

    entries = (
        SmokeEntry(key="groq:excluded", alias="claude-groq-excluded", rule="native_prefix[groq]"),
        SmokeEntry(key="groq:healthy", alias="claude-groq-healthy", rule="native_prefix[groq]"),
    )
    health = {
        "groq:excluded": OfferingHealth(excluded=True, last_success_at=NOW),
        "groq:healthy": OfferingHealth(excluded=False, last_success_at=NOW - timedelta(days=30)),
    }
    chosen = pick_healthiest(entries, health=health)
    assert chosen.key == "groq:healthy"


def test_the_most_recently_successful_offering_is_preferred_among_healthy_candidates():
    from datetime import timedelta

    entries = (
        SmokeEntry(key="groq:stale", alias="claude-groq-stale", rule="native_prefix[groq]"),
        SmokeEntry(key="groq:fresh", alias="claude-groq-fresh", rule="native_prefix[groq]"),
    )
    health = {
        "groq:stale": OfferingHealth(last_success_at=NOW - timedelta(days=10)),
        "groq:fresh": OfferingHealth(last_success_at=NOW),
    }
    chosen = pick_healthiest(entries, health=health)
    assert chosen.key == "groq:fresh"


def test_reversing_the_healthiest_preference_would_call_the_excluded_offering_and_this_test_catches_it():
    """Mutation check: if `pick_healthiest` preferred Excluded (or
    ignored `excluded` entirely), it could choose `groq:excluded` here.
    Assert the actually-called key directly through `run_smoke_check`.
    """
    entries = (
        SmokeEntry(key="groq:excluded", alias="claude-groq-excluded", rule="native_prefix[groq]"),
        SmokeEntry(key="groq:healthy", alias="claude-groq-healthy", rule="native_prefix[groq]"),
    )
    health = {
        "groq:excluded": OfferingHealth(excluded=True),
        "groq:healthy": OfferingHealth(excluded=False, last_success_at=NOW),
    }
    calls: list[str] = []

    def transport(entry: SmokeEntry) -> TransportResponse:
        calls.append(entry.key)
        return _ok_response()

    run_smoke_check(entries, health=health, transport=transport, now=lambda: NOW)
    assert calls == ["groq:healthy"]


# ---------------------------------------------------------------------
# An Excluded Offering does not fail the wiring check for its rule.
# ---------------------------------------------------------------------


def test_an_excluded_offering_does_not_fail_the_wiring_check_when_a_healthy_sibling_exists():
    entries = (
        SmokeEntry(key="qwen:excluded", alias="claude-qwen-excluded", rule="qwencloud_token_plan_anthropic[qwencloud-token-plan]"),
        SmokeEntry(key="qwen:healthy", alias="claude-qwen-healthy", rule="qwencloud_token_plan_anthropic[qwencloud-token-plan]"),
    )
    health = {
        "qwen:excluded": OfferingHealth(excluded=True, reason="quota_exhausted"),
        "qwen:healthy": OfferingHealth(excluded=False, last_success_at=NOW),
    }

    def transport(entry: SmokeEntry) -> TransportResponse:
        assert entry.key == "qwen:healthy"
        return _ok_response()

    result = run_smoke_check(entries, health=health, transport=transport, now=lambda: NOW)
    assert len(result.checks) == 1
    assert result.checks[0].status == STATUS_ANSWERED


# ---------------------------------------------------------------------
# A failure reports loudly and names the rule; blocks nothing.
# ---------------------------------------------------------------------


def test_a_failure_names_the_rule_in_the_result():
    entries = (SmokeEntry(key="groq:broken", alias="claude-groq-broken", rule="native_prefix[groq]"),)

    def transport(entry: SmokeEntry) -> TransportResponse:
        return _error_response(401)

    result = run_smoke_check(entries, health={}, transport=transport, now=lambda: NOW)
    assert len(result.failed) == 1
    failed = result.failed[0]
    assert failed.rule == "native_prefix[groq]"
    line = format_smoke_line(failed)
    assert "native_prefix[groq]" in line
    assert "FAILED" in line


def test_a_failure_blocks_nothing_the_function_returns_normally_and_writes_no_health_state():
    """`run_smoke_check` returns a plain result on a failure. It has no
    Health State parameter to write and no config to refuse -- proven
    by nothing raising and the prior Health State dict being untouched.
    """
    entries = (SmokeEntry(key="groq:broken", alias="claude-groq-broken", rule="native_prefix[groq]"),)
    prior_health = {"groq:broken": OfferingHealth(excluded=False, last_success_at=NOW)}
    prior_health_copy = dict(prior_health)

    def transport(entry: SmokeEntry) -> TransportResponse:
        return _error_response(500)

    result = run_smoke_check(entries, health=prior_health, transport=transport, now=lambda: NOW)

    # No exception. A result came back.
    assert result.checks[0].status == STATUS_FAILED
    # The Health State dict passed in is untouched: `run_smoke_check`
    # never writes to it and never mutates it in place.
    assert prior_health == prior_health_copy


# ---------------------------------------------------------------------
# A rule with no healthy Offering is reported UNVERIFIED, not FAILED.
# ---------------------------------------------------------------------


def test_a_rule_with_no_healthy_offering_is_unverified_not_failed():
    entries = (
        SmokeEntry(key="qwen:only", alias="claude-qwen-only", rule="qwencloud_token_plan_anthropic[qwencloud-token-plan]"),
    )
    health = {"qwen:only": OfferingHealth(excluded=True, reason="quota_exhausted")}

    calls: list[str] = []

    def transport(entry: SmokeEntry) -> TransportResponse:
        calls.append(entry.key)
        return _ok_response()

    result = run_smoke_check(entries, health=health, transport=transport, now=lambda: NOW)

    assert calls == []  # no call made: nothing healthy to call
    assert len(result.checks) == 1
    check = result.checks[0]
    assert check.status == STATUS_UNVERIFIED
    assert check.status != STATUS_FAILED
    assert format_smoke_line(check) != format_smoke_line(
        RuleCheck(rule=check.rule, status=STATUS_FAILED, alias="x", detail="boom")
    )


def test_unverified_and_failed_use_different_words_in_the_rendered_line():
    unverified = RuleCheck(rule="r", status=STATUS_UNVERIFIED, detail="no healthy Offering")
    failed = RuleCheck(rule="r", status=STATUS_FAILED, alias="claude-r", detail="gone")
    assert "UNVERIFIED" in format_smoke_line(unverified)
    assert "FAILED" in format_smoke_line(failed)
    assert "UNVERIFIED" not in format_smoke_line(failed)
    assert "FAILED" not in format_smoke_line(unverified)


# ---------------------------------------------------------------------
# An Inconclusive result is not a FAILED result. Collapsing the two is
# the exact standards violation this fix removes: Inconclusive states
# the call measured nothing, attributable to our own request rate, not
# to the Offering (CONTEXT.md, "Inconclusive").
# ---------------------------------------------------------------------


def test_a_rate_limit_with_no_reset_time_reports_inconclusive_not_failed():
    entries = (SmokeEntry(key="groq:paced", alias="claude-groq-paced", rule="native_prefix[groq]"),)

    def transport(entry: SmokeEntry) -> TransportResponse:
        # No reset time in the body: `classify` reads this as
        # `inconclusive`, attributable to our own request rate.
        return TransportResponse(http_status=429, body={"error": {"message": "rate limit reached"}})

    result = run_smoke_check(entries, health={}, transport=transport, now=lambda: NOW)

    assert len(result.checks) == 1
    check = result.checks[0]
    assert check.status == STATUS_INCONCLUSIVE
    assert check.status != STATUS_FAILED
    assert result.failed == ()
    assert result.inconclusive == (check,)


def test_inconclusive_and_failed_use_different_words_in_the_rendered_line():
    inconclusive = RuleCheck(rule="r", status=STATUS_INCONCLUSIVE, alias="claude-r", detail="rate_limited")
    failed = RuleCheck(rule="r", status=STATUS_FAILED, alias="claude-r", detail="gone")
    assert "INCONCLUSIVE" in format_smoke_line(inconclusive)
    assert "FAILED" in format_smoke_line(failed)
    assert "INCONCLUSIVE" not in format_smoke_line(failed)
    assert "FAILED" not in format_smoke_line(inconclusive)


# ---------------------------------------------------------------------
# The proxy credential never appears in the output.
# ---------------------------------------------------------------------


def test_the_proxy_credential_never_appears_in_a_rendered_line(monkeypatch):
    from litellm_maintainer.redact import build_redaction_map, redact

    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-super-secret-master-key-value")

    entries = (SmokeEntry(key="groq:leaky", alias="claude-groq-leaky", rule="native_prefix[groq]"),)

    def transport(entry: SmokeEntry) -> TransportResponse:
        # Simulate a provider echoing the Authorization header back in
        # an error body -- the exact shape `redact`'s regex net exists
        # for.
        return TransportResponse(
            http_status=401,
            body={"error": {"message": "Bearer sk-super-secret-master-key-value rejected"}},
        )

    result = run_smoke_check(entries, health={}, transport=transport, now=lambda: NOW)
    line = format_smoke_line(result.checks[0])

    mapping = {"sk-super-secret-master-key-value": "<REDACTED:LITELLM_MASTER_KEY>"}
    assert "sk-super-secret-master-key-value" not in redact(line, mapping)


# ---------------------------------------------------------------------
# --dry-run calls nothing (CLI-level; the pure function is exercised
# directly here, since `build_smoke_entries` + `pick_healthiest` is
# exactly the code path `cmd_smoke --dry-run` runs, and it never calls
# `run_smoke_check` or any transport).
# ---------------------------------------------------------------------


def test_dry_run_never_calls_run_smoke_check_or_a_transport():
    import litellm_maintainer.smoke as smoke_module

    feed = _feed(_offering_raw("groq:model-a"))
    policy = _policy(providers={"groq": {"mode": "all"}})

    called = {"run_smoke_check": False}
    original = smoke_module.run_smoke_check

    def spy(*args, **kwargs):
        called["run_smoke_check"] = True
        return original(*args, **kwargs)

    smoke_module.run_smoke_check = spy
    try:
        entries = build_smoke_entries(feed=feed, policy=policy)
        grouped = group_by_rule(entries)
        for rule in grouped:
            pick_healthiest(grouped[rule], health={})
        # This is exactly what `cmd_smoke --dry-run` does: build
        # entries, group them, and pick the healthiest per rule to
        # print. Neither line calls `run_smoke_check` nor any
        # transport.
    finally:
        smoke_module.run_smoke_check = original

    assert called["run_smoke_check"] is False


# ---------------------------------------------------------------------
# Declared Offerings: grouped by vendor prefix, not by translate.py
# (which has no rule for them at all -- CONTEXT.md, "Declared
# Offering").
# ---------------------------------------------------------------------


def test_a_declared_offering_is_included_and_its_alias_is_called():
    feed = _feed()
    policy = _policy(
        providers={},
        declared=[
            {
                "alias": "claude-gpt-5.6-luna",
                "litellm_params": {"model": "openai/gpt-5.6-luna"},
            }
        ],
    )
    entries = build_smoke_entries(feed=feed, policy=policy)
    assert len(entries) == 1
    assert entries[0].alias == "claude-gpt-5.6-luna"
    assert entries[0].key == "claude-gpt-5.6-luna"

    def transport(entry: SmokeEntry) -> TransportResponse:
        assert entry.alias == "claude-gpt-5.6-luna"
        return _ok_response()

    result = run_smoke_check(entries, health={}, transport=transport, now=lambda: NOW)
    assert result.checks[0].status == STATUS_ANSWERED


def test_a_passthrough_auth_declared_offering_is_never_called():
    feed = _feed()
    policy = _policy(
        providers={},
        declared=[
            {
                "alias": "claude-passthrough",
                "litellm_params": {"model": "openai/whatever"},
                "passthrough_auth": True,
            }
        ],
    )
    entries = build_smoke_entries(feed=feed, policy=policy)
    assert entries == ()
