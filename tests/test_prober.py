"""Tests for `litellm_maintainer.prober`.

No test makes a network call. Every test injects a fake transport (a
callable that returns a recorded body) and, where pacing matters, a
fake clock (`now` and `sleep`) so a pacing rule is assertable with no
real waiting. Test names use the glossary vocabulary from CONTEXT.md:
Withheld, Excluded, Passthrough Auth, Inconclusive and Candidate are
four different things.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from litellm_maintainer.classify import ANSWERED, NEEDS_OPERATOR, Outcome
from litellm_maintainer.feed import load_feed, parse_feed
from litellm_maintainer.policy import Pacing, load_policy, parse_policy
from litellm_maintainer.prober import (
    ProbeTarget,
    TransportResponse,
    build_probe_url,
    build_worklist,
    format_summary_line,
    probe_offering,
    probe_offerings,
)
from litellm_maintainer.redact import redact
from litellm_maintainer.reduce import HealthState, OfferingHealth, reduce

FIXTURES = Path(__file__).parent / "fixtures" / "classify"
FEED_CURRENT_PATH = Path(__file__).parent / "fixtures" / "feed-current.json"
OPERATOR_POLICY_PATH = Path("/Users/hentol/.config/litellm-maintainer/policy.yaml")

NOW = datetime(2026, 7, 25, 12, 0, 0, tzinfo=timezone.utc)


def _offering_raw(
    offering_id: str,
    *,
    coding_score: float | None = 50.0,
    capabilities: list[str] | None = None,
) -> dict:
    provider_id, _, model_id = offering_id.partition(":")
    return {
        "id": offering_id,
        "provider": {"id": provider_id},
        "provider_model_id": model_id,
        "capabilities": ["tool_use"] if capabilities is None else capabilities,
        "endpoint": {
            "protocol": "openai",
            "base_url": f"https://example.invalid/{provider_id}",
            "model": model_id,
        },
        "pricing": {"kind": "free"},
        "availability": {"status": "available"},
        "quality": {"coding_score": coding_score},
        "policy": {"visibility": "listed"},
    }


def _feed(*offerings: dict):
    return parse_feed(
        {
            "schema_version": "1",
            "providers": [{"id": "acme", "name": "Acme"}],
            "models": list(offerings),
        }
    )


def _policy_dict(**overrides) -> dict:
    base = {
        "providers": {"acme": {"mode": "all"}},
        "quality": {"minimum_coding_score": 18},
        "approved_candidates": [],
        "naming": {
            "alias_prefix": "claude-",
            "provider_labels": {"acme": "acme"},
            "alias_overrides": {},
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
    }
    base.update(overrides)
    return base


def _policy(**overrides):
    return parse_policy(_policy_dict(**overrides))


def _excluded(*, reset_at: datetime | None, last_success_at: datetime | None) -> OfferingHealth:
    return OfferingHealth(
        excluded=True,
        reason="prior failure",
        bucket="self_healing",
        reset_at=reset_at,
        last_success_at=last_success_at,
        last_attempt_at=NOW - timedelta(hours=2),
        failure_count=1,
    )


def _healthy(last_success_at: datetime) -> OfferingHealth:
    return OfferingHealth(
        excluded=False,
        last_success_at=last_success_at,
        last_attempt_at=last_success_at,
        failure_count=0,
    )


# ---------------------------------------------------------------------------
# The worklist comes from Policy.


def test_the_worklist_comes_from_policy_so_an_excluded_offering_is_still_reached():
    feed = _feed(_offering_raw("acme:model-a"))
    policy = _policy()
    health = HealthState(
        offerings={
            "acme:model-a": _excluded(
                reset_at=NOW + timedelta(hours=1),
                last_success_at=NOW - timedelta(days=10),
            )
        }
    )

    worklist = build_worklist(feed=feed, policy=policy, health=health, now=NOW)

    assert [t.key for t in worklist.targets] == ["acme:model-a"]


def test_a_withheld_offering_is_never_probed():
    feed = _feed(_offering_raw("acme:model-a"))
    policy = _policy(withheld={"acme:model-a": "quota unclear"})
    health = HealthState(offerings={})

    worklist = build_worklist(feed=feed, policy=policy, health=health, now=NOW)

    assert worklist.targets == ()
    assert worklist.skipped_withheld == ("acme:model-a",)


def test_a_passthrough_auth_offering_is_never_probed():
    feed = _feed()
    policy = _policy(
        declared=[
            {
                "alias": "claude-caller-model",
                "passthrough_auth": True,
                "litellm_params": {"model": "chatgpt/caller-model"},
            }
        ]
    )
    health = HealthState(offerings={})

    worklist = build_worklist(feed=feed, policy=policy, health=health, now=NOW)

    assert worklist.targets == ()
    assert worklist.skipped_passthrough == ("claude-caller-model",)
    # Still tracked, so its Health State record is not discarded by `reduce`.
    assert "claude-caller-model" in worklist.admitted


def test_an_offering_whose_health_is_fresh_is_skipped():
    feed = _feed(_offering_raw("acme:model-a"))
    policy = _policy()
    health = HealthState(offerings={"acme:model-a": _healthy(NOW - timedelta(hours=1))})

    worklist = build_worklist(feed=feed, policy=policy, health=health, now=NOW)

    assert worklist.targets == ()
    assert worklist.skipped_fresh == ("acme:model-a",)


def test_an_offering_whose_reset_time_has_passed_is_probed():
    feed = _feed(_offering_raw("acme:model-a"))
    policy = _policy()
    health = HealthState(
        offerings={
            "acme:model-a": _excluded(
                reset_at=NOW - timedelta(minutes=1),
                last_success_at=NOW - timedelta(hours=1),
            )
        }
    )

    worklist = build_worklist(feed=feed, policy=policy, health=health, now=NOW)

    assert [t.key for t in worklist.targets] == ["acme:model-a"]


# ---------------------------------------------------------------------------
# The worklist applies the same baseline capability filter `plan` applies.
#
# Every synthetic Offering below passes the provider mode ("all"), carries no
# pricing filter to fail, scores above the quality threshold (default 50, the
# policy minimum is 18), and is not Withheld. The only thing that can make it
# fail is the baseline itself, so a passing test here is evidence the rule
# runs, not evidence of some other gate.


def test_an_offering_without_tool_use_is_not_probed():
    feed = _feed(_offering_raw("acme:model-a", capabilities=[]))
    policy = _policy()
    health = HealthState(offerings={})

    worklist = build_worklist(feed=feed, policy=policy, health=health, now=NOW)

    assert worklist.targets == ()


def test_an_offering_carrying_an_excluded_capability_is_not_probed():
    feed = _feed(
        _offering_raw("acme:model-a", capabilities=["tool_use", "image_generation"])
    )
    policy = _policy()
    health = HealthState(offerings={})

    worklist = build_worklist(feed=feed, policy=policy, health=health, now=NOW)

    assert worklist.targets == ()


def test_control_the_same_offering_is_probed_once_its_baseline_fault_is_removed():
    # Same builder, same score, same policy as the two tests above, with
    # only the baseline fault removed (plain `tool_use`, no excluded
    # capability). Without this control, the two tests above could pass
    # because the builder is broken, not because the baseline rule works.
    feed = _feed(_offering_raw("acme:model-a", capabilities=["tool_use"]))
    policy = _policy()
    health = HealthState(offerings={})

    worklist = build_worklist(feed=feed, policy=policy, health=health, now=NOW)

    assert [t.key for t in worklist.targets] == ["acme:model-a"]


def test_the_worklist_for_the_operators_real_policy_is_pinned():
    # A future change to the baseline, or to any other filter, must not
    # move these counts silently. Both were read from the code, not
    # guessed (`build_worklist` against `feed-current.json` and the
    # operator's real Policy, empty Health State).
    #
    # 68, not the earlier 72. On 2026-07-26 the four direct Claude
    # Declared Offerings were marked Passthrough Auth: the operator
    # routes a Claude subscription from the client through the proxy,
    # so the CALLER holds the credential. The Prober must not probe
    # them — it would measure litellm's fallback to ANTHROPIC_API_KEY,
    # which is not the credential real traffic uses.
    feed = load_feed(FEED_CURRENT_PATH)
    policy = load_policy(OPERATOR_POLICY_PATH)
    health = HealthState(offerings={})

    worklist = build_worklist(feed=feed, policy=policy, health=health, now=NOW)

    assert len(worklist.targets) == 68
    assert len(worklist.skipped_passthrough) == 10
    assert not [t for t in worklist.targets if t.offering is None], (
        "every Declared Offering the operator runs is Passthrough Auth"
    )


# ---------------------------------------------------------------------------
# Pacing: concurrency and minimum interval, per provider, via an injected clock.


def test_each_provider_is_probed_within_its_own_concurrency_limit():
    targets = tuple(
        ProbeTarget(key=f"prov:model-{i}", provider_id="prov") for i in range(4)
    )
    pacing = {
        "default": Pacing(concurrency=1, minimum_interval_seconds=0),
        "prov": Pacing(concurrency=2, minimum_interval_seconds=0),
    }

    lock = threading.Lock()
    active = 0
    peak = 0

    def fake_transport(target: ProbeTarget) -> TransportResponse:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return TransportResponse(http_status=200, body={"choices": [{"message": {}}]})

    probe_offerings(
        targets,
        pacing=pacing,
        transport=fake_transport,
        now=lambda: NOW,
        sleep=lambda seconds: None,
    )

    assert peak == 2


def test_each_provider_is_probed_after_its_own_minimum_interval():
    targets = tuple(
        ProbeTarget(key=f"prov:model-{i}", provider_id="prov") for i in range(3)
    )
    pacing = {
        "default": Pacing(concurrency=1, minimum_interval_seconds=0),
        "prov": Pacing(concurrency=1, minimum_interval_seconds=10),
    }

    class FakeClock:
        def __init__(self, start: datetime) -> None:
            self.value = start
            self.lock = threading.Lock()

        def now(self) -> datetime:
            with self.lock:
                return self.value

        def sleep(self, seconds: float) -> None:
            with self.lock:
                self.value += timedelta(seconds=seconds)

    clock = FakeClock(NOW)
    call_times: list[datetime] = []
    call_lock = threading.Lock()

    def fake_transport(target: ProbeTarget) -> TransportResponse:
        with call_lock:
            call_times.append(clock.now())
        return TransportResponse(http_status=200, body={"choices": [{"message": {}}]})

    probe_offerings(
        targets,
        pacing=pacing,
        transport=fake_transport,
        now=clock.now,
        sleep=clock.sleep,
    )

    assert len(call_times) == 3
    call_times.sort()
    assert call_times[1] - call_times[0] >= timedelta(seconds=10)
    assert call_times[2] - call_times[1] >= timedelta(seconds=10)


# ---------------------------------------------------------------------------
# Retry once on a rate-limit shape.


def test_a_rate_limit_shaped_failure_is_retried_once_after_a_backoff_before_it_counts(
    load_fixture,
):
    rate_limited = load_fixture("classify/opencode-go-rate-limit.json")
    answered_body = {"choices": [{"message": {"role": "assistant", "content": "pong"}}]}

    responses = [
        TransportResponse(http_status=rate_limited["http_status"], body=rate_limited["body"]),
        TransportResponse(http_status=200, body=answered_body),
    ]
    calls: list[TransportResponse] = []

    def fake_transport(target: ProbeTarget) -> TransportResponse:
        response = responses[len(calls)]
        calls.append(response)
        return response

    sleeps: list[float] = []

    outcome = probe_offering(
        ProbeTarget(key="opencode-go:model-a", provider_id="opencode-go"),
        transport=fake_transport,
        now=lambda: NOW,
        sleep=lambda seconds: sleeps.append(seconds),
    )

    assert len(calls) == 2
    assert sleeps == [5.0]
    assert outcome.bucket == ANSWERED


def test_a_probe_that_remains_ambiguous_records_inconclusive_and_health_state_does_not_change(
    load_fixture,
):
    rate_limited = load_fixture("classify/opencode-go-rate-limit.json")

    def fake_transport(target: ProbeTarget) -> TransportResponse:
        return TransportResponse(http_status=rate_limited["http_status"], body=rate_limited["body"])

    sleeps: list[float] = []

    outcome = probe_offering(
        ProbeTarget(key="opencode-go:model-a", provider_id="opencode-go"),
        transport=fake_transport,
        now=lambda: NOW,
        sleep=lambda seconds: sleeps.append(seconds),
    )

    assert outcome.bucket == "inconclusive"
    assert sleeps == [5.0]  # retried once, and only once

    healthy = _healthy(NOW - timedelta(hours=1))
    prior = HealthState(offerings={"opencode-go:model-a": healthy})
    result = reduce(
        prior=prior,
        outcomes={"opencode-go:model-a": outcome},
        observations=[],
        admitted={"opencode-go:model-a"},
        passthrough_auth=set(),
        now=NOW,
    )

    assert result.offerings["opencode-go:model-a"] == healthy


# ---------------------------------------------------------------------------
# Output redaction.


def test_the_printed_summary_redacts_a_credential():
    outcome = Outcome(bucket=NEEDS_OPERATOR, reset_at=None, reason="authentication_failed")
    body = {"error": {"message": "Bad key sk-fake1234567890abcdefFAKE, request denied"}}

    line = format_summary_line("acme:model-a", outcome, body)
    printed = redact(line, {})

    assert "sk-fake1234567890abcdefFAKE" not in printed
    assert "<REDACTED:sk-token>" in printed


# ---------------------------------------------------------------------------
# The live transport builds the completions URL, per protocol. No test here
# makes a network call: `build_probe_url` is pure string work, asserted
# directly (defect 1a, spec-corrections.md #12).


def test_an_openai_shaped_offering_probes_the_chat_completions_path():
    url = build_probe_url("https://opencode.ai/zen/go/v1", "opencode-go")

    assert url == "https://opencode.ai/zen/go/v1/chat/completions"


def test_a_base_url_with_a_trailing_slash_is_not_doubled():
    url = build_probe_url("https://opencode.ai/zen/go/v1/", "opencode-go")

    assert url == "https://opencode.ai/zen/go/v1/chat/completions"


def test_the_qwen_token_plan_probes_the_anthropic_shaped_messages_path():
    url = build_probe_url(
        "https://token-plan.example.invalid/anthropic", "qwencloud-token-plan"
    )

    assert url == "https://token-plan.example.invalid/anthropic/messages"
