"""Tests for ticket 13's `report.py`: the run log, `status`, and the
Feed's own profile picks.

Assert external behaviour, not internal structure. A test name states a
rule an operator would recognise (spec, "What makes a good test
here"). Withheld, Excluded, Candidate and Sunsetting are four different
states (CONTEXT.md); one test per state proves the others are not
confused with it.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

from litellm_maintainer.feed import Feed
from litellm_maintainer.plan import PlanReport
from litellm_maintainer.policy import Policy, Quality, Naming, Safety, Schedule
from litellm_maintainer.redact import build_redaction_map, redact
from litellm_maintainer.reduce import OfferingHealth
from litellm_maintainer.report import (
    ProfilePick,
    append_run_log,
    print_status,
    profile_picks,
    run_log_line,
    status_lines,
)

NOW = datetime(2026, 7, 25, 12, 0, 0, tzinfo=timezone.utc)


def _empty_policy(**overrides) -> Policy:
    defaults = dict(
        providers={},
        quality=Quality(minimum_coding_score=18),
        approved_candidates=(),
        naming=Naming(provider_labels={}, alias_overrides={}, alias_prefix="claude-"),
        withheld={},
        declared=(),
        pacing={},
        schedule=Schedule(
            enabled=False, interval_minutes=60, require_proxy=True, maximum_staleness_hours=24
        ),
        safety=Safety(maximum_removal_share=0.25, snapshot_count=5),
    )
    defaults.update(overrides)
    return Policy(**defaults)


def _feed(profiles: list[dict]) -> Feed:
    return Feed(
        schema_version="1",
        offerings=(),
        providers={},
        profiles=tuple(profiles),
        notices=(),
        raw={},
    )


# --- The run log -----------------------------------------------------------


def test_a_run_that_did_nothing_still_appends_a_log_line(tmp_path):
    path = tmp_path / "state" / "runs.log"
    report = PlanReport()

    append_run_log(path, now=NOW, report=report, notification_count=0, mapping={})

    lines = path.read_text().splitlines()
    assert len(lines) == 1
    assert "notifications=0" in lines[0]
    assert "offered=0" in lines[0]


def test_the_run_log_appends_rather_than_overwrites(tmp_path):
    path = tmp_path / "runs.log"

    append_run_log(path, now=NOW, report=PlanReport(), notification_count=0, mapping={})
    append_run_log(path, now=NOW, report=PlanReport(), notification_count=1, mapping={})

    lines = path.read_text().splitlines()
    assert len(lines) == 2


def test_a_credential_value_in_a_run_log_line_is_redacted(tmp_path):
    path = tmp_path / "runs.log"
    mapping = {"sk-super-secret-value": "<REDACTED:MY_KEY>"}
    report = PlanReport(admitted=("provider:sk-super-secret-value",))

    append_run_log(path, now=NOW, report=report, notification_count=0, mapping=mapping)

    text = path.read_text()
    assert "sk-super-secret-value" not in text


# --- status: Excluded ------------------------------------------------------


def test_status_prints_an_excluded_offering_with_its_reason_and_expected_return():
    policy = _empty_policy()
    reset_at = datetime(2026, 7, 29, 21, 45, 0, tzinfo=timezone.utc)
    report = PlanReport(excluded=("qwencloud-token-plan:glm-5",))
    health = {
        "qwencloud-token-plan:glm-5": OfferingHealth(
            excluded=True, reason="quota_exhausted", bucket="self_healing", reset_at=reset_at
        )
    }

    lines = status_lines(policy=policy, health=health, report=report, now=NOW)

    excluded_line = next(l for l in lines if l.strip().startswith("qwencloud-token-plan:glm-5"))
    assert "quota_exhausted" in excluded_line
    assert "2026-07-29T21:45:00" in excluded_line


def test_status_says_plainly_when_an_excluded_offering_has_no_expected_return():
    policy = _empty_policy()
    report = PlanReport(excluded=("groq:some-model",))
    health = {
        "groq:some-model": OfferingHealth(excluded=True, reason="gateway_error", bucket="self_healing")
    }

    lines = status_lines(policy=policy, health=health, report=report, now=NOW)

    excluded_line = next(l for l in lines if l.strip().startswith("groq:some-model"))
    assert "no expected return" in excluded_line
    # An empty field is never printed for the missing reset time.
    assert excluded_line.strip().endswith("no expected return")


# --- status: the four states never get confused for each other ------------


def test_status_distinguishes_withheld_from_excluded_candidate_and_sunsetting():
    policy = _empty_policy(withheld={"openrouter:qwen/qwen3-coder:free": "vendor retired the free slug"})
    report = PlanReport(
        excluded=("groq:excluded-model",),
        withheld=("openrouter:qwen/qwen3-coder:free",),
        candidates=("provider:candidate-model",),
        sunsetting=("opencode-go:sunsetting-model",),
        admitted=("opencode-go:sunsetting-model",),
        aliases={"opencode-go:sunsetting-model": "claude-sunsetting-model"},
    )
    health = {"groq:excluded-model": OfferingHealth(excluded=True, reason="gateway_error", bucket="self_healing")}

    lines = "\n".join(status_lines(policy=policy, health=health, report=report, now=NOW))

    assert "openrouter:qwen/qwen3-coder:free" in lines
    assert "vendor retired the free slug" in lines
    withheld_section = lines.split("Withheld:")[1].split("Sunsetting:")[0]
    assert "groq:excluded-model" not in withheld_section
    assert "provider:candidate-model" not in withheld_section


def test_status_distinguishes_excluded_from_withheld_candidate_and_sunsetting():
    policy = _empty_policy(withheld={"other:withheld-model": "billing unclear"})
    report = PlanReport(
        excluded=("groq:excluded-model",),
        withheld=("other:withheld-model",),
        candidates=("provider:candidate-model",),
        sunsetting=(),
    )
    health = {"groq:excluded-model": OfferingHealth(excluded=True, reason="gateway_error", bucket="self_healing")}

    lines = "\n".join(status_lines(policy=policy, health=health, report=report, now=NOW))

    excluded_section = lines.split("Excluded:")[1].split("Withheld:")[0]
    assert "groq:excluded-model" in excluded_section
    assert "other:withheld-model" not in excluded_section
    assert "provider:candidate-model" not in excluded_section


def test_status_distinguishes_candidate_from_withheld_excluded_and_sunsetting():
    policy = _empty_policy(withheld={"other:withheld-model": "billing unclear"})
    report = PlanReport(
        excluded=("groq:excluded-model",),
        withheld=("other:withheld-model",),
        candidates=("provider:candidate-model",),
        sunsetting=(),
    )
    health = {}

    lines = "\n".join(status_lines(policy=policy, health=health, report=report, now=NOW))

    candidates_section = lines.split("Awaiting approval (Candidates):")[1]
    assert "provider:candidate-model" in candidates_section
    assert "groq:excluded-model" not in candidates_section
    assert "other:withheld-model" not in candidates_section


def test_status_distinguishes_sunsetting_from_withheld_excluded_and_candidate():
    policy = _empty_policy(withheld={"other:withheld-model": "billing unclear"})
    report = PlanReport(
        excluded=("groq:excluded-model",),
        withheld=("other:withheld-model",),
        candidates=("provider:candidate-model",),
        sunsetting=("opencode-go:sunsetting-model",),
        admitted=("opencode-go:sunsetting-model",),
        aliases={"opencode-go:sunsetting-model": "claude-sunsetting-model"},
    )
    health = {"groq:excluded-model": OfferingHealth(excluded=True, reason="gateway_error", bucket="self_healing")}

    lines = "\n".join(status_lines(policy=policy, health=health, report=report, now=NOW))

    sunsetting_section = lines.split("Sunsetting:")[1].split("Awaiting approval")[0]
    assert "opencode-go:sunsetting-model" in sunsetting_section
    assert "groq:excluded-model" not in sunsetting_section
    assert "other:withheld-model" not in sunsetting_section
    assert "provider:candidate-model" not in sunsetting_section


# --- The Feed's profile picks -----------------------------------------------


def _pick_raw(*, offering_id="cline:anthropic/claude-opus-5", expires_at="2026-07-26T16:30:02.833Z"):
    return {
        "id": "best-coder",
        "display_name": "Best Coding Model",
        "object": "profile",
        "selection": {
            "model_offering_id": offering_id,
            "selected_at": "2026-07-25T16:30:02.833Z",
            "expires_at": expires_at,
        },
    }


def test_the_report_names_each_profile_pick_and_whether_it_is_offered():
    feed = _feed([_pick_raw(offering_id="cline:anthropic/claude-opus-5")])

    picks = profile_picks(feed, admitted=frozenset({"cline:anthropic/claude-opus-5"}), now=NOW)

    assert picks == (
        ProfilePick(
            profile_id="best-coder",
            display_name="Best Coding Model",
            offering_id="cline:anthropic/claude-opus-5",
            offered=True,
        ),
    )


def test_a_profile_pick_not_yet_offered_is_marked_as_such():
    feed = _feed([_pick_raw(offering_id="cline:some/other-model")])

    picks = profile_picks(feed, admitted=frozenset(), now=NOW)

    assert picks[0].offered is False


def test_an_expired_pick_is_treated_as_absent():
    feed = _feed([_pick_raw(expires_at="2026-07-20T00:00:00.000Z")])  # before NOW

    picks = profile_picks(feed, admitted=frozenset(), now=NOW)

    assert picks == ()


def test_a_pick_at_its_expiry_instant_is_treated_as_absent():
    feed = _feed([_pick_raw(expires_at=NOW.isoformat().replace("+00:00", "Z"))])

    picks = profile_picks(feed, admitted=frozenset(), now=NOW)

    assert picks == ()


def test_a_missing_profile_collection_reduces_the_report_and_does_not_fail_the_run():
    feed = _feed([])

    picks = profile_picks(feed, admitted=frozenset(), now=NOW)

    assert picks == ()


def test_a_profile_with_an_unfamiliar_id_still_reports_rather_than_crashing():
    feed = _feed(
        [
            {
                "id": "brand-new-pick-nobody-has-seen",
                "display_name": "A New Pick",
                "selection": {
                    "model_offering_id": "cline:something",
                    "selected_at": "2026-07-25T16:30:02.833Z",
                    "expires_at": "2026-07-26T16:30:02.833Z",
                },
            }
        ]
    )

    picks = profile_picks(feed, admitted=frozenset(), now=NOW)

    assert len(picks) == 1
    assert picks[0].profile_id == "brand-new-pick-nobody-has-seen"


def test_a_profile_with_an_unexpected_field_shape_reduces_the_report_and_does_not_fail_the_run():
    # `selection` is a string, not an object: a shape this tool does not
    # recognise. Must be dropped, never raise.
    feed = _feed([{"id": "odd-shape", "display_name": "Odd", "selection": "not-an-object"}])

    picks = profile_picks(feed, admitted=frozenset(), now=NOW)

    assert picks == ()


def test_a_profile_missing_its_offering_id_reduces_the_report_and_does_not_fail_the_run():
    feed = _feed(
        [
            {
                "id": "no-offering",
                "selection": {
                    "selected_at": "2026-07-25T16:30:02.833Z",
                    "expires_at": "2026-07-26T16:30:02.833Z",
                },
            }
        ]
    )

    picks = profile_picks(feed, admitted=frozenset(), now=NOW)

    assert picks == ()


def test_one_malformed_pick_does_not_hide_the_others_in_the_same_feed():
    feed = _feed(
        [
            {"id": "broken", "selection": "not-an-object"},
            _pick_raw(offering_id="cline:anthropic/claude-opus-5"),
        ]
    )

    picks = profile_picks(feed, admitted=frozenset({"cline:anthropic/claude-opus-5"}), now=NOW)

    assert len(picks) == 1
    assert picks[0].offering_id == "cline:anthropic/claude-opus-5"


def test_the_four_profiles_in_feed_current_all_parse_without_error(load_fixture):
    from litellm_maintainer.feed import parse_feed

    feed = parse_feed(load_fixture("feed-current.json"))

    # Every expires_at in this fixture is in the past relative to
    # today's real date, so an explicit past `now` shows them present,
    # proving the code path runs; a `now` far in the future shows them
    # all expired.
    past = datetime(2026, 7, 25, 16, 31, 0, tzinfo=timezone.utc)
    picks = profile_picks(feed, admitted=frozenset(), now=past)
    assert len(picks) == 4

    far_future = datetime(2030, 1, 1, tzinfo=timezone.utc)
    assert profile_picks(feed, admitted=frozenset(), now=far_future) == ()


def test_status_names_profile_picks_when_a_feed_is_given():
    policy = _empty_policy()
    report = PlanReport(admitted=("cline:anthropic/claude-opus-5",))
    feed = _feed([_pick_raw(offering_id="cline:anthropic/claude-opus-5")])

    lines = "\n".join(status_lines(policy=policy, health={}, report=report, feed=feed, now=NOW))

    assert "Best Coding Model" in lines
    assert "offered" in lines


# --- Redaction ---------------------------------------------------------


def test_a_credential_value_in_a_status_line_is_redacted(tmp_path, capsys):
    env_path = tmp_path / ".env.local"
    env_path.write_text("MY_KEY=sk-super-secret-value-1234567890\n")
    mapping = build_redaction_map(env_path)
    policy = _empty_policy(withheld={"provider:sk-super-secret-value-1234567890": "kept for the test"})
    report = PlanReport(withheld=("provider:sk-super-secret-value-1234567890",))

    print_status(policy=policy, health={}, report=report, feed=None, now=NOW, mapping=mapping, out=sys.stdout)

    captured = capsys.readouterr()
    assert "sk-super-secret-value-1234567890" not in captured.out
    assert "<REDACTED:MY_KEY>" in captured.out


def test_a_base_url_from_a_declared_offering_is_redacted_when_it_matches_the_redaction_map():
    # redact() maps whole credential VALUES read from an env file, and
    # applies a regex net for a bare `sk-...` token or a `Bearer ...`
    # header (litellm_maintainer.redact). It does not hold a general
    # "looks like a URL" rule, so a base URL is redacted only when it
    # is itself one of the mapped values (for example, the operator put
    # a private host in the same .env.local the redaction map is built
    # from) or embeds a `sk-...`/`Bearer ...` credential. Demonstrated
    # here rather than assumed.
    mapping = {"https://private-gateway.example.internal": "<REDACTED:BASE_URL>"}
    text = "model uses base_url https://private-gateway.example.internal/v1"

    result = redact(text, mapping)

    assert "private-gateway.example.internal" not in result
    assert "<REDACTED:BASE_URL>" in result
