"""Ticket 09: a Policy source entry declares what each window slot measures.

`codexbar` fills `primary`, `secondary` and `tertiary` with a different
KIND per provider (`docs/gotchas.md`, "codexbar's three window slots do
not mean one thing"). Claude, ClinePass and OpenCode Go use nested time
windows, where the worst one binds the whole Allowance. Gemini uses one
quota per MODEL: its free plan states `Pro` 100% spent while `Flash` and
`Flash Lite` state 0%. Binding on the worst reports the whole Allowance
drained while two of its three models answer.

This file pins the fix at the Route level, mirroring
`test_sub_allowance_binding.py`'s own harness: a `headroom.sources` entry
may name what `primary`, `secondary` and `tertiary` measure, and a named
slot becomes a Sub-allowance that binds only the Route naming it.

The Gemini Reading below is built from the shape already measured in
`tests/fixtures/codexbar-sample.json`'s own `gemini` entry: `primary`
100% (an unset-sentinel `resetsAt`), `secondary` and `tertiary` both 0%,
every `windowMinutes` 1440.
"""

from __future__ import annotations

from datetime import datetime, timezone

from litellm_maintainer import guidance
from litellm_maintainer.codexbar import CodexbarIdentity, CodexbarReading, CodexbarWindow
from litellm_maintainer.feed import parse_feed
from litellm_maintainer.headroom import HeadroomRecord, HeadroomState
from litellm_maintainer.plan import PlanReport
from litellm_maintainer.policy import parse_policy

NOW = datetime(2026, 7, 28, 21, 0, tzinfo=timezone.utc)

FEED_RAW = {
    "schema_version": "1.0.0",
    "feed": {"generated_at": "2026-07-29T20:00:00Z"},
    "providers": [{"id": "openrouter", "name": "OpenRouter"}],
    "models": [
        {
            "id": "openrouter:vendor/scored",
            "provider": {"id": "openrouter"},
            "provider_model_id": "vendor/scored",
            "canonical_model": {"id": "vendor/scored"},
            "capabilities": ["chat", "coding", "tool_use"],
            "pricing": {"kind": "free", "metering": "tokens"},
            "availability": {"status": "available"},
            "quality": {"coding_score": 60.0},
            "policy": {"visibility": "listed"},
            "endpoint": {},
        }
    ],
}

GEMINI_ALLOWANCE = "pool:example-gemini"
GEMINI_SOURCE = "codexbar:gemini/operator@example.com"

GEMINI_PRO = {
    "alias": "claude-gemini-pro",
    "entitlement_pool": "example-gemini",
    "sub_allowance": True,
    "sub_allowance_window": "gemini-pro",
    "litellm_params": {"model": "gemini/gemini-pro"},
}
GEMINI_FLASH = {
    "alias": "claude-gemini-flash",
    "entitlement_pool": "example-gemini",
    "sub_allowance": True,
    "sub_allowance_window": "gemini-flash",
    "litellm_params": {"model": "gemini/gemini-flash"},
}
GEMINI_FLASH_LITE = {
    "alias": "claude-gemini-flash-lite",
    "entitlement_pool": "example-gemini",
    "sub_allowance": True,
    "sub_allowance_window": "gemini-flash-lite",
    "litellm_params": {"model": "gemini/gemini-flash-lite"},
}
# An ordinary sibling on the same pool naming no Sub-allowance at all. Its
# Alias contains "gemini-pro" on purpose: nothing may infer a slot id from
# an Alias, so this Route must never bind as though it named one.
GEMINI_ORDINARY = {
    "alias": "claude-gemini-pro-ordinary",
    "entitlement_pool": "example-gemini",
    "litellm_params": {"model": "gemini/gemini-ordinary"},
}


def _policy(declared, *, windows):
    source: dict = {"source": GEMINI_SOURCE}
    if windows is not None:
        source["windows"] = windows
    return parse_policy(
        {
            "providers": {"openrouter": {"mode": "all"}},
            "quality": {"minimum_coding_score": 10},
            "approved_candidates": [],
            "naming": {
                "alias_prefix": "claude-",
                "provider_labels": {"openrouter": "or"},
                "alias_overrides": {},
            },
            "withheld": {},
            "declared": declared,
            "pacing": {"default": {"concurrency": 1, "minimum_interval_seconds": 1}},
            "schedule": {
                "enabled": True,
                "interval_minutes": 60,
                "require_proxy": False,
                "maximum_staleness_hours": 24,
            },
            "safety": {"maximum_removal_share": 0.25, "snapshot_count": 10},
            "headroom": {"sources": {GEMINI_ALLOWANCE: source}},
        }
    )


def _gemini_reading(
    *, primary: float = 100, secondary: float = 0, tertiary: float = 0
) -> CodexbarReading:
    return CodexbarReading(
        provider="gemini",
        identity=CodexbarIdentity(provider_id="gemini", account_email="operator@example.com"),
        primary=CodexbarWindow(used_percent=primary, window_minutes=1440, resets_at=None),
        secondary=CodexbarWindow(used_percent=secondary, window_minutes=1440, resets_at=None),
        tertiary=CodexbarWindow(used_percent=tertiary, window_minutes=1440, resets_at=None),
        extra_windows=(),
        updated_at="2026-07-28T20:52:30Z",
        error=None,
    )


def _headroom_state(reading: CodexbarReading) -> HeadroomState:
    return HeadroomState(
        records={
            GEMINI_ALLOWANCE: HeadroomRecord(
                allowance_id=GEMINI_ALLOWANCE,
                source=GEMINI_SOURCE,
                reading=reading,
                read_at="2026-07-28T21:00:00Z",
            )
        }
    )


def _derive(*, declared, admitted, headroom_state, windows):
    return guidance.derive(
        feed=parse_feed(FEED_RAW),
        policy=_policy(declared, windows=windows),
        health={},
        report=PlanReport(
            admitted=admitted,
            aliases={"openrouter:vendor/scored": "claude-or-scored"},
        ),
        now=NOW,
        headroom_state=headroom_state,
    )


def _route(answer, alias):
    for row in answer.rows:
        for route in row.routes:
            if route.alias == alias:
                return route
    raise AssertionError(f"no Route for {alias!r}")  # pragma: no cover


_ALL_WINDOWS = {
    "primary": "gemini-pro",
    "secondary": "gemini-flash",
    "tertiary": "gemini-flash-lite",
}


# --- Gemini maps correctly, from one Reading --------------------------------


def test_gemini_pro_binds_100_percent_and_flash_binds_0_percent():
    answer = _derive(
        declared=[GEMINI_PRO, GEMINI_FLASH, GEMINI_FLASH_LITE],
        admitted=("claude-gemini-pro", "claude-gemini-flash", "claude-gemini-flash-lite"),
        headroom_state=_headroom_state(_gemini_reading()),
        windows=_ALL_WINDOWS,
    )

    pro = _route(answer, "claude-gemini-pro")
    flash = _route(answer, "claude-gemini-flash")
    flash_lite = _route(answer, "claude-gemini-flash-lite")

    assert pro.headroom is not None
    assert pro.headroom.used_percent == 100
    assert flash.headroom is not None
    assert flash.headroom.used_percent == 0
    assert flash_lite.headroom is not None
    assert flash_lite.headroom.used_percent == 0


def test_every_slot_named_leaves_the_allowance_with_no_headroom_of_its_own():
    # An ordinary Route naming no Sub-allowance at all reads `None`, not a
    # figure borrowed from whichever named slot happens to read worst:
    # nothing then caps the Allowance as a whole.
    answer = _derive(
        declared=[GEMINI_PRO, GEMINI_FLASH, GEMINI_FLASH_LITE, GEMINI_ORDINARY],
        admitted=(
            "claude-gemini-pro",
            "claude-gemini-flash",
            "claude-gemini-flash-lite",
            "claude-gemini-pro-ordinary",
        ),
        headroom_state=_headroom_state(_gemini_reading()),
        windows=_ALL_WINDOWS,
    )

    ordinary = _route(answer, "claude-gemini-pro-ordinary")

    assert ordinary.headroom is None


# --- A named slot leaves the parent, an unnamed one still binds ------------


def test_a_named_slot_does_not_drag_the_parent_figure():
    # Only 'primary' (100%) is named. 'secondary' (20%) and 'tertiary'
    # (0%) stay parent windows, so an ordinary Route reads the worst of
    # THOSE two -- 20% -- never the 100% a reader that ignored the named
    # slot would report.
    answer = _derive(
        declared=[GEMINI_PRO, GEMINI_ORDINARY],
        admitted=("claude-gemini-pro", "claude-gemini-pro-ordinary"),
        headroom_state=_headroom_state(_gemini_reading(secondary=20, tertiary=0)),
        windows={"primary": "gemini-pro"},
    )

    ordinary = _route(answer, "claude-gemini-pro-ordinary")

    assert ordinary.headroom is not None
    assert ordinary.headroom.used_percent == 20


def test_an_unnamed_slot_still_binds_every_route():
    # 'secondary' (20%) names no Sub-allowance, so it stays a parent
    # window and reaches every Route on the Allowance -- including the one
    # that DOES name its own Sub-allowance, since containment runs one
    # way (parent in, sub-allowance not out).
    answer = _derive(
        declared=[GEMINI_PRO],
        admitted=("claude-gemini-pro",),
        headroom_state=_headroom_state(_gemini_reading(primary=0, secondary=20, tertiary=0)),
        windows={"primary": "gemini-pro"},
    )

    pro = _route(answer, "claude-gemini-pro")

    # gemini-pro's own slot (primary) reads 0%, but the unnamed parent
    # window (secondary, 20%) still reaches it.
    assert pro.headroom is not None
    assert pro.headroom.used_percent == 20


def test_the_gemini_pro_route_binds_on_its_own_slot_when_it_is_worse():
    answer = _derive(
        declared=[GEMINI_PRO, GEMINI_ORDINARY],
        admitted=("claude-gemini-pro", "claude-gemini-pro-ordinary"),
        headroom_state=_headroom_state(_gemini_reading(primary=100, secondary=20, tertiary=0)),
        windows={"primary": "gemini-pro"},
    )

    pro = _route(answer, "claude-gemini-pro")
    ordinary = _route(answer, "claude-gemini-pro-ordinary")

    # gemini-pro's own slot (100%) is worse than the parent (20%), so it
    # binds on its own figure -- the ordinary sibling still reads the
    # parent alone.
    assert pro.headroom is not None
    assert pro.headroom.used_percent == 100
    assert ordinary.headroom is not None
    assert ordinary.headroom.used_percent == 20


# --- Nothing is inferred from an Alias --------------------------------------


def test_nothing_infers_a_slot_id_from_an_alias():
    # GEMINI_ORDINARY's Alias contains "gemini-pro", and 'primary' (the
    # slot named "gemini-pro") reads 100%. A reader that pattern-matched
    # the Alias would wrongly bind this Route on it. It must instead read
    # the parent alone (20%), because it names no `sub_allowance_window`.
    answer = _derive(
        declared=[GEMINI_ORDINARY],
        admitted=("claude-gemini-pro-ordinary",),
        headroom_state=_headroom_state(_gemini_reading(primary=100, secondary=20, tertiary=0)),
        windows={"primary": "gemini-pro"},
    )

    ordinary = _route(answer, "claude-gemini-pro-ordinary")

    assert ordinary.headroom is not None
    assert ordinary.headroom.used_percent == 20


def test_an_unmatched_sub_allowance_window_id_reads_the_parent_alone():
    # "gemini-pro-typo" matches neither an extraRateWindows id nor a
    # declared slot id. It must fall back to the parent's own figure
    # rather than crash or silently read as absent.
    typo = {**GEMINI_PRO, "sub_allowance_window": "gemini-pro-typo"}
    answer = _derive(
        declared=[typo],
        admitted=("claude-gemini-pro",),
        headroom_state=_headroom_state(_gemini_reading(primary=100, secondary=20, tertiary=0)),
        windows={"primary": "gemini-pro"},
    )

    pro = _route(answer, "claude-gemini-pro")

    assert pro.headroom is not None
    assert pro.headroom.used_percent == 20
