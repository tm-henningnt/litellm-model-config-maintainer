"""Fold Probe outcomes and Journal observations into the next Health State.

`reduce` is pure. It takes the prior Health State, this run's Probe
outcomes, the new Observation Journal entries, and the set of Offerings
Policy currently admits. It returns the next Health State. It performs
no input or output: no network, no filesystem, no clock read, no
environment read. The current time is always the `now` parameter.

See CONTEXT.md for Health State, Excluded, Withheld and Passthrough
Auth. See `.scratch/maintainer-v1/spec.md`, sections "Failure
classification", "Recovery does not need a probe" and "Seam 2: reduce".
Health State is written only by the maintainer (ADR 0001), through
`litellm_maintainer.health.write_health`, the only function that ever
calls `reduce` and persists its result. Nothing else may write that
file.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime

from litellm_maintainer.classify import (
    ANSWERED,
    INCONCLUSIVE,
    REASON_AUTHENTICATION_FAILED,
    REASON_QUOTA_EXHAUSTED,
    Bucket,
    Outcome,
    Reason,
)

# A per-Offering key is the Discovered Offering id (`<provider>:<id>`),
# or, for a Declared Offering, its Alias. Whichever id Policy uses to
# admit the Offering is the id `reduce` reads back from `outcomes`,
# `observations` and `admitted`. Use the same id everywhere.
OfferingKey = str

# A Passthrough Auth Offering's credentials come from the calling
# client, not the proxy (CONTEXT.md, "Passthrough Auth"). A quota
# exhaustion or an authentication failure belongs to that one caller,
# not to the Offering, so neither Excludes it, whatever the bucket a
# quota exhaustion carries (`self_healing` with a reset time, or
# `needs_operator` with a zero limit). Every other reason still
# Excludes it, including a gateway error, a timeout and a rate limit.
_PASSTHROUGH_EXEMPT_REASONS: frozenset[Reason] = frozenset(
    {REASON_QUOTA_EXHAUSTED, REASON_AUTHENTICATION_FAILED}
)


@dataclass(frozen=True)
class OfferingHealth:
    """What we know now about one Offering.

    `excluded` states whether the Generator must leave this Offering
    out. `reason` is the classify `Reason` that produced this record
    (see `classify.REASONS`), or `None` when the Offering has never
    failed. It names the condition: a quota exhaustion, a gateway
    error, and so on. `bucket` is the classify bucket `reason`
    produced, or `None` when the Offering has never failed. `bucket`
    names the consequence; `reason` names the condition. `reset_at` is
    the time a recorded failure states it clears by itself, or `None`.

    Read `last_success_at` for staleness, never `last_checked_at` (this
    record has no such field, on purpose). `last_success_at` advances
    only on an `answered` outcome. `last_attempt_at` advances on every
    Probe or Journal entry that reaches this record, success or
    failure, but not on an Inconclusive one, which touches nothing.

    `failure_count` counts consecutive failures. An `answered` outcome
    resets it to zero.
    """

    excluded: bool = False
    reason: Reason | None = None
    bucket: Bucket | None = None
    reset_at: datetime | None = None
    last_success_at: datetime | None = None
    last_attempt_at: datetime | None = None
    failure_count: int = 0


_EMPTY_RECORD = OfferingHealth()


@dataclass(frozen=True)
class HealthState:
    """The machine's record of every Offering it has ever heard from.

    `offerings` maps an Offering key to its `OfferingHealth`. An
    Offering with no entry has never been probed or observed.

    `skipped_records` counts a record `read_health` could not parse.
    `read_health` (`litellm_maintainer.health`) keeps every record that
    does parse and only skips the bad one; it never discards the whole
    file for one bad record. A caller reports a non-zero count to the
    operator. `reduce`'s own result always carries `0` here: this field
    is `read_health`'s to set, never `reduce`'s.
    """

    offerings: dict[OfferingKey, OfferingHealth] = field(default_factory=dict)
    skipped_records: int = 0


@dataclass(frozen=True)
class Observation:
    """One entry from the Observation Journal.

    The proxy appends one `Observation` per failure it serves to a real
    caller. `offering_id` is the Offering key (see `OfferingKey`).
    `observed_at` is when the proxy served the request. `outcome` is
    the `classify.Outcome` the proxy's failure callback computed.

    `providers/journal_failure_callback.py` writes these. This is where
    it finds the type.
    """

    offering_id: OfferingKey
    observed_at: datetime
    outcome: Outcome


def reduce(
    *,
    prior: HealthState,
    outcomes: dict[OfferingKey, Outcome],
    observations: list[Observation],
    admitted: set[OfferingKey],
    passthrough_auth: set[OfferingKey],
    now: datetime,
) -> HealthState:
    """Return the next Health State.

    Precedence rule, for an Offering that has both a Probe outcome and
    one or more Journal observations this run: apply every event in
    chronological order, oldest first, with the Probe outcome always
    last. A Probe outcome carries the timestamp `now`. That timestamp is
    never earlier than a Journal observation's `observed_at`, because a
    Journal entry reports something that already happened. The last
    event applied wins. A Probe is a deliberate, current measurement.
    This order lets a Probe confirm or override the very Journal entries
    that made the Prober decide to measure in the first place. Every
    event still updates `failure_count` and `last_attempt_at` on its way
    through.

    An Inconclusive outcome leaves the prior record untouched, not even
    `last_attempt_at`. It states that the attempt measured nothing.

    An `answered` outcome clears an exclusion, sets `last_success_at`
    and `last_attempt_at` to the event time, and resets `failure_count`
    to zero.

    A failing outcome (`self_healing`, `needs_operator`, `gone`)
    Excludes the Offering. The one exception: the Offering is
    Passthrough Auth and `outcome.reason` is a quota exhaustion or an
    authentication failure, whatever the bucket. A quota exhaustion
    carries `self_healing` when the message states a non-zero limit,
    and `needs_operator` when the limit is zero. An authentication
    failure always carries `needs_operator`. Either belongs to the
    caller whose credentials failed, not to the Offering. So it is
    recorded (`reason`, `bucket`, `failure_count`, `last_attempt_at` all
    update), but `excluded` does not become `True`. Every other reason
    still Excludes a Passthrough Auth Offering, including a gateway
    error, a timeout and a rate limit. Those conditions describe the
    Offering itself, not one caller's credentials.

    An Offering with no event this run, whose prior record is Excluded
    and whose `reset_at` has passed (`reset_at <= now`), clears its
    exclusion with no Probe. A `reset_at` still in the future keeps the
    exclusion. A `reset_at` exactly equal to `now` counts as passed:
    the reset already names the instant recovery begins.

    A record for an Offering `admitted` no longer contains is discarded.

    `reduce` mutates neither `prior` nor any argument, and returns the
    same result for the same inputs.
    """
    events: dict[OfferingKey, list[tuple[datetime, Outcome]]] = {}
    for observation in observations:
        events.setdefault(observation.offering_id, []).append(
            (observation.observed_at, observation.outcome)
        )
    for key, outcome in outcomes.items():
        events.setdefault(key, []).append((now, outcome))

    keys = set(prior.offerings) | set(events)

    next_offerings: dict[OfferingKey, OfferingHealth] = {}
    for key in keys:
        record = prior.offerings.get(key, _EMPTY_RECORD)
        key_events = events.get(key)
        if key_events is None:
            next_offerings[key] = _apply_reset_expiry(record, now=now)
            continue
        key_events.sort(key=lambda item: item[0])
        is_passthrough = key in passthrough_auth
        for at, outcome in key_events:
            record = _apply_outcome(record, outcome, at=at, is_passthrough=is_passthrough)
        next_offerings[key] = record

    admitted_offerings = {key: record for key, record in next_offerings.items() if key in admitted}
    return HealthState(offerings=admitted_offerings)


def _apply_reset_expiry(record: OfferingHealth, *, now: datetime) -> OfferingHealth:
    """Clear an exclusion whose reset time has passed, with no Probe.

    Leave every other record untouched. `reset_at <= now` counts as
    passed.
    """
    if not record.excluded or record.reset_at is None:
        return record
    if record.reset_at > now:
        return record
    return replace(record, excluded=False, reason=None, bucket=None, reset_at=None)


def _apply_outcome(
    record: OfferingHealth, outcome: Outcome, *, at: datetime, is_passthrough: bool
) -> OfferingHealth:
    """Fold one Outcome, at one time, onto one record."""
    if outcome.bucket == INCONCLUSIVE:
        return record

    if outcome.bucket == ANSWERED:
        return replace(
            record,
            excluded=False,
            reason=None,
            bucket=None,
            reset_at=None,
            last_success_at=at,
            last_attempt_at=at,
            failure_count=0,
        )

    exempt = is_passthrough and outcome.reason in _PASSTHROUGH_EXEMPT_REASONS
    return replace(
        record,
        excluded=record.excluded if exempt else True,
        reason=outcome.reason,
        bucket=outcome.bucket,
        reset_at=outcome.reset_at,
        last_attempt_at=at,
        failure_count=record.failure_count + 1,
    )
