"""Tests for `litellm_maintainer.watcher`.

Each test name states a rule an operator would recognise. No test
sleeps in real time: the clock and the sleep function are both fakes
the test drives by hand.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from litellm_maintainer.classify import Outcome
from litellm_maintainer.journal import append_observation
from litellm_maintainer.reduce import Observation
from litellm_maintainer.watcher import JournalWatcher

NOW = datetime(2026, 7, 25, 12, 0, 0, tzinfo=timezone.utc)
OFFERING = "opencode-go:glm-5.2"
PASSTHROUGH_ALIAS = "claude-cline-glm-5.2"


class _FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now


class _Recorder:
    def __init__(self) -> None:
        self.confirmed: list[str] = []
        self.run_count = 0

    def confirm(self, offering_id: str) -> None:
        self.confirmed.append(offering_id)

    def run_maintainer(self) -> None:
        self.run_count += 1


def _observation(
    offering_id: str, bucket: str, reason: str = "quota_exhausted", offset_seconds: int = 0
) -> Observation:
    return Observation(
        offering_id=offering_id,
        observed_at=NOW + timedelta(seconds=offset_seconds),
        outcome=Outcome(bucket=bucket, reset_at=None, reason=reason),
    )


def _watcher(tmp_path: Path, recorder: _Recorder, clock: _FakeClock) -> JournalWatcher:
    # Dispatch through the recorder on every call, rather than binding
    # `recorder.confirm` once, so a test can swap `recorder.confirm` or
    # `recorder.run_maintainer` after the watcher is built.
    return JournalWatcher(
        path=tmp_path / "observations.jsonl",
        confirm=lambda offering_id: recorder.confirm(offering_id),
        run_maintainer=lambda: recorder.run_maintainer(),
        clock=clock,
        sleep=lambda _seconds: None,
        interval_seconds=1.0,
    )


def test_a_new_journal_entry_triggers_a_run_within_the_polling_interval(tmp_path: Path):
    recorder = _Recorder()
    clock = _FakeClock(NOW)
    watcher = _watcher(tmp_path, recorder, clock)
    path = tmp_path / "observations.jsonl"

    # Nothing has been written yet: the first poll finds nothing new.
    result = watcher.poll_once()
    assert result.ran_maintainer is False
    assert recorder.run_count == 0

    ticks = 0

    def stop() -> bool:
        nonlocal ticks
        ticks += 1
        if ticks == 2:
            append_observation(path, _observation(OFFERING, "self_healing"))
        return ticks > 3

    watcher.run_forever(stop=stop)

    assert recorder.run_count == 1


def test_a_quota_failure_acts_with_no_confirming_probe(tmp_path: Path):
    recorder = _Recorder()
    clock = _FakeClock(NOW)
    watcher = _watcher(tmp_path, recorder, clock)
    path = tmp_path / "observations.jsonl"
    append_observation(
        path, _observation(OFFERING, "self_healing", reason="quota_exhausted")
    )

    result = watcher.poll_once()

    assert result.ran_maintainer is True
    assert result.confirmed == []
    assert recorder.confirmed == []
    assert recorder.run_count == 1


def test_an_ambiguous_failure_triggers_a_confirming_probe_before_anything_changes(
    tmp_path: Path,
):
    recorder = _Recorder()
    clock = _FakeClock(NOW)
    watcher = _watcher(tmp_path, recorder, clock)
    path = tmp_path / "observations.jsonl"
    append_observation(
        path, _observation(OFFERING, "inconclusive", reason="rate_limited")
    )

    order: list[str] = []
    recorder.confirm = lambda offering_id: order.append(f"confirm:{offering_id}")  # type: ignore[method-assign]
    recorder.run_maintainer = lambda: order.append("run")  # type: ignore[method-assign]

    result = watcher.poll_once()

    assert order == [f"confirm:{OFFERING}", "run"]
    assert result.confirmed == [OFFERING]
    assert result.ran_maintainer is True


def test_a_failure_on_a_passthrough_auth_offering_is_recorded_and_does_not_exclude_it(
    tmp_path: Path,
):
    # The watcher does not know, and must not need to know, which
    # Offerings are Passthrough Auth. `reduce` alone applies that
    # exemption (CONTEXT.md, "Passthrough Auth"; reduce.py). This test
    # shows the watcher treats such a failure exactly like any other
    # decisive one: it records it and triggers a run, with no
    # Passthrough Auth argument anywhere in its own seam.
    recorder = _Recorder()
    clock = _FakeClock(NOW)
    watcher = _watcher(tmp_path, recorder, clock)
    path = tmp_path / "observations.jsonl"
    append_observation(
        path,
        _observation(PASSTHROUGH_ALIAS, "self_healing", reason="quota_exhausted"),
    )

    result = watcher.poll_once()

    assert result.ran_maintainer is True
    assert recorder.confirmed == []
    assert recorder.run_count == 1


def test_a_second_poll_with_no_new_entry_does_nothing(tmp_path: Path):
    recorder = _Recorder()
    clock = _FakeClock(NOW)
    watcher = _watcher(tmp_path, recorder, clock)
    path = tmp_path / "observations.jsonl"
    append_observation(path, _observation(OFFERING, "self_healing"))

    first = watcher.poll_once()
    second = watcher.poll_once()

    assert first.ran_maintainer is True
    assert second.ran_maintainer is False
    assert recorder.run_count == 1


def test_a_journal_rotation_does_not_replay_already_processed_entries(tmp_path: Path):
    recorder = _Recorder()
    clock = _FakeClock(NOW)
    watcher = _watcher(tmp_path, recorder, clock)
    path = tmp_path / "observations.jsonl"
    append_observation(path, _observation(OFFERING, "self_healing"))

    watcher.poll_once()
    assert recorder.run_count == 1

    # The maintainer rotated the Journal down to nothing, then a fresh
    # failure arrived a minute later.
    path.write_text("")
    append_observation(path, _observation(OFFERING, "self_healing", offset_seconds=60))

    result = watcher.poll_once()

    assert result.new_observations == 1
    assert recorder.run_count == 2
