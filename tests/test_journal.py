"""Tests for `litellm_maintainer.journal`.

Each test name states a rule an operator would recognise. The
Observation Journal is append-only JSON Lines (CONTEXT.md, "Observation
Journal"; ADR 0001).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from litellm_maintainer.classify import Outcome
from litellm_maintainer.journal import append_observation, read_observations, truncate_processed
from litellm_maintainer.reduce import Observation

NOW = datetime(2026, 7, 25, 12, 0, 0, tzinfo=timezone.utc)
OFFERING = "opencode-go:glm-5.2"


def _observation(offset_seconds: int = 0, bucket: str = "self_healing") -> Observation:
    return Observation(
        offering_id=OFFERING,
        observed_at=NOW + timedelta(seconds=offset_seconds),
        outcome=Outcome(bucket=bucket, reset_at=None, reason="quota_exhausted"),
    )


def test_one_append_writes_exactly_one_line(tmp_path: Path):
    path = tmp_path / "state" / "observations.jsonl"
    append_observation(path, _observation())

    lines = path.read_text().splitlines()

    assert len(lines) == 1


def test_many_appends_write_many_lines_and_the_file_stays_valid(tmp_path: Path):
    path = tmp_path / "observations.jsonl"
    for i in range(25):
        append_observation(path, _observation(offset_seconds=i))

    lines = path.read_text().splitlines()
    read = read_observations(path)

    assert len(lines) == 25
    assert len(read.observations) == 25
    assert read.skipped == 0


def test_a_missing_journal_reads_as_an_empty_list(tmp_path: Path):
    path = tmp_path / "does-not-exist.jsonl"

    read = read_observations(path)

    assert read.observations == []
    assert read.skipped == 0


def test_a_malformed_line_is_skipped_and_counted_and_good_lines_still_read(tmp_path: Path):
    path = tmp_path / "observations.jsonl"
    append_observation(path, _observation(offset_seconds=0))
    with open(path, "a") as handle:
        handle.write("not valid json at all\n")
    append_observation(path, _observation(offset_seconds=1))

    read = read_observations(path)

    assert len(read.observations) == 2
    assert read.skipped == 1


def test_a_truncated_final_line_does_not_lose_the_earlier_records(tmp_path: Path):
    path = tmp_path / "observations.jsonl"
    append_observation(path, _observation(offset_seconds=0))
    append_observation(path, _observation(offset_seconds=1))
    with open(path, "a") as handle:
        handle.write('{"offering_id": "opencode-go:glm-5.2", "observed_at": "2026')

    read = read_observations(path)

    assert len(read.observations) == 2
    assert read.skipped == 1


def test_a_round_trip_preserves_the_alias_the_time_and_the_outcome(tmp_path: Path):
    path = tmp_path / "observations.jsonl"
    reset_at = NOW + timedelta(minutes=5)
    observation = Observation(
        offering_id=OFFERING,
        observed_at=NOW,
        outcome=Outcome(bucket="self_healing", reset_at=reset_at, reason="quota_exhausted"),
    )
    append_observation(path, observation)

    read = read_observations(path)

    assert len(read.observations) == 1
    got = read.observations[0]
    assert got.offering_id == OFFERING
    assert got.observed_at == NOW
    assert got.outcome.bucket == "self_healing"
    assert got.outcome.reason == "quota_exhausted"
    assert got.outcome.reset_at == reset_at


def test_truncate_processed_removes_only_entries_at_or_before_the_cutoff(tmp_path: Path):
    path = tmp_path / "observations.jsonl"
    append_observation(path, _observation(offset_seconds=-10))
    append_observation(path, _observation(offset_seconds=0))
    append_observation(path, _observation(offset_seconds=10))

    removed = truncate_processed(path, upto=NOW)

    read = read_observations(path)
    assert removed == 2
    assert len(read.observations) == 1
    assert read.observations[0].observed_at == NOW + timedelta(seconds=10)


def test_truncate_processed_on_a_missing_file_removes_nothing(tmp_path: Path):
    path = tmp_path / "observations.jsonl"

    removed = truncate_processed(path, upto=NOW)

    assert removed == 0
    assert not path.exists() or read_observations(path).observations == []
