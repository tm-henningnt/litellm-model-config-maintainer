"""Tests for `providers/journal_failure_callback.py`.

Each test name states a rule an operator would recognise. The proxy's
failure callback appends to the Observation Journal and never writes
Health State (ADR 0001, "Four files, one writer each").
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "providers"))

from litellm_maintainer import paths  # noqa: E402
from litellm_maintainer.journal import read_observations  # noqa: E402


class _FakeException(Exception):
    """Stands in for a `litellm.exceptions.APIError`."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _kwargs(
    *,
    alias: str = "claude-glm-5.2",
    message: str = "Rate limit reached: retry in 5s.",
    status_code: int = 429,
) -> dict:
    return {
        "model": "opencode-go/glm-5.2",
        "litellm_params": {
            "model": "opencode-go/glm-5.2",
            "metadata": {"model_group": alias},
            "custom_llm_provider": "opencode-go",
        },
        "exception": _FakeException(message, status_code),
    }


def _make_hook(home: Path):
    import journal_failure_callback as hook_module

    return hook_module.ObservationJournalCallback(home=home)


def test_a_failure_appends_exactly_one_journal_entry_naming_the_alias_time_and_outcome(
    tmp_path: Path,
):
    hook = _make_hook(tmp_path)
    end_time = datetime(2026, 7, 25, 12, 0, 0, tzinfo=timezone.utc)

    asyncio.run(
        hook.async_log_failure_event(
            _kwargs(alias="claude-glm-5.2"), None, None, end_time
        )
    )

    read = read_observations(paths.journal_path(tmp_path))
    assert len(read.observations) == 1
    observation = read.observations[0]
    assert observation.offering_id == "claude-glm-5.2"
    assert observation.observed_at == end_time
    assert observation.outcome.bucket in (
        "self_healing",
        "needs_operator",
        "gone",
        "inconclusive",
        "answered",
    )


def test_the_callback_never_raises_even_on_a_broken_input(tmp_path: Path):
    hook = _make_hook(tmp_path)

    # Deliberately broken: `kwargs` is not a dict, `exception` is
    # missing where present, and `end_time` is not a datetime.
    asyncio.run(hook.async_log_failure_event(None, None, None, None))
    asyncio.run(hook.async_log_failure_event({}, None, None, "not-a-time"))
    asyncio.run(
        hook.async_log_failure_event(
            {"litellm_params": {"metadata": {"model_group": 12345}}},
            object(),
            None,
            None,
        )
    )
    asyncio.run(
        hook.async_log_failure_event(
            {"litellm_params": "not-a-dict", "exception": _FakeException("x", 500)},
            None,
            None,
            None,
        )
    )

    # Reaching here at all is the assertion: no call above raised.
    assert True


def test_the_callback_never_writes_health_state(tmp_path: Path):
    hook = _make_hook(tmp_path)
    end_time = datetime(2026, 7, 25, 12, 0, 0, tzinfo=timezone.utc)

    asyncio.run(
        hook.async_log_failure_event(
            _kwargs(alias="claude-glm-5.2", message="quota exceeded, limit: 0"),
            None,
            None,
            end_time,
        )
    )

    health_path = paths.health_path(tmp_path)
    assert not health_path.exists()


def test_an_alias_absent_from_kwargs_records_nothing_rather_than_a_wrong_alias(
    tmp_path: Path,
):
    hook = _make_hook(tmp_path)

    asyncio.run(
        hook.async_log_failure_event(
            {"litellm_params": {}, "exception": _FakeException("boom", 500)},
            None,
            None,
            None,
        )
    )

    read = read_observations(paths.journal_path(tmp_path))
    assert read.observations == []
