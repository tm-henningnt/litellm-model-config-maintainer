"""
Records real proxy failures into the Observation Journal.

The maintainer learns from real traffic. When a request through the
proxy fails, this hook classifies the failure and appends one entry to
the Observation Journal (CONTEXT.md, "Observation Journal"). It never
writes Health State. Only the maintainer writes Health State, by
reducing the Journal (ADR 0001, "Four files, one writer each").

## What this hook receives, and what it does not

litellm calls `async_log_failure_event(kwargs, response_obj, start_time,
end_time)` on every failed call when the handler is registered as a
callback. `kwargs` is litellm's internal `model_call_details`. Verified
live against litellm 1.93.0 (installed in `.venv`) by registering a spy
`CustomLogger` and driving a real failing call through `litellm.Router`:

- The Alias is `kwargs["litellm_params"]["metadata"]["model_group"]`.
  This is the `model_name` the client asked the proxy for — the Router
  sets it, not the resolved deployment. `kwargs["model"]` is the
  resolved model instead (e.g. `"gpt-4"`), which is the wrong value
  here.
- The failure is `kwargs["exception"]`, a `litellm.exceptions.APIError`
  subclass. Its `.status_code` and `.message` are set. `isinstance` of
  `litellm.exceptions.Timeout` marks a transport-level condition with
  no provider response at all.
- **The raw provider body is not reachable.** litellm parses the
  provider's HTTP response before this hook ever runs, and does not
  keep the parsed JSON on the exception: `exception.body` and
  `exception.response.text` were both empty in every case tried,
  including a live 429 from a local server returning a JSON error
  object. The only survivor is the flattened message string, on
  `exception.message` and duplicated in
  `kwargs["standard_logging_object"]["error_information"]["error_message"]`.
  This hook therefore builds a synthetic body, `{"error": {"message":
  <that string>}}`, for `classify` to read. `classify` only ever reads
  the message text and the HTTP status (see `classify.py`), so the
  synthetic body carries everything it needs; only a field beyond
  those two would be lost, and no rule in `classify` reads one.

## Never raises

A logging hook must never raise into the proxy: the request already
failed, and an exception here would break error handling for a
response the client is waiting on. Every step below runs inside a
`try`/`except Exception`, and a failure to derive any one field simply
narrows what gets recorded, down to recording nothing.

## No hand-maintained list

This hook derives the Alias from the call it just observed. It holds no
list of Aliases, unlike an earlier version of `chatgpt_role_fix.py`
that did and went stale without a symptom.

## Install

Copy this file next to your `config.yaml`, then register it:

```yaml
litellm_settings:
  callbacks:
    - journal_failure_callback.observation_journal_callback
```

The Journal path comes from `litellm_maintainer.paths.journal_path()`,
which reads `$LITELLM_MAINTAINER_HOME` (default
`~/.config/litellm-maintainer`). Set that variable in the proxy's
environment if the instance directory is not the default.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from litellm._logging import verbose_logger
from litellm.integrations.custom_logger import CustomLogger

# This file lives in `providers/`, a sibling of the repository root
# rather than an installed package, same as `chatgpt_role_fix.py`. Add
# the repository root to the import path so the package under test
# imports the same way in the proxy and in `pytest`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litellm_maintainer.classify import Outcome, classify  # noqa: E402
from litellm_maintainer.journal import append_observation  # noqa: E402
from litellm_maintainer.paths import journal_path  # noqa: E402
from litellm_maintainer.reduce import Observation  # noqa: E402


def _extract_alias(kwargs: dict) -> Optional[str]:
    """Return the Alias the client asked for, or `None` when it cannot be read.

    The Router stores it as `model_group` in `litellm_params.metadata`.
    Fall back to the top-level `model` key, which is the resolved
    deployment rather than the Alias, only so a call made directly
    through `litellm.completion` (no Router, no proxy) still records
    something rather than nothing.
    """
    litellm_params = kwargs.get("litellm_params")
    if isinstance(litellm_params, dict):
        metadata = litellm_params.get("metadata")
        if isinstance(metadata, dict):
            model_group = metadata.get("model_group")
            if isinstance(model_group, str) and model_group:
                return model_group
    model = kwargs.get("model")
    if isinstance(model, str) and model:
        return model
    return None


def _extract_provider(kwargs: dict) -> str:
    """Return the provider name `classify` expects, best-effort.

    `classify`'s `provider` argument names the condition in error
    messages the audit has not needed to disambiguate by provider, so
    an empty string here changes no rule. Read it anyway, for a future
    provider-specific rule and for anyone reading a Journal entry.
    """
    litellm_params = kwargs.get("litellm_params")
    if isinstance(litellm_params, dict):
        provider = litellm_params.get("custom_llm_provider")
        if isinstance(provider, str) and provider:
            return provider
    provider = kwargs.get("custom_llm_provider")
    return provider if isinstance(provider, str) else ""


def _extract_message(exception: Any) -> str:
    message = getattr(exception, "message", None)
    if isinstance(message, str) and message:
        return message
    return str(exception) if exception is not None else ""


def _is_timeout(exception: Any) -> bool:
    try:
        import litellm.exceptions as litellm_exceptions

        return isinstance(exception, litellm_exceptions.Timeout)
    except Exception:
        return False


def _classify_failure(kwargs: dict, *, now: datetime) -> Outcome:
    """Turn one failed call's `kwargs` into a classify `Outcome`.

    Build the synthetic body described in the module docstring: the
    raw provider body is not reachable, so `classify` reads the
    flattened message string instead.
    """
    exception = kwargs.get("exception")
    provider = _extract_provider(kwargs)
    transport = "timeout" if _is_timeout(exception) else None
    status_code = getattr(exception, "status_code", None)
    message = _extract_message(exception)
    body = {"error": {"message": message}} if message else None
    return classify(
        provider=provider,
        http_status=status_code if isinstance(status_code, int) else None,
        body=body,
        transport=transport,
        now=now,
    )


class ObservationJournalCallback(CustomLogger):
    """Appends one Observation Journal entry per failed proxy call.

    See the module docstring for what `async_log_failure_event`
    receives, why the raw provider body is unreachable, and why this
    hook never raises.
    """

    def __init__(self, *, home: Optional[Path] = None) -> None:
        super().__init__()
        # `home` is set only by a test. The proxy always resolves the
        # instance directory from `$LITELLM_MAINTAINER_HOME`, read
        # fresh on every call so a changed environment variable takes
        # effect with no restart.
        self._home_override = home

    def _journal_path(self) -> Path:
        return journal_path(self._home_override)

    async def async_log_failure_event(
        self, kwargs: Any, response_obj: Any, start_time: Any, end_time: Any
    ) -> None:
        try:
            self._record(kwargs, end_time)
        except Exception as exc:  # never break the request over a logging hook
            try:
                verbose_logger.warning(
                    "journal_failure_callback: could not record a failure: %s", exc
                )
            except Exception:
                pass

    def _record(self, kwargs: Any, end_time: Any) -> None:
        if not isinstance(kwargs, dict):
            return
        alias = _extract_alias(kwargs)
        if alias is None:
            verbose_logger.warning(
                "journal_failure_callback: could not read the Alias; recording nothing"
            )
            return

        observed_at = end_time if isinstance(end_time, datetime) else datetime.now(timezone.utc)
        if observed_at.tzinfo is None:
            observed_at = observed_at.replace(tzinfo=timezone.utc)

        outcome = _classify_failure(kwargs, now=observed_at)
        observation = Observation(offering_id=alias, observed_at=observed_at, outcome=outcome)
        append_observation(self._journal_path(), observation)


observation_journal_callback = ObservationJournalCallback()
