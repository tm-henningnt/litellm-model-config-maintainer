"""Poll the Observation Journal and run the maintainer promptly.

Real traffic teaches the tool. A failure the operator hits while
working reaches Health State within seconds, without waiting for the
schedule and without a synthetic Probe (CONTEXT.md, "Observation
Journal"; `.scratch/maintainer-v1/spec.md`, "Learning from real
traffic").

`JournalWatcher` polls the Journal's size on a short interval, using
only the standard library — a filesystem-event dependency is not worth
it for a file that changes at most a few times a minute. The interval
and the clock are both injected, so a test drives the watcher with no
real waiting.

## What a new entry triggers

`classify` already ran inside the failure callback that wrote the
entry (see `providers/journal_failure_callback.py`), so every
Observation already carries a bucket:

- `self_healing`, `needs_operator`, `gone`: the failure identifies
  itself. A quota exhaustion is the clearest case. The watcher runs
  the maintainer at once; `reduce` and `plan` decide the rest,
  including the Passthrough Auth exemption (CONTEXT.md, "Passthrough
  Auth"; `reduce.py`, `_PASSTHROUGH_EXEMPT_REASONS`). This module does
  not re-implement that rule and must not.
- `inconclusive`: the failure is ambiguous — attributable to the
  operator's own request rate rather than to the Offering (see
  `classify.py`, "A known hazard"). The watcher calls the injected
  `confirm` callable for that Offering before running the maintainer,
  so one ambiguous call cannot change Health State on its own.

## The seam to the Prober

`JournalWatcher` never imports or calls the Prober. It takes a
`confirm: Callable[[str], None]` argument instead — one Offering key
in, and the call settles that Offering's health as a side effect
(a real Probe, folded into Health State) before returning. The Prober
must provide a function of that shape. Building it is out of this
ticket's scope; ticket 12 owns `prober.py`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from litellm_maintainer.classify import INCONCLUSIVE
from litellm_maintainer.journal import read_observations

Clock = Callable[[], datetime]
Sleep = Callable[[float], None]
ConfirmProbe = Callable[[str], None]
RunMaintainer = Callable[[], None]

#: How often `run_forever` polls the Journal, in seconds, when the
#: caller sets no interval of its own.
DEFAULT_INTERVAL_SECONDS = 5.0


@dataclass(frozen=True)
class WatchResult:
    """What one `poll_once` call did, for a test or a log line to read.

    `new_observations` counts entries the Journal gained since the
    last poll. `confirmed` lists the Offering keys `poll_once` sent to
    `confirm`, in the order it sent them. `ran_maintainer` states
    whether `run_maintainer` was called this poll.
    """

    new_observations: int = 0
    confirmed: list[str] = field(default_factory=list)
    ran_maintainer: bool = False


class JournalWatcher:
    """Poll one Journal file and run the maintainer on a new entry.

    Track the file's size and modification time between polls. A poll
    that finds both unchanged does nothing — no read, no confirm, no
    run. Otherwise it compares the file's current entries against the
    entries it saw last time (see `journal.truncate_processed`): when
    the current entries still start with everything seen before, only
    the entries after that point are new; when they do not — a
    rotation replaced the file — every entry now present counts as
    new, since a rotation only ever removes entries `reduce` has
    already folded in.
    """

    def __init__(
        self,
        *,
        path: Path,
        confirm: ConfirmProbe,
        run_maintainer: RunMaintainer,
        clock: Clock = lambda: datetime.now(timezone.utc),
        sleep: Sleep = time.sleep,
        interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
    ) -> None:
        self._path = path
        self._confirm = confirm
        self._run_maintainer = run_maintainer
        self._clock = clock
        self._sleep = sleep
        self._interval_seconds = interval_seconds
        self._last_signature: tuple[int, int] | None = None
        self._last_observations: list = []

    def poll_once(self) -> WatchResult:
        """Check the Journal once and act on whatever is new.

        Return a `WatchResult` describing what happened, even when
        nothing did.

        Skip the read entirely when both the file's size and its
        modification time match the last poll — the cheap check the
        ticket asks for. Either one changing is enough to read the
        file and compare its entries against what this watcher saw
        last time.
        """
        try:
            stat = self._path.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
        except FileNotFoundError:
            signature = (0, 0)

        if signature == self._last_signature:
            return WatchResult()
        self._last_signature = signature

        read = read_observations(self._path)
        current = read.observations
        previous = self._last_observations

        if current[: len(previous)] == previous:
            new_observations = current[len(previous) :]
        else:
            # The earlier entries no longer match: a rotation replaced
            # the file. Everything present now is unprocessed (see the
            # class docstring).
            new_observations = current
        self._last_observations = current

        if not new_observations:
            return WatchResult()

        confirmed: list[str] = []
        for observation in new_observations:
            if observation.outcome.bucket == INCONCLUSIVE:
                self._confirm(observation.offering_id)
                confirmed.append(observation.offering_id)

        self._run_maintainer()

        return WatchResult(
            new_observations=len(new_observations),
            confirmed=confirmed,
            ran_maintainer=True,
        )

    def run_forever(self, *, stop: Callable[[], bool] = lambda: False) -> None:
        """Poll on the configured interval until `stop()` returns `True`.

        Sleep with the injected `sleep` function between polls, so a
        test can run this loop with no real waiting: pass a `sleep`
        that advances a fake clock instead of blocking, and a `stop`
        that returns `True` once the fake clock has advanced far
        enough.
        """
        while not stop():
            self.poll_once()
            self._sleep(self._interval_seconds)


def run_watch_command(
    *,
    path: Path,
    confirm: ConfirmProbe,
    run_maintainer: RunMaintainer,
    interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
) -> None:
    """Run a `JournalWatcher` in the foreground until interrupted.

    This is the body of the `watch` subcommand. It does not daemonise
    and it installs no service; the operator's terminal, or whatever
    process supervisor the operator chooses, is the only thing keeping
    it running.
    """
    watcher = JournalWatcher(
        path=path,
        confirm=confirm,
        run_maintainer=run_maintainer,
        interval_seconds=interval_seconds,
    )
    watcher.run_forever()


# --- CLI wiring -----------------------------------------------------
#
# `cli.py` belongs to another ticket's work in progress. The pieces
# below are self-contained so that ticket can add the `watch`
# subcommand with a two-line change:
#
#   watch_parser = subparsers.add_parser("watch", help="Watch the Observation Journal")
#   litellm_maintainer.watcher.add_watch_arguments(watch_parser)
#   watch_parser.set_defaults(func=litellm_maintainer.watcher.cmd_watch)
#
# Nothing here imports `cli.py`, and `cli.py` need not import anything
# here except at that one call site.


def add_watch_arguments(parser: object) -> None:
    """Add the `watch` subcommand's arguments to an argparse parser."""
    parser.add_argument(  # type: ignore[attr-defined]
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL_SECONDS,
        help="Poll interval in seconds (default: %(default)s)",
    )


def cmd_watch(args: object) -> int:
    """Run the `watch` subcommand: watch the Journal in the foreground.

    Build the `confirm` and `run_maintainer` callables and hand them to
    `run_watch_command`. Both integrations are best-effort placeholders
    until ticket 12 (`prober.py`) and the full run pipeline land:

    - `confirm` logs the Offering key and takes no other action. A real
      confirming Probe needs `prober.py`, not yet written; wiring it in
      is a one-line change once it exists (see the module docstring's
      "seam to the Prober").
    - `run_maintainer` calls `litellm_maintainer.cli.cmd_generate` with
      the paths this command was given, which is the closest full
      pipeline entry point that exists today. It does not yet fold
      Journal observations into Health State itself; that wiring
      belongs to whichever ticket adds a Journal-aware `run` command.
    """
    import argparse
    import sys

    from litellm_maintainer.paths import journal_path

    assert isinstance(args, argparse.Namespace)

    def confirm(offering_id: str) -> None:
        print(f"watch: confirming Probe needed for {offering_id} (Prober not yet wired in)")

    def run_maintainer() -> None:
        from litellm_maintainer import cli as cli_module

        cli_module.cmd_generate(args)

    try:
        run_watch_command(
            path=journal_path(),
            confirm=confirm,
            run_maintainer=run_maintainer,
            interval_seconds=getattr(args, "interval", DEFAULT_INTERVAL_SECONDS),
        )
    except KeyboardInterrupt:
        print("watch: stopped", file=sys.stderr)
    return 0
