"""The scheduled tick: a pure gate, plus the launchd plist it needs.

See CONTEXT.md, the spec's "Schedule" section, and
`.scratch/maintainer-v1/spec-corrections.md`, correction 9: the
scheduled tick chains probe, reduce, then plan. It never plans alone.
That chaining lives in `litellm_maintainer.cli.cmd_run`; this module
holds only the pure decision (`due`) and the plist the launchd job
runs.

`due` is PURE. It takes the schedule from Policy, the last run time,
whether the proxy answered, how stale Health State is, and the current
time — all as parameters. It performs no network call, no filesystem
read, no clock read and no environment read. A launchd job ticks more
often than `schedule.interval_minutes`, so `due` must be cheap and
return `run=False` on most calls.

The plist functions below (`build_plist_spec`, `render_plist`,
`install`, `uninstall`) write and remove one file. They never call
`launchctl`: this module only ever prints the `launchctl` command a
human (or the orchestrator) would run — see `launchctl_load_command`
and `launchctl_unload_command`. Turning the schedule on or off, and
changing the interval, are edits to Policy, read fresh on every tick;
the plist encodes neither, so no service reload follows either edit.
"""

from __future__ import annotations

import plistlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from litellm_maintainer.policy import Schedule
from litellm_maintainer.reduce import OfferingHealth

# A catch-up run fires only when the gap since the last run is at least
# this many intervals. An ordinary on-time tick's gap is close to one
# interval; a gap this much larger means the tick was blocked for a
# long stretch — the proxy-down case the spec names — not merely a
# slightly late tick.
CATCH_UP_MULTIPLIER = 2

DEFAULT_LABEL = "no.tallmaker.litellm-maintainer.tick"
# Shorter than any sane `schedule.interval_minutes` (the spec's own
# example ticks "more often than the interval"). This is a launchd
# constant, independent of Policy; it never changes when the operator
# edits `schedule.interval_minutes`.
DEFAULT_TICK_SECONDS = 60


@dataclass(frozen=True)
class Decision:
    """Whether a scheduled tick should run now, and why.

    `run` states whether the caller's pipeline (probe, reduce, plan,
    write) should proceed this tick. `reason` is one short sentence for
    the run log — the operator reads it to learn why a tick fired or
    stayed quiet. `catch_up` is `True` only on the one tick that runs
    because the proxy returned after a long absence, never on an
    ordinary on-time run and never on the tick after a catch-up (see
    `due`'s docstring for why one is exactly enough).
    """

    run: bool
    reason: str
    catch_up: bool = False


def health_state_age(
    offerings: dict[str, OfferingHealth], *, now: datetime
) -> timedelta | None:
    """How long since ANY Offering in Health State last answered.

    Read `last_success_at`, the same field `reduce` and `prober`
    already trust for freshness. Returns `None` when no Offering has
    ever answered — Health State is then unbounded, treated by `due`
    the same as staleness beyond the configured maximum.
    """
    successes = [
        record.last_success_at
        for record in offerings.values()
        if record.last_success_at is not None
    ]
    if not successes:
        return None
    return now - max(successes)


def due(
    *,
    schedule: Schedule,
    last_run_at: datetime | None,
    proxy_up: bool,
    health_age: timedelta | None,
    now: datetime,
) -> Decision:
    """Decide whether a scheduled tick should run now, and why.

    PURE: reads no clock, no filesystem, no environment, no network.
    `now` is the caller's own reading of the clock, passed in.

    Rules, in the order applied:

    1. A disabled schedule never runs. Nothing overrides this.
    2. An interval that has not elapsed since `last_run_at` does not
       run (`last_run_at` of `None` counts as elapsed: the first run
       ever has nothing to wait on). This check ALWAYS applies first,
       whatever Health State's age is. A launchd tick fires far more
       often than `schedule.interval_minutes`. Staleness is a reason to
       run despite a down proxy. It is never a reason to run before the
       interval itself has elapsed. Skipping this check would let a
       stale Health State turn every single tick into a full probe
       sweep. Health State starts stale on every fresh install, since
       "never recorded" counts as stale. `docs/gotchas.md` records the
       exact tick storm this would cause: a provider punishing it with
       `Worker local total request limit reached`.
    3. Health State older than `schedule.maximum_staleness_hours` (or
       never recorded at all) forces a run when Policy requires a
       running proxy and the proxy is down. This is the one case the
       spec names as the staleness rule overriding the proxy
       requirement (spec-corrections.md, correction 9's neighbour in
       the "Gate: due" list). Staleness overrides the PROXY requirement
       only. It never overrides the interval check above.
    4. A down proxy does not run, when `schedule.require_proxy` is
       `True`. It has no effect on the decision when `require_proxy` is
       `False`.
    5. Otherwise the tick runs. It is marked `catch_up` only when
       `schedule.require_proxy` is `True` and the gap since
       `last_run_at` is at least `CATCH_UP_MULTIPLIER` intervals. A gap
       that size means the proxy blocked several ticks in a row. It
       does not mean this one tick merely arrived on time.

    **Why "exactly one" catch-up needs no state of its own.** `due` is
    called fresh on every tick with no memory between calls. The catch-up
    tick's own pipeline, once it runs, records this tick's time as the
    new `last_run_at` (see `cli.cmd_run`). The very next tick therefore
    sees a small gap since `last_run_at`, so the interval check in step 3
    stops it before the catch-up condition in step 5 is ever evaluated
    again. One tick produces the large gap; running it is what erases
    the large gap for every tick after.
    """
    if not schedule.enabled:
        return Decision(run=False, reason="the schedule is disabled in Policy")

    interval = timedelta(minutes=schedule.interval_minutes)
    maximum_staleness = timedelta(hours=schedule.maximum_staleness_hours)
    is_stale = health_age is None or health_age >= maximum_staleness
    proxy_blocks = schedule.require_proxy and not proxy_up

    interval_elapsed = last_run_at is None or (now - last_run_at) >= interval
    if not interval_elapsed:
        return Decision(run=False, reason="the interval has not elapsed")

    if is_stale and proxy_blocks:
        return Decision(
            run=True,
            reason=(
                "Health State is older than the configured maximum staleness "
                "(or has never been recorded); forcing a run despite the "
                "proxy being down"
            ),
        )

    if proxy_blocks:
        return Decision(
            run=False,
            reason="the proxy is down and Policy requires a running proxy",
        )

    is_catch_up = (
        schedule.require_proxy
        and last_run_at is not None
        and (now - last_run_at) >= interval * CATCH_UP_MULTIPLIER
    )
    if is_catch_up:
        return Decision(
            run=True,
            reason="the proxy returned after a long absence; running one catch-up",
            catch_up=True,
        )
    return Decision(run=True, reason="the interval has elapsed")


# --- The launchd plist -------------------------------------------------


@dataclass(frozen=True)
class PlistSpec:
    """What the launchd job runs, and how often it ticks.

    Carries no `interval_minutes` and no `enabled` flag on purpose:
    both live in Policy, read fresh by `run` on every tick. Encoding
    either here would need a service reload on every Policy edit — the
    exact cost the spec's "Schedule" section rules out.
    """

    label: str
    program_arguments: tuple[str, ...]
    tick_seconds: int
    standard_out_path: str | None = None
    standard_error_path: str | None = None


def build_plist_spec(
    *,
    python_executable: str,
    policy_path: str,
    feed_path: str,
    home: str | None = None,
    label: str = DEFAULT_LABEL,
    tick_seconds: int = DEFAULT_TICK_SECONDS,
    standard_out_path: str | None = None,
    standard_error_path: str | None = None,
) -> PlistSpec:
    """Build the launchd job spec that invokes `litellm_maintainer run`.

    `policy_path` and `feed_path` are passed through as literal
    `--policy` / `--feed` argument strings, never read here. Neither
    this function nor `render_plist` opens `policy_path`, so a Policy
    edit — including the schedule's own `enabled` and
    `interval_minutes` — never changes the bytes this produces.
    """
    arguments: list[str] = [
        python_executable,
        "-m",
        "litellm_maintainer.cli",
        "run",
        "--policy",
        policy_path,
        "--feed",
        feed_path,
    ]
    if home is not None:
        arguments += ["--home", home]
    return PlistSpec(
        label=label,
        program_arguments=tuple(arguments),
        tick_seconds=tick_seconds,
        standard_out_path=standard_out_path,
        standard_error_path=standard_error_path,
    )


def render_plist(spec: PlistSpec) -> bytes:
    """Render `spec` as a launchd property list, in XML plist form."""
    document: dict[str, Any] = {
        "Label": spec.label,
        "ProgramArguments": list(spec.program_arguments),
        "StartInterval": spec.tick_seconds,
        "RunAtLoad": False,
    }
    if spec.standard_out_path:
        document["StandardOutPath"] = spec.standard_out_path
    if spec.standard_error_path:
        document["StandardErrorPath"] = spec.standard_error_path
    return plistlib.dumps(document)


def plist_path(target_dir: Path, label: str = DEFAULT_LABEL) -> Path:
    """Return where `label`'s plist lives under `target_dir`.

    The real target is `~/Library/LaunchAgents/`; a test passes
    `tmp_path` instead. The file name is fixed per label, which is what
    makes `install` idempotent: two calls write the same path.
    """
    return target_dir / f"{label}.plist"


def install(target_dir: Path, spec: PlistSpec) -> Path:
    """Write `spec`'s plist into `target_dir`. Never calls `launchctl`.

    Idempotent: the file name is fixed by `spec.label`, so a second
    call overwrites the same file rather than adding a second one.
    Creates `target_dir` when it does not exist. Print
    `launchctl_load_command`'s result to tell the operator how to
    register the job; this function never runs it.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    path = plist_path(target_dir, spec.label)
    path.write_bytes(render_plist(spec))
    return path


def uninstall(target_dir: Path, label: str = DEFAULT_LABEL) -> Path | None:
    """Remove `label`'s plist from `target_dir`. Never calls `launchctl`.

    Returns the removed path, or `None` when nothing was installed —
    never raises for that case. Print `launchctl_unload_command`'s
    result before removing the file in a real uninstall; this function
    only removes the file.
    """
    path = plist_path(target_dir, label)
    if not path.exists():
        return None
    path.unlink()
    return path


def launchctl_load_command(path: Path) -> str:
    """The command that registers `path`'s job with launchd.

    This module never runs it. `cli.cmd_install` prints it so a human,
    or the orchestrator, decides whether the job actually starts.
    """
    return f"launchctl load -w {path}"


def launchctl_unload_command(path: Path) -> str:
    """The command that unregisters `path`'s job from launchd.

    This module never runs it. `cli.cmd_uninstall` prints it before it
    removes the plist file, so a human, or the orchestrator, decides
    whether the running job actually stops first.
    """
    return f"launchctl unload {path}"
