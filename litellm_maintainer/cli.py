"""Command-line entry points.

Keep this module thin. The work belongs in the module a command wraps —
`validate` wraps `litellm_maintainer.policy`.
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import litellm_maintainer.watcher
from litellm_maintainer.deploy import deploy_provider_modules
from litellm_maintainer.feed import load_feed
from litellm_maintainer.generate import read_previous_config, write_config
from litellm_maintainer.health import read_health, write_health
from litellm_maintainer.lock import LockBusy, maintainer_lock
from litellm_maintainer.journal import (
    observation_key_map,
    read_observations,
    resolve_observation_keys,
    truncate_processed,
)
from litellm_maintainer.notify import (
    default_notifier,
    detect_events,
    notify_all,
    previous_run_state_path,
    read_previous_run_state,
    write_previous_run_state,
)
from litellm_maintainer.plan import plan
from litellm_maintainer.policy import PolicyError, describe_policy, load_policy
from litellm_maintainer.prober import (
    ProbeTarget,
    UnknownProviderError,
    _declared_provider_id,
    build_worklist,
    format_summary_line,
    live_transport,
    probe_credential,
    probe_offering,
    probe_offerings,
)
from litellm_maintainer.redact import build_redaction_map, parse_dotenv_file, redact
from litellm_maintainer.reduce import reduce
from litellm_maintainer.report import append_run_log, print_status
from litellm_maintainer.schedule import (
    DEFAULT_TICK_SECONDS,
    build_plist_spec,
    due,
    health_state_age,
    install as install_plist,
    launchctl_load_command,
    launchctl_unload_command,
    uninstall as uninstall_plist,
)
from litellm_maintainer.smoke import (
    build_smoke_entries,
    format_smoke_line,
    group_by_rule,
    live_smoke_transport,
    pick_healthiest,
    run_smoke_check,
)
from litellm_maintainer.safety import (
    SafetyError,
    detect_envelope_downgrades,
    refusal_for_implausible_feed,
    refusal_for_removal_share,
    refusal_for_zero_offered,
    removed_aliases,
    rollback_latest_snapshot,
    snapshot_config,
    validate_config_before_write,
)


def _default_env_path() -> Path | None:
    candidate = Path(".env.local")
    return candidate if candidate.exists() else None


def _credential_resolver(env_path: Path | None):
    """Return a `NAME -> value or None` resolver for the credential check.

    Checks `os.environ` first, matching a real deployment where the
    proxy's own process environment carries the credential. Falls back
    to `env_path` (the `.env.local`-style file also used for
    redaction), since the operator's shell does not export every
    variable the file defines. `validate_config_before_write` only
    checks whether the result is `None`, never the value itself.
    """
    file_values: dict[str, str] = {}
    if env_path is not None and env_path.exists():
        file_values = parse_dotenv_file(env_path)

    def resolver(name: str) -> str | None:
        return os.environ.get(name) or file_values.get(name) or None

    return resolver


def _probe_live_transport(feed, env_path: Path | None):
    """Return a live probe transport that authenticates per provider.

    The Prober calls providers DIRECTLY, so each call must carry that
    provider's own credential, named by the Feed provider's
    `authentication.credential_hint` (see `prober.probe_credential`).
    Warning: never pass `LITELLM_MASTER_KEY` here. That is the proxy's
    own inbound credential; no provider accepts it, so every probe
    would classify `needs_operator` and Exclude a working Offering.
    Only `smoke.py`, which calls THROUGH the proxy, sends the master
    key.
    """
    resolver = _credential_resolver(env_path)

    def transport(target):
        return live_transport(
            target, credential=probe_credential(target, feed=feed, resolver=resolver)
        )

    return transport


def _fold_into_health_state(
    *,
    home: Path | None,
    outcomes: dict,
    admitted,
    passthrough_auth,
    now,
    key_map: dict[str, str] | None = None,
    rotate_journal: bool = True,
    timeout: float | None = None,
):
    """Fold this run's outcomes into Health State, under the lock.

    Take the maintainer's lock, read Health State again, reduce, and
    write. Read again inside the lock because the copy the caller read
    before probing is stale by the length of the sweep.

    Warning: never hold this lock across a Probe. A paced sweep takes
    minutes, and a lock held that long stops the tick and the watcher
    from recording anything. See ADR 0002.

    Rotate the Observation Journal only after the write succeeds.
    Rotating first would lose an entry that no Health State ever
    recorded.

    Raise `LockBusy` when another maintainer process holds the lock. The
    caller decides what that means.
    """
    from litellm_maintainer.paths import health_path, journal_path, lock_path

    h_path = health_path(home)
    j_path = journal_path(home)

    lock_kwargs = {} if timeout is None else {"timeout": timeout}
    with maintainer_lock(lock_path(home), **lock_kwargs):
        fresh_health = read_health(h_path)
        observations = []
        journal_read = None
        if key_map is not None:
            journal_read = read_observations(j_path)
            observations = resolve_observation_keys(journal_read.observations, key_map)
        next_health = reduce(
            prior=fresh_health,
            outcomes=outcomes,
            observations=observations,
            admitted=admitted,
            passthrough_auth=passthrough_auth,
            now=now,
        )
        write_health(h_path, next_health)
        if rotate_journal and journal_read is not None and journal_read.observations:
            truncate_processed(j_path, now)
        return next_health


def _report_skipped_health_records(health_state, mapping: dict[str, str]) -> None:
    """Warn when `read_health` skipped a malformed Health State record.

    Print nothing when `skipped_records` is zero. `read_health` already
    keeps every good record; this only tells the operator that one
    record did not parse, so a bad write is worth a look.
    """
    if health_state.skipped_records:
        print(
            redact(
                f"Warning: skipped {health_state.skipped_records} malformed "
                "Health State record(s). Every other record was kept.",
                mapping,
            )
        )


def _default_out_path() -> Path:
    """Return the default Generated Config path.

    This is the instance directory's own copy
    (`~/.config/litellm-maintainer/config.yaml`), never the live proxy
    config at `~/.config/litellm/config.yaml`. A write to the live path
    restarts the proxy; this command must never default there.
    """
    from litellm_maintainer.paths import generated_config_path

    return generated_config_path()


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate a Policy file and print what it understood.

    Exit 0 on a valid Policy. Exit 1 on an invalid one, printing a
    message that names the offending key.
    """
    env_path = Path(args.env) if args.env else _default_env_path()
    mapping = build_redaction_map(env_path)
    try:
        policy = load_policy(Path(args.policy))
    except PolicyError as exc:
        print(redact(f"Policy is invalid: {exc}", mapping), file=sys.stderr)
        return 1
    print(redact(describe_policy(policy), mapping))
    return 0


def _implausible_feed_refusal(*, feed, policy, force: bool) -> str | None:
    """Return the implausible-Feed refusal message, or `None` to proceed.

    Shared by `cmd_generate` and `cmd_run` (defect 5): before this fix,
    only `cmd_generate` called `refusal_for_implausible_feed`. `cmd_run`
    is the SCHEDULED path -- the one that runs unattended -- so it must
    apply every safety refusal `cmd_generate` applies, never fewer.
    Honours `--force` the same way both callers already did.
    """
    refusal = refusal_for_implausible_feed(
        len(feed.offerings), providers_configured=bool(policy.providers)
    )
    if refusal is not None and not force:
        return refusal
    return None


def _apply_safety_rail_and_write(
    *,
    result,
    out_path: Path,
    home: Path | None,
    env_path: Path | None,
    mapping: dict[str, str],
    now: datetime,
    policy,
    force: bool,
) -> tuple[int, int, frozenset[str]]:
    """Validate a `PlanResult`, apply the safety rail, and write it.

    Shared by `cmd_generate` and `cmd_run` (defect 5). Before this fix
    the two commands each carried their own copy of this sequence, and
    `cmd_run` -- the scheduled, unattended path -- had already drifted:
    it never applied the safety refusals `cmd_generate` did. Factoring
    it once here is what stops that drift from happening again.

    Returns `(exit_code, new_count, dropped_aliases)`. `exit_code` is
    `0` when the write happened, including a forced write past a
    threshold refusal; any other value is what the caller must return
    at once, having already printed why.
    """
    from litellm_maintainer.paths import snapshots_dir

    if result.refusal is not None:
        print(redact(f"Refused to write: {result.refusal}", mapping), file=sys.stderr)
        return 1, 0, frozenset()

    previous_config = read_previous_config(out_path)
    previous_count = (
        len(previous_config.get("model_list", [])) if previous_config is not None else None
    )
    new_count = len(result.config.get("model_list", []))
    dropped_aliases = removed_aliases(previous_config, result.config)

    validation_problems = validate_config_before_write(
        result.config, credential_resolver=_credential_resolver(env_path)
    )
    if validation_problems:
        print(redact("Refused to write: the config failed validation.", mapping), file=sys.stderr)
        for problem in validation_problems:
            print(redact(f"  {problem}", mapping), file=sys.stderr)
        return 1, new_count, dropped_aliases

    zero_refusal = refusal_for_zero_offered(new_count)
    removal_refusal = refusal_for_removal_share(
        previous_count=previous_count,
        new_count=new_count,
        maximum_removal_share=policy.safety.maximum_removal_share,
        removed_aliases=dropped_aliases,
    )
    threshold_refusal_message = zero_refusal or (
        removal_refusal.message if removal_refusal is not None else None
    )
    if threshold_refusal_message is not None:
        if not force:
            print(redact(threshold_refusal_message, mapping), file=sys.stderr)
            return 1, new_count, dropped_aliases
        print(redact(f"Forced past refusal: {threshold_refusal_message}", mapping))

    if result.report.custom_provider_map_conflict is not None:
        print(redact(f"WARNING: {result.report.custom_provider_map_conflict}", mapping))

    envelope_downgrades = detect_envelope_downgrades(previous_config, result.config)
    if envelope_downgrades:
        print(
            redact(
                "WARNING: the following Aliases lose the envelope-unwrapping "
                "handler this run — every SUCCESS on them may fail with "
                "\"provider returned a response with no 'choices'\" (see "
                "docs/gotchas.md, 'Some providers wrap successful responses'; "
                "spec-corrections.md, correction 5): "
                f"{', '.join(sorted(envelope_downgrades))}.",
                mapping,
            )
        )

    snapshot_config(out_path, snapshots_dir(home), keep=policy.safety.snapshot_count, now=now)
    write_config(result.config, out_path)

    return 0, new_count, dropped_aliases


def cmd_generate(args: argparse.Namespace) -> int:
    """Read the Feed, Policy and Health State, and write a Generated Config.

    Exit 0 on success, having written a config. Exit 1 on any refusal,
    having written nothing: an invalid Policy, a Feed that failed to
    load or looks implausibly short, a `plan` refusal (an Alias
    collision), a structural validation failure (a duplicate Alias, an
    entry with no model, an unresolved credential variable), or a
    safety-rail refusal (the offered count would drop too far, or reach
    zero) — unless `--force` applies it anyway. `--force` never
    overrides a structural validation failure: those are defects to
    fix, not judgment calls.

    Warning: `generate` on its own is a convenience command. Health
    State starts empty until something probes. Empty Health State means
    no Offering can be Sunsetting yet (spec-corrections.md, correction
    9), so this command warns and names how many Aliases a probe run
    would restore. The real pipeline is probe, then reduce, then plan
    (`run`, below); a scheduled run must never plan alone.
    """
    from litellm_maintainer.paths import health_path

    env_path = Path(args.env) if args.env else _default_env_path()
    mapping = build_redaction_map(env_path)
    home = Path(args.home) if args.home else None

    try:
        policy = load_policy(Path(args.policy))
    except PolicyError as exc:
        print(redact(f"Policy is invalid: {exc}", mapping), file=sys.stderr)
        return 1

    feed_path = Path(args.feed)
    try:
        feed = load_feed(feed_path)
    except Exception as exc:  # noqa: BLE001 - any load failure refuses, none crashes
        print(redact(f"Refused to write: the Feed could not be read ({exc}).", mapping), file=sys.stderr)
        return 1

    implausible_feed_refusal = _implausible_feed_refusal(feed=feed, policy=policy, force=args.force)
    if implausible_feed_refusal is not None:
        print(redact(implausible_feed_refusal, mapping), file=sys.stderr)
        return 1

    health_state = read_health(health_path(home))
    _report_skipped_health_records(health_state, mapping)

    now = datetime.now(timezone.utc)
    result = plan(feed=feed, policy=policy, health=health_state.offerings, now=now)

    # Refuse rather than warn. Sunsetting needs OUR OWN recorded success,
    # so an empty Health State drops every Sunsetting Offering the
    # operator runs. The removal-share rail does not catch it: the
    # operator's own case drops 4 of 78, far under any sane share. A
    # warning on a command that then writes the file is read once and
    # never again.
    #
    # Refuse only when the run would actually lose something, and only
    # while a Probe could still settle it.
    #
    # Key on "no record at all", not on an empty Health State and not on
    # `restorable_by_probe` alone. An empty Health State is the wrong
    # test: a sweep scoped to one provider leaves Health State non-empty
    # while every Sunsetting Offering is still unprobed. And
    # `restorable_by_probe` also lists an Offering that WAS probed and
    # failed, which is dropped for a good reason; refusing on that would
    # be a wall no probe could ever clear.
    never_probed = tuple(
        sorted(
            offering_id
            for offering_id in result.report.restorable_by_probe
            if offering_id not in health_state.offerings
        )
    )
    if never_probed and not args.force:
        dropped = ", ".join(never_probed)
        print(
            redact(
                f"Refused to write: this run would drop {len(never_probed)} "
                f"Sunsetting Offering(s) no Probe has ever measured: {dropped}.\n"
                "Sunsetting needs a success this tool recorded itself. The "
                "removal-share guard does not catch this, because the count "
                "is small.\n"
                "Run 'run' to probe, reduce and generate in one step, or "
                "'probe' and then 'generate'. Probe them and this refusal "
                "clears, whether they answer or not. Use --force to write "
                "anyway.",
                mapping,
            ),
            file=sys.stderr,
        )
        return 1

    out_path = Path(args.out)
    exit_code, new_count, _dropped_aliases = _apply_safety_rail_and_write(
        result=result,
        out_path=out_path,
        home=home,
        env_path=env_path,
        mapping=mapping,
        now=now,
        policy=policy,
        force=args.force,
    )
    if exit_code != 0:
        return exit_code

    print(redact(f"Wrote {new_count} Aliases to {out_path}", mapping))
    if result.report.candidates:
        print(redact(f"Candidates awaiting approval: {len(result.report.candidates)}", mapping))
        for candidate_id in result.report.candidates:
            print(redact(f"  {candidate_id}", mapping))
    return 0


def cmd_rollback(args: argparse.Namespace) -> int:
    """Restore the most recent snapshot onto the Generated Config.

    Exit 0 and name the restored snapshot on success. Exit 1 when no
    snapshot exists yet, printing why.
    """
    from litellm_maintainer.paths import snapshots_dir

    env_path = Path(args.env) if args.env else _default_env_path()
    mapping = build_redaction_map(env_path)
    home = Path(args.home) if args.home else None
    out_path = Path(args.out)

    try:
        restored = rollback_latest_snapshot(out_path, snapshots_dir(home))
    except SafetyError as exc:
        print(redact(f"Rollback failed: {exc}", mapping), file=sys.stderr)
        return 1

    print(redact(f"Restored {restored.name} onto {out_path}", mapping))
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    """Build the Prober's worklist and, unless `--dry-run`, run it.

    The worklist comes from Policy, not the Generated Config (see
    CONTEXT.md, "Prober"), so an Excluded Offering can still be reached
    and can recover. `--dry-run` prints the worklist and makes no
    network call: it never constructs a transport, never calls
    `probe_offerings`, and never writes Health State. Exit 0 on success.
    Exit 1 when the Policy is invalid, printing a message that names the
    offending key.
    """
    env_path = Path(args.env) if args.env else _default_env_path()
    mapping = build_redaction_map(env_path)
    try:
        policy = load_policy(Path(args.policy))
    except PolicyError as exc:
        print(redact(f"Policy is invalid: {exc}", mapping), file=sys.stderr)
        return 1

    try:
        feed = load_feed(Path(args.feed))
    except Exception as exc:  # noqa: BLE001 - a read failure reports, it never crashes
        print(redact(f"Could not read the Feed: {exc}", mapping), file=sys.stderr)
        return 1
    now = datetime.now(timezone.utc)

    from litellm_maintainer.paths import health_path, journal_path

    home = Path(args.home) if args.home else None
    h_path = health_path(home)
    prior_health = read_health(h_path)
    _report_skipped_health_records(prior_health, mapping)
    j_path = journal_path(home)

    try:
        worklist = build_worklist(
            feed=feed,
            policy=policy,
            health=prior_health,
            now=now,
            provider=getattr(args, "provider", None),
            force=getattr(args, "force", False),
        )
    except UnknownProviderError as exc:
        print(redact(str(exc), mapping), file=sys.stderr)
        return 1

    if getattr(args, "provider", None):
        print(redact(f"Scoped to provider: {args.provider}", mapping))

    print(
        redact(
            f"Worklist: {len(worklist.targets)} to probe, "
            f"{len(worklist.skipped_fresh)} skipped (fresh), "
            f"{len(worklist.skipped_withheld)} withheld, "
            f"{len(worklist.skipped_passthrough)} passthrough auth",
            mapping,
        )
    )
    for target in worklist.targets:
        print(redact(f"  probe: {target.key} ({target.provider_id})", mapping))
    for key in worklist.skipped_fresh:
        print(redact(f"  skip (fresh): {key}", mapping))
    for key in worklist.skipped_withheld:
        print(redact(f"  skip (withheld): {key}: {policy.withheld[key]}", mapping))
    for key in worklist.skipped_passthrough:
        print(redact(f"  skip (passthrough auth): {key}", mapping))

    if args.dry_run:
        return 0

    # Live path. The orchestrator decides whether this ever runs; it
    # makes a real network call per target in `worklist.targets`. Each
    # call carries the target provider's own credential
    # (`_probe_live_transport`), never the proxy's master key.
    outcomes = probe_offerings(
        worklist.targets,
        pacing=policy.pacing,
        transport=_probe_live_transport(feed, env_path),
        now=lambda: datetime.now(timezone.utc),
    )
    # The Observation Journal never reaches Health State unless `reduce`
    # sees it (ADR 0001: the proxy appends, the maintainer reads and
    # rotates). Read it fresh every run, fold
    # it in here, and only then rotate the file -- rotating before
    # `write_health` succeeds would lose an entry no Health State ever
    # recorded. The proxy records the ALIAS; Health State keys a
    # Discovered Offering by its Offering id, so resolve the keys first
    # (`journal.observation_key_map`) or the entry silently changes
    # nothing.
    try:
        _fold_into_health_state(
            home=home,
            outcomes=outcomes,
            admitted=worklist.admitted,
            passthrough_auth=frozenset(worklist.skipped_passthrough),
            now=now,
            key_map=observation_key_map(feed=feed, policy=policy),
        )
    except LockBusy as busy:
        print(
            redact(f"Health State not written: {busy}", mapping),
            file=sys.stderr,
        )
        return 1

    print("Results:")
    for target in worklist.targets:
        print(redact(format_summary_line(target.key, outcomes[target.key]), mapping))
    return 0


def build_confirm_probe(*, policy, feed, home: Path | None, mapping: dict[str, str]):
    """Build the `confirm` callable `watcher.JournalWatcher` needs.

    This is the watcher's "seam to the Prober": `watcher.JournalWatcher`
    takes an injected `Callable[[str], None]` and never imports the
    Prober itself. This is that wiring (defect 4) -- one real, confirming Probe for a single
    Offering key, folded into Health State before returning, so an
    ambiguous (Inconclusive) Journal entry never changes Health State on
    a Journal entry alone.

    A Journal entry records the ALIAS (see
    `providers/journal_failure_callback.py`), so `offering_id` arrives
    as an Alias. Resolve it to its Health State key first
    (`journal.observation_key_map`): a Discovered Offering's key is its
    Offering id, a Declared Offering's key is the Alias itself. Prints
    a warning and does nothing when the resolved key names no Offering
    in the Feed or Policy -- the Offering left Policy or the Feed
    between the failure and the confirming call, which is worth a log
    line, never a crash.

    The confirming Probe authenticates with the target provider's own
    credential (`_probe_live_transport`), never the proxy's master key.
    """
    from litellm_maintainer.paths import health_path

    key_map = observation_key_map(feed=feed, policy=policy)
    transport = _probe_live_transport(feed, env_path=_default_env_path())

    def confirm(offering_id: str) -> None:
        h_path = health_path(home)
        prior_health = read_health(h_path)
        now = datetime.now(timezone.utc)

        key = key_map.get(offering_id, offering_id)
        offering = feed.offering(key)
        declared = next((d for d in policy.declared if d.alias == key), None)

        if declared is not None:
            target = ProbeTarget(
                key=key,
                provider_id=_declared_provider_id(declared),
                declared=declared,
            )
            is_passthrough = declared.passthrough_auth
        elif offering is not None:
            target = ProbeTarget(
                key=key, provider_id=offering.provider_id, offering=offering
            )
            is_passthrough = False
        else:
            print(
                redact(
                    f"watch: cannot confirm {offering_id}: it names no Offering "
                    "in the Feed or Policy",
                    mapping,
                )
            )
            return

        outcome = probe_offering(
            target,
            transport=transport,
            now=lambda: datetime.now(timezone.utc),
        )
        try:
            _fold_into_health_state(
                home=home,
                outcomes={key: outcome},
                admitted=frozenset(prior_health.offerings) | {key},
                passthrough_auth=frozenset({key}) if is_passthrough else frozenset(),
                now=now,
                key_map=None,
            )
        except LockBusy as busy:
            print(redact(f"watch: {busy}", mapping))
            return
        print(redact(f"watch: confirming Probe for {key}: {outcome.bucket}", mapping))

    return confirm


def cmd_status(args: argparse.Namespace) -> int:
    """Print what is offered, Excluded, Withheld, Sunsetting, and awaiting approval.

    Read-only: makes no network call, writes no file. See `report.py`.
    Exit 0 on success. Exit 1 when the Policy is invalid or the Feed
    could not be read, printing why.

    `status` runs `plan` itself, over the Feed and Policy given and the
    Health State already on disk, so the picture it prints is the same
    one `generate` would act on right now. It never writes Health
    State (see `litellm_maintainer.health`, "written only by this
    path") and never writes the Generated Config.
    """
    env_path = Path(args.env) if args.env else _default_env_path()
    mapping = build_redaction_map(env_path)
    home = Path(args.home) if args.home else None

    try:
        policy = load_policy(Path(args.policy))
    except PolicyError as exc:
        print(redact(f"Policy is invalid: {exc}", mapping), file=sys.stderr)
        return 1

    try:
        feed = load_feed(Path(args.feed))
    except Exception as exc:  # noqa: BLE001 - a read failure reports, it never crashes
        print(redact(f"Could not read the Feed: {exc}", mapping), file=sys.stderr)
        return 1

    from litellm_maintainer.paths import health_path

    health_state = read_health(health_path(home))
    _report_skipped_health_records(health_state, mapping)
    now = datetime.now(timezone.utc)
    result = plan(feed=feed, policy=policy, health=health_state.offerings, now=now)

    print_status(
        policy=policy,
        health=health_state.offerings,
        report=result.report,
        feed=feed,
        now=now,
        mapping=mapping,
        out=sys.stdout,
    )
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    """Check one Offering per distinct translation rule, through the proxy.

    Grouping and Offering choice come from `litellm_maintainer.smoke`;
    see its module docstring. `--dry-run` prints which rule would be
    checked with which Alias and calls nothing: it never builds a
    transport and never calls `run_smoke_check`. Otherwise it makes one
    real HTTP call per distinct rule to the running proxy, using
    `LITELLM_MASTER_KEY` from the environment.

    Exit 0 whether a rule reports FAILED, UNVERIFIED or INCONCLUSIVE:
    the smoke check reports loudly, it never refuses a write and never
    changes Health State. Exit 1 only when the Policy is invalid,
    printing a message that names the offending key.
    """
    env_path = Path(args.env) if args.env else _default_env_path()
    mapping = build_redaction_map(env_path)
    try:
        policy = load_policy(Path(args.policy))
    except PolicyError as exc:
        print(redact(f"Policy is invalid: {exc}", mapping), file=sys.stderr)
        return 1

    try:
        feed = load_feed(Path(args.feed))
    except Exception as exc:  # noqa: BLE001 - a read failure reports, it never crashes
        print(redact(f"Could not read the Feed: {exc}", mapping), file=sys.stderr)
        return 1
    entries = build_smoke_entries(feed=feed, policy=policy)
    grouped = group_by_rule(entries)

    from litellm_maintainer.paths import health_path

    home = Path(args.home) if args.home else None
    health_state = read_health(health_path(home))
    _report_skipped_health_records(health_state, mapping)

    print(redact(f"{len(grouped)} distinct translation rule(s) to check", mapping))
    for rule in sorted(grouped):
        chosen = pick_healthiest(grouped[rule], health=health_state.offerings)
        if chosen is None:
            if not any(entry.callable_by_proxy for entry in grouped[rule]):
                why = "every Offering is Passthrough Auth, the caller holds the credential"
            else:
                why = "no healthy Offering"
            print(redact(f"  {rule}: UNVERIFIED ({why})", mapping))
        else:
            print(redact(f"  {rule}: would call {chosen.alias}", mapping))

    if args.dry_run:
        return 0

    # Live path. The orchestrator decides whether this ever runs; it
    # makes one real HTTP call to the running proxy per distinct rule,
    # never a call to a provider directly. `LITELLM_MASTER_KEY` is read
    # from the environment here, never hardcoded, and never printed:
    # every line below goes through `redact` first.
    master_key = os.environ.get("LITELLM_MASTER_KEY")
    base_url = f"{args.proxy_base.rstrip('/')}/v1/chat/completions"
    transport = functools.partial(
        live_smoke_transport, base_url=base_url, credential=master_key
    )

    result = run_smoke_check(
        entries,
        health=health_state.offerings,
        transport=transport,
        now=lambda: datetime.now(timezone.utc),
    )

    print("Results:")
    for check in result.checks:
        print(redact(format_smoke_line(check), mapping))

    if result.failed:
        print(
            redact(
                f"WARNING: {len(result.failed)} translation rule(s) FAILED the smoke check.",
                mapping,
            ),
            file=sys.stderr,
        )
    return 0


# --- run: the scheduled tick ------------------------------------------------
#
# See `litellm_maintainer.schedule` for the pure `due` gate and
# `.scratch/maintainer-v1/spec-corrections.md`, correction 9: this command
# chains probe, reduce, then plan, in that order, and never plans alone.
# `generate` (above) is a convenience command only; a scheduled run must
# use this one.


def _read_last_run_at(run_log_path: Path) -> "datetime | None":
    """Read the timestamp of the last line this command wrote to the run log.

    Both a real run line (`report.run_log_line`) and a skipped-tick line
    (`_append_tick_skip_line`, below) start with an ISO timestamp
    followed by a space, so one reader covers both. A missing file, an
    empty file, or a line that does not start with a timestamp all read
    as `None` — "no previous run" — never an error: this is a
    convenience read of a log file, not Health State or Policy.
    """
    try:
        lines = run_log_path.read_text().splitlines()
    except FileNotFoundError:
        return None
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        timestamp_text = line.split(" ", 1)[0]
        try:
            return datetime.fromisoformat(timestamp_text)
        except ValueError:
            return None
    return None


def _append_tick_skip_line(
    run_log_path: Path, *, now: datetime, reason: str, mapping: dict[str, str]
) -> None:
    """Append one run-log line stating why a tick did not run.

    The only run-log line this command writes for a tick `due` refused.
    A real run instead calls `report.append_run_log`, which carries the
    full `PlanReport`; a skipped tick has none to carry, so this writes
    a shorter line in the same file, redacted the same way.
    """
    line = redact(f"{now.isoformat()} skip: {reason}", mapping)
    run_log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(run_log_path, "a") as f:
        f.write(line + "\n")


def _live_proxy_check(base_url: str, *, timeout: float = 5.0) -> bool:
    """Whether the proxy answers `/health/liveliness`. The orchestrator
    decides when this ever runs: `cmd_run` calls it only when a test has
    not supplied its own `proxy_checker`, and never at all on
    `--dry-run`."""
    import httpx

    try:
        response = httpx.get(f"{base_url.rstrip('/')}/health/liveliness", timeout=timeout)
    except httpx.HTTPError:
        return False
    return response.status_code < 500


def cmd_run(
    args: argparse.Namespace,
    *,
    proxy_checker=None,
    probe_transport=None,
    notifier=None,
    clock=None,
    smoke_transport=None,
) -> int:
    """Run one scheduled tick: the due gate, then the real pipeline.

    `due` (`litellm_maintainer.schedule`) decides whether this tick
    runs. When it does not, this command appends one run-log line
    naming why and exits 0: a quiet tick is not a failure.

    When it does run, the pipeline chains, in order: refuse an
    implausible Feed, probe what is stale, reduce the outcomes (and the
    Observation Journal) into Health State and write it, plan with that
    real Health State (never an empty one — correction 9), the safety
    rail, snapshot and write, the proxy smoke check, deploy the
    provider modules (content-compare only), append the run log, and
    notify only when `notify.detect_events` finds news.

    Defect 5: this command used to skip two safety steps `cmd_generate`
    applied -- the implausible-Feed refusal and the post-write smoke
    check -- because it is the SCHEDULED path, the one that runs
    unattended, drift here is the most dangerous kind. Both now run the
    same shared sequence (`_implausible_feed_refusal`,
    `_apply_safety_rail_and_write`), so `generate` and `run` cannot
    drift apart again. The smoke check reports loudly and never blocks
    the write and never changes Health State; a smoke
    failure still surfaces as a notification, through the same
    `proxy_ok` gate `detect_events` already fires on for a failed proxy
    check.

    `--dry-run` reports the schedule's own inputs (last run time,
    Health State's age) and returns 0. It calls `proxy_checker`,
    `probe_transport`, `smoke_transport` and every network or write step
    below not at all: dry-run reads Policy, the Feed and Health State
    from disk and prints what it read, nothing else.

    `proxy_checker`, `probe_transport`, `smoke_transport`, `notifier`
    and `clock` are dependency-injection seams for tests, matching the
    shape `litellm_maintainer.prober` already uses (a transport and a
    clock). Each defaults to the real thing — an HTTP check, the real
    provider transport, the real smoke transport,
    `notify.default_notifier`, and the real clock — used only when the
    operator runs `run` for real, never in a test.
    """
    from litellm_maintainer.paths import (
        ensure_instance_dirs,
        health_path,
        journal_path,
        run_log_path,
    )

    env_path = Path(args.env) if args.env else _default_env_path()
    mapping = build_redaction_map(env_path)
    home = Path(args.home) if args.home else None

    now_fn = clock or (lambda: datetime.now(timezone.utc))
    now = now_fn()

    try:
        policy = load_policy(Path(args.policy))
    except PolicyError as exc:
        print(redact(f"Policy is invalid: {exc}", mapping), file=sys.stderr)
        return 1

    ensure_instance_dirs(home)
    h_path = health_path(home)
    prior_health = read_health(h_path)
    _report_skipped_health_records(prior_health, mapping)
    log_path = run_log_path(home)
    last_run_at = _read_last_run_at(log_path)
    age = health_state_age(prior_health.offerings, now=now)

    if args.dry_run:
        print(redact(f"Schedule: {policy.schedule}", mapping))
        print(redact(f"Last run: {last_run_at.isoformat() if last_run_at else 'never'}", mapping))
        print(
            redact(
                f"Health State age: {age if age is not None else 'never recorded'}",
                mapping,
            )
        )
        print(
            "Dry run: would check the proxy, evaluate the due gate, then chain "
            "probe, reduce, plan, the safety rail and deploy. No network call "
            "made, no file written."
        )
        return 0

    # A launchd tick fires far more often than most Policy would ever run.
    # Check the cheapest, optimistic case (proxy up) first: when even that
    # would not run — a disabled schedule, or an interval not yet elapsed —
    # no real proxy state changes the answer, so skip the network call
    # entirely. `due` only ever turns a run into a skip when the proxy is
    # required and down, never the reverse, so this pre-check is sound.
    optimistic = due(
        schedule=policy.schedule, last_run_at=last_run_at, proxy_up=True, health_age=age, now=now
    )
    if not optimistic.run:
        _append_tick_skip_line(log_path, now=now, reason=optimistic.reason, mapping=mapping)
        print(redact(f"Skipped: {optimistic.reason}", mapping))
        return 0

    checker = proxy_checker or functools.partial(_live_proxy_check, args.proxy_base)
    proxy_up = checker()

    decision = due(
        schedule=policy.schedule,
        last_run_at=last_run_at,
        proxy_up=proxy_up,
        health_age=age,
        now=now,
    )
    if not decision.run:
        _append_tick_skip_line(log_path, now=now, reason=decision.reason, mapping=mapping)
        print(redact(f"Skipped: {decision.reason}", mapping))
        return 0

    catch_up_note = " (catch-up)" if decision.catch_up else ""
    print(redact(f"Running: {decision.reason}{catch_up_note}", mapping))

    try:
        feed = load_feed(Path(args.feed))
    except Exception as exc:  # noqa: BLE001 - a read failure refuses, it never crashes
        print(redact(f"Refused to run: the Feed could not be read ({exc}).", mapping), file=sys.stderr)
        return 1

    implausible_feed_refusal = _implausible_feed_refusal(feed=feed, policy=policy, force=args.force)
    if implausible_feed_refusal is not None:
        print(redact(implausible_feed_refusal, mapping), file=sys.stderr)
        _append_tick_skip_line(
            log_path, now=now, reason=f"refused: {implausible_feed_refusal}", mapping=mapping
        )
        return 1

    # 1. Probe what is stale. The live transport authenticates per
    # provider (`_probe_live_transport`); the proxy's master key would
    # fail at every provider.
    worklist = build_worklist(feed=feed, policy=policy, health=prior_health, now=now)
    transport = probe_transport or _probe_live_transport(feed, env_path)
    outcomes = probe_offerings(worklist.targets, pacing=policy.pacing, transport=transport, now=now_fn)

    # 2. Reduce the outcomes into Health State, and write it. Fold in
    # the Observation Journal too: a failure the proxy recorded must
    # reach Health State, not just what this tick itself probed. Rotate
    # the Journal only after `reduce`'s result is safely written, per
    # ADR 0001.
    # The proxy records the ALIAS; Health State keys a Discovered
    # Offering by its Offering id, so resolve the keys first
    # (`journal.observation_key_map`) or the entry silently changes
    # nothing.
    try:
        next_health = _fold_into_health_state(
            home=home,
            outcomes=outcomes,
            admitted=worklist.admitted,
            passthrough_auth=frozenset(worklist.skipped_passthrough),
            now=now,
            key_map=observation_key_map(feed=feed, policy=policy),
        )
    except LockBusy as busy:
        # Another maintainer is already doing this work. That is not an
        # error: the tick fires more often than the interval on purpose.
        _append_tick_skip_line(home, f"another maintainer is running: {busy}", now)
        print(redact(f"Skipped: {busy}", mapping))
        return 0

    # 3. Plan with the REAL Health State this run just wrote, never a
    # stale one: `cmd_generate` also reads real Health State from disk,
    # but reading a run BEFORE probing means Sunsetting cannot yet see
    # a success this run's own Probe just recorded (correction 9). This
    # command chains probe, reduce, then plan, so `plan` always sees
    # this run's Probe results.
    result = plan(feed=feed, policy=policy, health=next_health.offerings, now=now)

    # 4. The safety rail, then write, snapshot and prune -- the exact
    # sequence `cmd_generate` applies, factored once so the two commands
    # cannot drift apart again (defect 5).
    out_path = Path(args.out)
    exit_code, new_count, _dropped_aliases = _apply_safety_rail_and_write(
        result=result,
        out_path=out_path,
        home=home,
        env_path=env_path,
        mapping=mapping,
        now=now,
        policy=policy,
        force=args.force,
    )
    if exit_code != 0:
        reason = result.refusal if result.refusal is not None else "refused: safety rail"
        _append_tick_skip_line(log_path, now=now, reason=f"refused: {reason}", mapping=mapping)
        return exit_code

    # 5. The proxy smoke check: one call per distinct translation rule,
    # through the running proxy, using the Health State this run just
    # wrote to pick the healthiest Offering per rule. Reports loudly,
    # changes nothing, blocks nothing (defect 5 -- this was the second
    # safety step `cmd_run` skipped that `cmd_smoke` alone applied).
    smoke_entries = build_smoke_entries(feed=feed, policy=policy)
    smoke_transport_fn = smoke_transport or functools.partial(
        live_smoke_transport,
        base_url=f"{args.proxy_base.rstrip('/')}/v1/chat/completions",
        credential=os.environ.get("LITELLM_MASTER_KEY"),
    )
    smoke_result = run_smoke_check(
        smoke_entries,
        health=next_health.offerings,
        transport=smoke_transport_fn,
        now=now_fn,
    )
    for check in smoke_result.checks:
        print(redact(format_smoke_line(check), mapping))
    if smoke_result.failed:
        print(
            redact(
                f"WARNING: {len(smoke_result.failed)} translation rule(s) FAILED "
                "the smoke check.",
                mapping,
            ),
            file=sys.stderr,
        )

    # 6. Deploy the provider modules, content-compare only.
    written_modules: list[Path] = []
    if args.provider_modules_source:
        target_dir = Path(args.provider_modules_target)
        written_modules = deploy_provider_modules(Path(args.provider_modules_source), target_dir)

    # 7. Append the run log, and notify only when there is news. A
    # smoke-check failure surfaces through the same `proxy_ok` gate
    # `detect_events` already fires "Proxy check failed" on: the smoke
    # check exists to catch exactly the fault a live proxy check cannot
    # (a stale proxy environment, an unregistered handler), so it is the
    # same news to the operator, through the one gate that already
    # exists rather than a second one invented here.
    from litellm_maintainer.paths import instance_home

    state_path = previous_run_state_path(instance_home(home))
    previous_run_state = read_previous_run_state(state_path)
    admitted = frozenset(result.report.admitted)
    candidates = frozenset(result.report.candidates)
    events = detect_events(
        previous=previous_run_state,
        admitted=admitted,
        candidates=candidates,
        previous_health=prior_health.offerings,
        health=next_health.offerings,
        proxy_ok=proxy_up and not smoke_result.failed,
        now=now,
    )
    notify_all(events, mapping=mapping, notifier=notifier or default_notifier)
    write_previous_run_state(state_path, admitted=admitted, candidates=candidates)

    append_run_log(log_path, now=now, report=result.report, notification_count=len(events), mapping=mapping)

    print(
        redact(
            f"Wrote {new_count} Aliases to {out_path}. "
            f"{len(written_modules)} provider module(s) deployed. "
            f"{len(events)} notification(s).",
            mapping,
        )
    )
    return 0


# --- install / uninstall: the launchd tick job ------------------------------


def cmd_install(args: argparse.Namespace) -> int:
    """Write the launchd plist that ticks `run`. Never calls `launchctl`.

    Idempotent: running this twice writes the same file (fixed by
    label), leaving exactly one job. Prints the `launchctl` command
    that registers the job; never runs it — the orchestrator decides
    whether the job actually starts.
    """
    spec = build_plist_spec(
        python_executable=args.python,
        policy_path=args.policy,
        feed_path=args.feed,
        home=args.home,
        tick_seconds=args.tick_seconds,
    )
    path = install_plist(Path(args.target_dir), spec)
    print(f"Wrote {path}")
    print(f"Run this to register the job: {launchctl_load_command(path)}")
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    """Remove the launchd plist. Safe when nothing is installed.

    Prints the `launchctl` command that unregisters the job first,
    since removing the file alone does not stop an already-running
    job; never runs the command itself.
    """
    from litellm_maintainer.schedule import DEFAULT_LABEL, plist_path

    target_dir = Path(args.target_dir)
    path = plist_path(target_dir, DEFAULT_LABEL)
    print(f"Run this first, to unregister the job: {launchctl_unload_command(path)}")

    removed = uninstall_plist(target_dir)
    if removed is None:
        print("Nothing was installed.")
    else:
        print(f"Removed {removed}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="litellm_maintainer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="Validate a Policy file")
    validate_parser.add_argument("--policy", required=True, help="Path to the Policy file")
    validate_parser.add_argument(
        "--env", default=None, help="Path to a .env-style file to redact from output"
    )
    validate_parser.set_defaults(func=cmd_validate)

    generate_parser = subparsers.add_parser(
        "generate", help="Generate a config from a Feed and a Policy"
    )
    generate_parser.add_argument("--feed", required=True, help="Path to the Feed document")
    generate_parser.add_argument("--policy", required=True, help="Path to the Policy file")
    generate_parser.add_argument(
        "--out",
        default=str(_default_out_path()),
        help="Path to write the Generated Config to (default: %(default)s)",
    )
    generate_parser.add_argument(
        "--env", default=None, help="Path to a .env-style file to redact from output"
    )
    generate_parser.add_argument(
        "--home", default=None, help="Instance directory (default: $LITELLM_MAINTAINER_HOME)"
    )
    generate_parser.add_argument(
        "--force",
        action="store_true",
        help="Write anyway when only a safety-rail threshold refused (never a validation failure)",
    )
    generate_parser.set_defaults(func=cmd_generate)

    probe_parser = subparsers.add_parser(
        "probe", help="Probe Offerings and update Health State"
    )
    probe_parser.add_argument("--feed", required=True, help="Path to the Feed document")
    probe_parser.add_argument("--policy", required=True, help="Path to the Policy file")
    probe_parser.add_argument(
        "--home", default=None, help="Instance directory (default: $LITELLM_MAINTAINER_HOME)"
    )
    probe_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the worklist and make no network call",
    )
    probe_parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Probe every target in scope, ignoring freshness and any "
            "recorded reset time. Use it when a provider refills early."
        ),
    )
    probe_parser.add_argument(
        "--provider",
        default=None,
        help="Probe only this provider. Use it to keep a first live sweep cheap.",
    )
    probe_parser.add_argument(
        "--env", default=None, help="Path to a .env-style file to redact from output"
    )
    probe_parser.set_defaults(func=cmd_probe)

    rollback_parser = subparsers.add_parser(
        "rollback", help="Restore the most recent Generated Config snapshot"
    )
    rollback_parser.add_argument(
        "--out",
        default=str(_default_out_path()),
        help="Path to the Generated Config to restore (default: %(default)s)",
    )
    rollback_parser.add_argument(
        "--home", default=None, help="Instance directory (default: $LITELLM_MAINTAINER_HOME)"
    )
    rollback_parser.add_argument(
        "--env", default=None, help="Path to a .env-style file to redact from output"
    )
    rollback_parser.set_defaults(func=cmd_rollback)

    status_parser = subparsers.add_parser(
        "status", help="Print what is offered, Excluded, Withheld, Sunsetting, and awaiting approval"
    )
    status_parser.add_argument("--feed", required=True, help="Path to the Feed document")
    status_parser.add_argument("--policy", required=True, help="Path to the Policy file")
    status_parser.add_argument(
        "--home", default=None, help="Instance directory (default: $LITELLM_MAINTAINER_HOME)"
    )
    status_parser.add_argument(
        "--env", default=None, help="Path to a .env-style file to redact from output"
    )
    status_parser.set_defaults(func=cmd_status)

    smoke_parser = subparsers.add_parser(
        "smoke",
        help="Check one Offering per distinct translation rule, through the running proxy",
    )
    smoke_parser.add_argument("--feed", required=True, help="Path to the Feed document")
    smoke_parser.add_argument("--policy", required=True, help="Path to the Policy file")
    smoke_parser.add_argument(
        "--home", default=None, help="Instance directory (default: $LITELLM_MAINTAINER_HOME)"
    )
    smoke_parser.add_argument(
        "--proxy-base",
        default="http://localhost:4000",
        help="The running proxy's base URL (default: %(default)s)",
    )
    smoke_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print which rule would be checked with which Alias, and call nothing",
    )
    smoke_parser.add_argument(
        "--env", default=None, help="Path to a .env-style file to redact from output"
    )
    smoke_parser.set_defaults(func=cmd_smoke)

    run_parser = subparsers.add_parser(
        "run",
        help="Run one scheduled tick: the due gate, then probe, reduce, plan, and deploy",
    )
    run_parser.add_argument("--feed", required=True, help="Path to the Feed document")
    run_parser.add_argument("--policy", required=True, help="Path to the Policy file")
    run_parser.add_argument(
        "--out",
        default=str(_default_out_path()),
        help="Path to write the Generated Config to (default: %(default)s)",
    )
    run_parser.add_argument(
        "--home", default=None, help="Instance directory (default: $LITELLM_MAINTAINER_HOME)"
    )
    run_parser.add_argument(
        "--env", default=None, help="Path to a .env-style file to redact from output"
    )
    run_parser.add_argument(
        "--proxy-base",
        default="http://localhost:4000",
        help="The running proxy's base URL, checked for liveliness (default: %(default)s)",
    )
    run_parser.add_argument(
        "--provider-modules-source",
        default=None,
        help="Directory of provider handler modules to deploy (default: none deployed)",
    )
    run_parser.add_argument(
        "--provider-modules-target",
        default=None,
        help="Directory to deploy provider handler modules into, content-compare only",
    )
    run_parser.add_argument(
        "--force",
        action="store_true",
        help="Write anyway when only a safety-rail threshold refused (never a validation failure)",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the schedule's own inputs and call nothing: no network, no write",
    )
    run_parser.set_defaults(func=cmd_run)

    # Defect 3: `watch` had no subcommand at all, so `watcher.cmd_watch`
    # was unreachable. Wired per `watcher.py`'s own footer: it needs the
    # same paths `run` does, since `watch`'s `run_maintainer` calls
    # `cmd_run` (defect 4), plus its own `--interval`.
    watch_parser = subparsers.add_parser(
        "watch", help="Watch the Observation Journal and run the maintainer promptly"
    )
    watch_parser.add_argument("--feed", required=True, help="Path to the Feed document")
    watch_parser.add_argument("--policy", required=True, help="Path to the Policy file")
    watch_parser.add_argument(
        "--out",
        default=str(_default_out_path()),
        help="Path to write the Generated Config to (default: %(default)s)",
    )
    watch_parser.add_argument(
        "--home", default=None, help="Instance directory (default: $LITELLM_MAINTAINER_HOME)"
    )
    watch_parser.add_argument(
        "--env", default=None, help="Path to a .env-style file to redact from output"
    )
    watch_parser.add_argument(
        "--proxy-base",
        default="http://localhost:4000",
        help="The running proxy's base URL, checked for liveliness (default: %(default)s)",
    )
    watch_parser.add_argument(
        "--provider-modules-source",
        default=None,
        help="Directory of provider handler modules to deploy (default: none deployed)",
    )
    watch_parser.add_argument(
        "--provider-modules-target",
        default=None,
        help="Directory to deploy provider handler modules into, content-compare only",
    )
    watch_parser.add_argument(
        "--force",
        action="store_true",
        help="Write anyway when only a safety-rail threshold refused (never a validation failure)",
    )
    litellm_maintainer.watcher.add_watch_arguments(watch_parser)
    watch_parser.set_defaults(func=litellm_maintainer.watcher.cmd_watch, dry_run=False)

    install_parser = subparsers.add_parser(
        "install", help="Write the launchd plist that ticks 'run'. Never calls launchctl."
    )
    install_parser.add_argument(
        "--policy", required=True, help="Path the installed job passes to 'run --policy'"
    )
    install_parser.add_argument(
        "--feed", required=True, help="Path the installed job passes to 'run --feed'"
    )
    install_parser.add_argument(
        "--home", default=None, help="Path the installed job passes to 'run --home'"
    )
    install_parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable the plist invokes (default: %(default)s)",
    )
    install_parser.add_argument(
        "--tick-seconds",
        type=int,
        default=DEFAULT_TICK_SECONDS,
        help="How often launchd ticks 'run' (default: %(default)s)",
    )
    install_parser.add_argument(
        "--target-dir",
        default=str(Path.home() / "Library" / "LaunchAgents"),
        help="Directory to write the plist into (default: %(default)s)",
    )
    install_parser.set_defaults(func=cmd_install)

    uninstall_parser = subparsers.add_parser(
        "uninstall", help="Remove the launchd plist. Safe when nothing is installed."
    )
    uninstall_parser.add_argument(
        "--target-dir",
        default=str(Path.home() / "Library" / "LaunchAgents"),
        help="Directory the plist was written into (default: %(default)s)",
    )
    uninstall_parser.set_defaults(func=cmd_uninstall)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
