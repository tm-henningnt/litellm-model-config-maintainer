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

from litellm_maintainer.feed import load_feed
from litellm_maintainer.generate import read_previous_config, write_config
from litellm_maintainer.health import read_health, write_health
from litellm_maintainer.plan import plan
from litellm_maintainer.policy import PolicyError, describe_policy, load_policy
from litellm_maintainer.prober import (
    build_worklist,
    format_summary_line,
    live_transport,
    probe_offerings,
)
from litellm_maintainer.redact import build_redaction_map, redact
from litellm_maintainer.reduce import reduce
from litellm_maintainer.report import print_status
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
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, value = line.split("=", 1)
                file_values[name.strip()] = value.strip()

    def resolver(name: str) -> str | None:
        return os.environ.get(name) or file_values.get(name) or None

    return resolver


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
    (ticket 16); a scheduled run must never plan alone.
    """
    from litellm_maintainer.paths import health_path, snapshots_dir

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

    implausible_feed_refusal = refusal_for_implausible_feed(
        len(feed.offerings), providers_configured=bool(policy.providers)
    )
    if implausible_feed_refusal is not None and not args.force:
        print(redact(implausible_feed_refusal, mapping), file=sys.stderr)
        return 1

    health_state = read_health(health_path(home))
    if not health_state.offerings:
        print(
            redact(
                "Warning: Health State is empty. No Offering can be Sunsetting "
                "on this run, so a hidden Offering the operator already runs "
                "stays out until a Probe records it working at least once. "
                "Run 'probe' before 'generate' to avoid this. See "
                "spec-corrections.md, correction 9.",
                mapping,
            )
        )

    now = datetime.now(timezone.utc)
    result = plan(feed=feed, policy=policy, health=health_state.offerings, now=now)

    # Warning: never write a refused result. `plan` returns an empty
    # config with the refusal, so an unconditional write replaced the
    # Generated Config with an empty model list.
    if result.refusal is not None:
        print(redact(f"Refused to write: {result.refusal}", mapping), file=sys.stderr)
        return 1

    if not health_state.offerings and result.report.restorable_by_probe:
        print(
            redact(
                "Warning: a Probe run would restore "
                f"{len(result.report.restorable_by_probe)} Sunsetting Offering(s) "
                "this run drops for lack of Health State: "
                f"{', '.join(sorted(result.report.restorable_by_probe))}.",
                mapping,
            )
        )

    out_path = Path(args.out)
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
        return 1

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
        if not args.force:
            print(redact(threshold_refusal_message, mapping), file=sys.stderr)
            return 1
        print(redact(f"Forced past refusal: {threshold_refusal_message}", mapping))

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

    feed = load_feed(Path(args.feed))
    now = datetime.now(timezone.utc)

    from litellm_maintainer.paths import health_path

    home = Path(args.home) if args.home else None
    h_path = health_path(home)
    prior_health = read_health(h_path)

    worklist = build_worklist(feed=feed, policy=policy, health=prior_health, now=now)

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
    # makes a real network call per target in `worklist.targets`.
    outcomes = probe_offerings(
        worklist.targets,
        pacing=policy.pacing,
        transport=live_transport,
        now=lambda: datetime.now(timezone.utc),
    )
    next_health = reduce(
        prior=prior_health,
        outcomes=outcomes,
        observations=[],
        admitted=worklist.admitted,
        passthrough_auth=frozenset(worklist.skipped_passthrough),
        now=now,
    )
    write_health(h_path, next_health)

    print("Results:")
    for target in worklist.targets:
        print(redact(format_summary_line(target.key, outcomes[target.key]), mapping))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    """Print what is offered, Excluded, Withheld, Sunsetting, and awaiting approval.

    Read-only: makes no network call, writes no file. Ticket 13
    (`report.py`). Exit 0 on success. Exit 1 when the Policy is
    invalid or the Feed could not be read, printing why.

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

    Exit 0 whether or not a rule reports FAILED or UNVERIFIED: the
    smoke check reports loudly, it never refuses a write and never
    changes Health State (ticket 14). Exit 1 only when the Policy is
    invalid, printing a message that names the offending key.
    """
    env_path = Path(args.env) if args.env else _default_env_path()
    mapping = build_redaction_map(env_path)
    try:
        policy = load_policy(Path(args.policy))
    except PolicyError as exc:
        print(redact(f"Policy is invalid: {exc}", mapping), file=sys.stderr)
        return 1

    feed = load_feed(Path(args.feed))
    entries = build_smoke_entries(feed=feed, policy=policy)
    grouped = group_by_rule(entries)

    from litellm_maintainer.paths import health_path

    home = Path(args.home) if args.home else None
    health_state = read_health(health_path(home))

    print(redact(f"{len(grouped)} distinct translation rule(s) to check", mapping))
    for rule in sorted(grouped):
        chosen = pick_healthiest(grouped[rule], health=health_state.offerings)
        if chosen is None:
            print(redact(f"  {rule}: UNVERIFIED (no healthy Offering)", mapping))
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

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
