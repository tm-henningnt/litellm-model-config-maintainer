"""Command-line entry points.

Keep this module thin. The work belongs in the module a command wraps —
`validate` wraps `litellm_maintainer.policy`.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from litellm_maintainer.feed import load_feed
from litellm_maintainer.generate import write_config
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


def _default_env_path() -> Path | None:
    candidate = Path(".env.local")
    return candidate if candidate.exists() else None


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
    """Read the Feed and the operator's Policy, and write a Generated Config.

    Health State is not read yet (ticket 11 wires it in); this command
    passes an empty Health State. Exit 0 on success. Exit 1 when the
    Policy is invalid, printing a message that names the offending key.
    """
    env_path = Path(args.env) if args.env else _default_env_path()
    mapping = build_redaction_map(env_path)
    try:
        policy = load_policy(Path(args.policy))
    except PolicyError as exc:
        print(redact(f"Policy is invalid: {exc}", mapping), file=sys.stderr)
        return 1

    feed = load_feed(Path(args.feed))
    result = plan(feed=feed, policy=policy, health={}, now=datetime.now(timezone.utc))

    # Warning: never write a refused result. `plan` returns an empty
    # config with the refusal, so an unconditional write replaced the
    # Generated Config with an empty model list. Ticket 10 owns the
    # full safety rail; this gate is the minimum that stops a known
    # bad write.
    if result.refusal is not None:
        print(redact(f"Refused to write: {result.refusal}", mapping), file=sys.stderr)
        return 1

    out_path = Path(args.out)
    write_config(result.config, out_path)

    entry_count = len(result.config.get("model_list", []))
    print(redact(f"Wrote {entry_count} Aliases to {out_path}", mapping))
    if result.report.candidates:
        print(redact(f"Candidates awaiting approval: {len(result.report.candidates)}", mapping))
        for candidate_id in result.report.candidates:
            print(redact(f"  {candidate_id}", mapping))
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

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
