"""Command-line entry points.

Keep this module thin. The work belongs in the module a command wraps —
`validate` wraps `litellm_maintainer.policy`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from litellm_maintainer.policy import PolicyError, describe_policy, load_policy
from litellm_maintainer.redact import build_redaction_map, redact


def _default_env_path() -> Path | None:
    candidate = Path(".env.local")
    return candidate if candidate.exists() else None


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="litellm_maintainer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="Validate a Policy file")
    validate_parser.add_argument("--policy", required=True, help="Path to the Policy file")
    validate_parser.add_argument(
        "--env", default=None, help="Path to a .env-style file to redact from output"
    )
    validate_parser.set_defaults(func=cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
