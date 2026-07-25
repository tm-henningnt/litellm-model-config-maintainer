"""Tests for the schedule gate (`due`), the plist, and the `run` tick.

See CONTEXT.md, the spec's "Schedule" section, and
`.scratch/maintainer-v1/spec-corrections.md`, correction 9: the
scheduled tick chains probe, reduce, then plan. It never plans alone.

Every test name states a rule an operator would recognise, per the
spec's "What makes a good test here".
"""

from __future__ import annotations

import inspect
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

import litellm_maintainer.schedule as schedule_module
from litellm_maintainer.policy import Schedule, load_policy
from litellm_maintainer.reduce import HealthState, OfferingHealth
from litellm_maintainer.schedule import (
    Decision,
    build_plist_spec,
    due,
    health_state_age,
    install,
    launchctl_load_command,
    launchctl_unload_command,
    render_plist,
    uninstall,
)

NOW = datetime(2026, 7, 25, 12, 0, tzinfo=timezone.utc)
FRESH = timedelta(hours=1)


def _schedule(
    *,
    enabled: bool = True,
    interval_minutes: int = 60,
    require_proxy: bool = True,
    maximum_staleness_hours: float = 24.0,
) -> Schedule:
    return Schedule(
        enabled=enabled,
        interval_minutes=interval_minutes,
        require_proxy=require_proxy,
        maximum_staleness_hours=maximum_staleness_hours,
    )


# --- due: the gate rules -----------------------------------------------


def test_a_disabled_schedule_does_not_run():
    decision = due(
        schedule=_schedule(enabled=False),
        last_run_at=NOW - timedelta(hours=5),
        proxy_up=True,
        health_age=FRESH,
        now=NOW,
    )
    assert decision.run is False
    assert "disabled" in decision.reason


def test_an_interval_that_has_not_elapsed_does_not_run():
    decision = due(
        schedule=_schedule(interval_minutes=60),
        last_run_at=NOW - timedelta(minutes=10),
        proxy_up=True,
        health_age=FRESH,
        now=NOW,
    )
    assert decision.run is False
    assert "interval" in decision.reason


def test_an_interval_that_has_elapsed_runs():
    decision = due(
        schedule=_schedule(interval_minutes=60),
        last_run_at=NOW - timedelta(minutes=60),
        proxy_up=True,
        health_age=FRESH,
        now=NOW,
    )
    assert decision.run is True
    assert decision.catch_up is False


def test_a_first_ever_run_has_no_last_run_time_and_still_runs():
    decision = due(
        schedule=_schedule(interval_minutes=60),
        last_run_at=None,
        proxy_up=True,
        health_age=FRESH,
        now=NOW,
    )
    assert decision.run is True
    assert decision.catch_up is False


def test_a_down_proxy_does_not_run_when_policy_requires_a_proxy():
    decision = due(
        schedule=_schedule(require_proxy=True, interval_minutes=60),
        last_run_at=NOW - timedelta(minutes=60),
        proxy_up=False,
        health_age=FRESH,
        now=NOW,
    )
    assert decision.run is False
    assert "proxy" in decision.reason


def test_a_down_proxy_does_run_when_policy_does_not_require_one():
    decision = due(
        schedule=_schedule(require_proxy=False, interval_minutes=60),
        last_run_at=NOW - timedelta(minutes=60),
        proxy_up=False,
        health_age=FRESH,
        now=NOW,
    )
    assert decision.run is True


def test_health_older_than_maximum_staleness_forces_a_run_despite_a_down_proxy():
    decision = due(
        schedule=_schedule(
            require_proxy=True, interval_minutes=60, maximum_staleness_hours=24.0
        ),
        # The interval has not even elapsed: staleness must still win.
        last_run_at=NOW - timedelta(minutes=5),
        proxy_up=False,
        health_age=timedelta(hours=25),
        now=NOW,
    )
    assert decision.run is True
    assert "stale" in decision.reason.lower()


def test_health_never_recorded_counts_as_stale_and_forces_a_run_despite_a_down_proxy():
    decision = due(
        schedule=_schedule(require_proxy=True, interval_minutes=60),
        last_run_at=NOW - timedelta(minutes=5),
        proxy_up=False,
        health_age=None,
        now=NOW,
    )
    assert decision.run is True


def test_fresh_health_does_not_force_a_run_past_a_down_proxy():
    decision = due(
        schedule=_schedule(
            require_proxy=True, interval_minutes=60, maximum_staleness_hours=24.0
        ),
        last_run_at=NOW - timedelta(minutes=60),
        proxy_up=False,
        health_age=timedelta(hours=1),
        now=NOW,
    )
    assert decision.run is False


def test_a_proxy_returning_after_a_long_absence_produces_exactly_one_catch_up_run():
    """Two consecutive ticks. The first, after a long gap, is a catch-up.
    The second, moments after the first ran, is not — because the run
    that just happened advances `last_run_at`, as `cli.cmd_run` does."""
    schedule = _schedule(require_proxy=True, interval_minutes=60)

    first = due(
        schedule=schedule,
        last_run_at=NOW - timedelta(hours=10),
        proxy_up=True,
        health_age=FRESH,
        now=NOW,
    )
    assert first.run is True
    assert first.catch_up is True

    second = due(
        schedule=schedule,
        last_run_at=NOW,  # the pipeline recorded the catch-up run at NOW
        proxy_up=True,
        health_age=FRESH,
        now=NOW + timedelta(minutes=1),
    )
    assert second.run is False
    assert second.catch_up is False


def test_an_ordinary_on_time_run_is_not_a_catch_up():
    decision = due(
        schedule=_schedule(require_proxy=True, interval_minutes=60),
        last_run_at=NOW - timedelta(minutes=61),
        proxy_up=True,
        health_age=FRESH,
        now=NOW,
    )
    assert decision.run is True
    assert decision.catch_up is False


def test_schedule_module_reads_no_clock_environment_or_network():
    source = inspect.getsource(schedule_module)
    for forbidden in ("datetime.now", "utcnow", "os.environ", "httpx"):
        assert forbidden not in source, f"{forbidden!r} must not appear in schedule.py"


# --- health_state_age ----------------------------------------------------


def test_health_state_age_is_none_when_nothing_has_ever_answered():
    assert health_state_age({}, now=NOW) is None


def test_health_state_age_is_the_gap_since_the_most_recent_success():
    offerings = {
        "a": OfferingHealth(last_success_at=NOW - timedelta(hours=5)),
        "b": OfferingHealth(last_success_at=NOW - timedelta(hours=1)),
    }
    assert health_state_age(offerings, now=NOW) == timedelta(hours=1)


# --- install / uninstall / the plist -------------------------------------


def _spec(*, home: str | None = None) -> schedule_module.PlistSpec:
    return build_plist_spec(
        python_executable="/usr/bin/python3",
        policy_path="/instance/policy.yaml",
        feed_path="/instance/feed.json",
        home=home,
    )


def test_install_twice_leaves_one_job(tmp_path: Path):
    target = tmp_path / "LaunchAgents"
    spec = _spec()

    install(target, spec)
    install(target, spec)

    matches = list(target.glob("*.plist"))
    assert len(matches) == 1


def test_uninstall_with_nothing_installed_does_not_fail(tmp_path: Path):
    target = tmp_path / "LaunchAgents"
    assert uninstall(target) is None


def test_uninstall_removes_the_installed_job(tmp_path: Path):
    target = tmp_path / "LaunchAgents"
    spec = _spec()
    path = install(target, spec)
    assert path.exists()

    removed = uninstall(target, spec.label)

    assert removed == path
    assert not path.exists()


def _policy_raw(interval_minutes: int) -> dict:
    return {
        "providers": {},
        "quality": {"minimum_coding_score": 18},
        "approved_candidates": [],
        "naming": {"alias_prefix": "claude-", "provider_labels": {}, "alias_overrides": {}},
        "withheld": {},
        "declared": [],
        "pacing": {"default": {"concurrency": 1, "minimum_interval_seconds": 1}},
        "schedule": {
            "enabled": True,
            "interval_minutes": interval_minutes,
            "require_proxy": True,
            "maximum_staleness_hours": 24,
        },
        "safety": {"maximum_removal_share": 0.25, "snapshot_count": 10},
    }


def test_changing_the_interval_in_policy_does_not_change_the_plist(tmp_path: Path):
    policy_path = tmp_path / "policy.yaml"

    policy_path.write_text(yaml.safe_dump(_policy_raw(5)))
    policy_short = load_policy(policy_path)
    plist_short = render_plist(
        build_plist_spec(
            python_executable="/usr/bin/python3",
            policy_path=str(policy_path),
            feed_path="/instance/feed.json",
        )
    )

    policy_path.write_text(yaml.safe_dump(_policy_raw(120)))
    policy_long = load_policy(policy_path)
    plist_long = render_plist(
        build_plist_spec(
            python_executable="/usr/bin/python3",
            policy_path=str(policy_path),
            feed_path="/instance/feed.json",
        )
    )

    assert policy_short.schedule.interval_minutes != policy_long.schedule.interval_minutes
    assert plist_short == plist_long


def test_disabling_the_schedule_in_policy_does_not_change_the_plist(tmp_path: Path):
    policy_path = tmp_path / "policy.yaml"

    enabled_raw = _policy_raw(60)
    policy_path.write_text(yaml.safe_dump(enabled_raw))
    plist_enabled = render_plist(
        build_plist_spec(
            python_executable="/usr/bin/python3",
            policy_path=str(policy_path),
            feed_path="/instance/feed.json",
        )
    )

    disabled_raw = _policy_raw(60)
    disabled_raw["schedule"]["enabled"] = False
    policy_path.write_text(yaml.safe_dump(disabled_raw))
    plist_disabled = render_plist(
        build_plist_spec(
            python_executable="/usr/bin/python3",
            policy_path=str(policy_path),
            feed_path="/instance/feed.json",
        )
    )

    assert plist_enabled == plist_disabled


def test_install_never_calls_launchctl_it_only_prints_the_command(tmp_path: Path):
    source = inspect.getsource(schedule_module)
    assert "subprocess" not in source

    target = tmp_path / "LaunchAgents"
    path = install(target, _spec())

    assert launchctl_load_command(path) == f"launchctl load -w {path}"
    assert launchctl_unload_command(path) == f"launchctl unload {path}"


# --- the `run` command: chaining, --dry-run, and CLI-level install ------

import json

import litellm_maintainer.cli as cli_module
from litellm_maintainer.cli import build_parser, main
from litellm_maintainer.plan import PlanReport, PlanResult


def _run_policy_raw(*, require_proxy: bool = False) -> dict:
    return {
        "providers": {},
        "quality": {"minimum_coding_score": 18},
        "approved_candidates": [],
        "naming": {"alias_prefix": "claude-", "provider_labels": {}, "alias_overrides": {}},
        "withheld": {},
        "declared": [],
        "pacing": {"default": {"concurrency": 1, "minimum_interval_seconds": 1}},
        "schedule": {
            "enabled": True,
            "interval_minutes": 60,
            "require_proxy": require_proxy,
            "maximum_staleness_hours": 24,
        },
        "safety": {"maximum_removal_share": 0.25, "snapshot_count": 10},
    }


def _write_run_fixtures(tmp_path: Path, *, require_proxy: bool = False) -> tuple[Path, Path]:
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump(_run_policy_raw(require_proxy=require_proxy)))
    feed_path = tmp_path / "feed.json"
    feed_path.write_text(json.dumps({"schema_version": "test", "providers": [], "models": []}))
    return policy_path, feed_path


def _run_args(policy_path: Path, feed_path: Path, tmp_path: Path, *, dry_run: bool = False):
    parser = build_parser()
    argv = [
        "run",
        "--policy",
        str(policy_path),
        "--feed",
        str(feed_path),
        "--home",
        str(tmp_path),
        "--out",
        str(tmp_path / "config.yaml"),
    ]
    if dry_run:
        argv.append("--dry-run")
    return parser.parse_args(argv)


def test_run_dry_run_calls_the_proxy_checker_the_transport_and_the_notifier_never():
    """`run --dry-run` reports what it would do and calls nothing."""

    def _boom(*a, **k):
        raise AssertionError("dry-run must call nothing")

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        policy_path, feed_path = _write_run_fixtures(tmp_path)
        args = _run_args(policy_path, feed_path, tmp_path, dry_run=True)

        exit_code = cli_module.cmd_run(
            args,
            proxy_checker=_boom,
            probe_transport=_boom,
            notifier=_boom,
        )

        assert exit_code == 0
        # No Health State, no Generated Config, no run log: nothing written.
        assert not (tmp_path / "state" / "health.json").exists()
        assert not (tmp_path / "config.yaml").exists()


def test_run_chains_probe_then_reduce_then_plan_never_plans_alone(tmp_path: Path, monkeypatch):
    """Correction 9: the scheduled tick probes, reduces, then plans, in
    that order, and `plan` sees the Health State `reduce` just produced
    -- never the empty dict `generate` uses on its own."""
    policy_path, feed_path = _write_run_fixtures(tmp_path, require_proxy=False)
    args = _run_args(policy_path, feed_path, tmp_path)

    call_order: list[str] = []
    post_probe_health = {"marker:offering": OfferingHealth(bucket="answered")}

    def fake_probe_offerings(targets, *, pacing, transport, now):
        call_order.append("probe_offerings")
        return {}

    def fake_reduce(*, prior, outcomes, observations, admitted, passthrough_auth, now):
        call_order.append("reduce")
        assert prior.offerings == {}
        return HealthState(offerings=post_probe_health)

    def fake_plan(*, feed, policy, health, now):
        call_order.append("plan")
        assert health == post_probe_health, (
            "plan must see the Health State reduce just wrote, not the "
            "empty prior Health State"
        )
        return PlanResult(
            config={
                "model_list": [
                    {"model_name": "claude-test", "litellm_params": {"model": "anthropic/test"}}
                ]
            },
            report=PlanReport(admitted=("declared:test",), aliases={}),
        )

    monkeypatch.setattr(cli_module, "probe_offerings", fake_probe_offerings)
    monkeypatch.setattr(cli_module, "reduce", fake_reduce)
    monkeypatch.setattr(cli_module, "plan", fake_plan)

    exit_code = cli_module.cmd_run(
        args,
        proxy_checker=lambda: True,
        probe_transport=lambda target: None,
        notifier=lambda message: None,
    )

    assert exit_code == 0
    assert call_order == ["probe_offerings", "reduce", "plan"]
    written = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert [e["model_name"] for e in written["model_list"]] == ["claude-test"]


def test_run_skips_and_logs_why_when_the_schedule_is_disabled(tmp_path: Path):
    policy_path = tmp_path / "policy.yaml"
    raw = _run_policy_raw()
    raw["schedule"]["enabled"] = False
    policy_path.write_text(yaml.safe_dump(raw))
    feed_path = tmp_path / "feed.json"
    feed_path.write_text(json.dumps({"schema_version": "test", "providers": [], "models": []}))
    args = _run_args(policy_path, feed_path, tmp_path)

    def _boom(*a, **k):
        raise AssertionError("a disabled schedule must call no transport or checker")

    exit_code = cli_module.cmd_run(
        args, proxy_checker=_boom, probe_transport=_boom, notifier=_boom
    )

    assert exit_code == 0
    log_path = tmp_path / "state" / "runs.log"
    assert "disabled" in log_path.read_text()
    assert not (tmp_path / "config.yaml").exists()


def test_install_command_writes_a_plist_and_uninstall_removes_it(tmp_path: Path):
    target_dir = tmp_path / "LaunchAgents"

    install_exit = main(
        [
            "install",
            "--policy",
            "/instance/policy.yaml",
            "--feed",
            "/instance/feed.json",
            "--target-dir",
            str(target_dir),
        ]
    )
    assert install_exit == 0
    plists = list(target_dir.glob("*.plist"))
    assert len(plists) == 1

    # Idempotent through the CLI too.
    main(
        [
            "install",
            "--policy",
            "/instance/policy.yaml",
            "--feed",
            "/instance/feed.json",
            "--target-dir",
            str(target_dir),
        ]
    )
    assert len(list(target_dir.glob("*.plist"))) == 1

    uninstall_exit = main(["uninstall", "--target-dir", str(target_dir)])
    assert uninstall_exit == 0
    assert list(target_dir.glob("*.plist")) == []


def test_uninstall_command_with_nothing_installed_does_not_fail(tmp_path: Path):
    target_dir = tmp_path / "LaunchAgents"
    exit_code = main(["uninstall", "--target-dir", str(target_dir)])
    assert exit_code == 0
