"""Policy's `allowances` block: the Tier the operator states an Allowance
bills under.

Assert external behaviour: what `parse_policy` returns, and what makes it
raise `PolicyError` naming the offending key. See CONTEXT.md, "Tier", and
ticket 12.
"""

from __future__ import annotations

import pytest

from litellm_maintainer.policy import AllowanceInfo, PolicyError, parse_policy
from test_policy import _valid_policy_dict


def test_a_policy_naming_no_allowances_block_gets_an_empty_mapping():
    policy = parse_policy(_valid_policy_dict())

    assert policy.allowances == {}


def test_an_allowances_entry_states_a_tier():
    raw = _valid_policy_dict()
    raw["allowances"] = {
        "pool:claude-subscription": {"tier": "claude-max-5x"},
        "credential:EXAMPLE_CHATGPT_SEAT1_WORKER_KEY": {"tier": "chatgpt-plus"},
    }

    policy = parse_policy(raw)

    assert policy.allowances["pool:claude-subscription"] == AllowanceInfo(
        tier="claude-max-5x"
    )
    assert (
        policy.allowances["credential:EXAMPLE_CHATGPT_SEAT1_WORKER_KEY"].tier
        == "chatgpt-plus"
    )


def test_tier_is_published_verbatim_including_odd_characters():
    raw = _valid_policy_dict()
    odd_tier = "Claude Max 5x — \"beta\" (2026-07) 100%"
    raw["allowances"] = {"pool:claude-subscription": {"tier": odd_tier}}

    policy = parse_policy(raw)

    assert policy.allowances["pool:claude-subscription"].tier == odd_tier


def test_an_entry_may_state_no_tier_at_all():
    raw = _valid_policy_dict()
    raw["allowances"] = {"pool:claude-subscription": {}}

    policy = parse_policy(raw)

    assert policy.allowances["pool:claude-subscription"].tier is None


def test_a_malformed_allowance_id_key_is_a_policy_error():
    raw = _valid_policy_dict()
    raw["allowances"] = {"claude-subscription": {"tier": "claude-max-5x"}}

    with pytest.raises(PolicyError, match="well-formed Allowance id"):
        parse_policy(raw)


def test_an_unrecognised_key_in_an_entry_is_a_policy_error():
    raw = _valid_policy_dict()
    raw["allowances"] = {
        "pool:claude-subscription": {"tier": "claude-max-5x", "plan": "x"}
    }

    with pytest.raises(PolicyError, match="not a recognised key"):
        parse_policy(raw)


def test_tier_must_be_a_string():
    raw = _valid_policy_dict()
    raw["allowances"] = {"pool:claude-subscription": {"tier": 5}}

    with pytest.raises(PolicyError, match="tier"):
        parse_policy(raw)


def test_allowances_must_be_a_mapping():
    raw = _valid_policy_dict()
    raw["allowances"] = ["pool:claude-subscription"]

    with pytest.raises(PolicyError, match="allowances"):
        parse_policy(raw)


def test_an_entry_must_be_a_mapping():
    raw = _valid_policy_dict()
    raw["allowances"] = {"pool:claude-subscription": "claude-max-5x"}

    with pytest.raises(PolicyError, match="allowances.pool:claude-subscription"):
        parse_policy(raw)
