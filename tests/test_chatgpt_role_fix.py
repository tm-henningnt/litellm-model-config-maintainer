"""Tests for the ChatGPT system-role-fix hook.

The hook derives its Alias set from the config file the proxy loaded
(`LITELLM_CONFIG_PATH`). These tests write a small config to a temp
directory and assert on behaviour an operator would recognise: an
Alias present in the config gets its system role rewritten, and an
Alias absent from the config does not.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "providers"))


CONFIG_YAML = """
model_list:
  - model_name: claude-gpt-5.6-sol
    litellm_params:
      model: chatgpt/gpt-5.6-sol
  - model_name: some-other-model
    litellm_params:
      model: anthropic/claude-opus-4.8
"""


def _make_hook(config_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_CONFIG_PATH", str(config_path))
    import chatgpt_role_fix

    importlib.reload(chatgpt_role_fix)
    return chatgpt_role_fix.ChatGPTSystemRoleFix()


def test_an_alias_present_in_the_config_gets_its_system_role_rewritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_YAML)
    hook = _make_hook(config_path, monkeypatch)

    data = {
        "model": "claude-gpt-5.6-sol",
        "messages": [{"role": "system", "content": "be helpful"}],
    }

    result = asyncio.run(hook.async_pre_call_hook(None, None, data, "completion"))

    assert result["messages"][0]["role"] == "developer"


def test_an_alias_absent_from_the_config_does_not_get_rewritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_YAML)
    hook = _make_hook(config_path, monkeypatch)

    data = {
        "model": "some-other-model",
        "messages": [{"role": "system", "content": "be helpful"}],
    }

    result = asyncio.run(hook.async_pre_call_hook(None, None, data, "completion"))

    assert result["messages"][0]["role"] == "system"


def test_a_new_alias_added_to_the_config_is_picked_up_without_a_code_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_YAML)
    hook = _make_hook(config_path, monkeypatch)

    # Add a seventh alias the hook never held in a hard-coded list.
    config_path.write_text(
        CONFIG_YAML
        + """
  - model_name: claude-gpt-5.7-nova
    litellm_params:
      model: chatgpt/gpt-5.7-nova
"""
    )
    import os
    import time

    new_time = time.time() + 5
    os.utime(config_path, (new_time, new_time))

    data = {
        "model": "claude-gpt-5.7-nova",
        "messages": [{"role": "system", "content": "be helpful"}],
    }

    result = asyncio.run(hook.async_pre_call_hook(None, None, data, "completion"))

    assert result["messages"][0]["role"] == "developer"
