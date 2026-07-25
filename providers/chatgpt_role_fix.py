"""
Rewrites system prompts for the litellm `chatgpt/` provider.

The ChatGPT subscription backend needs the `developer` role. It does not
accept the `system` role, and litellm does not convert the role for this
provider. Add this hook to convert it.

The hook does two things to a request for a `chatgpt/` model:

1. It moves a top-level Anthropic `system` field into the messages list.
2. It changes every `system` role to `developer`.

litellm converts between the Anthropic and OpenAI request shapes on its
own, so no other provider needs this hook. Only the role name is special.

## Why the hook reads the config file

litellm calls `async_pre_call_hook` before it resolves the alias to a
deployment. The hook therefore sees the alias that the client sent, such
as `claude-gpt-5.6-sol`, and not the resolved `chatgpt/gpt-5.6-sol`. The
hook must know which aliases belong to the `chatgpt/` provider.

An earlier version of this file held that list by hand. Such a list goes
stale without a symptom: a new alias gets no rewrite and the request
fails at the provider. This version reads the same config file that the
proxy loaded, so the two cannot disagree.

## Install

Copy this file next to your `config.yaml`, then register it:

```yaml
litellm_settings:
  callbacks:
    - chatgpt_role_fix.chatgpt_system_role_fix
```

The hook finds the config file from `LITELLM_CONFIG_PATH`, then
`LITELLM_CONFIG_DIR`, then the working directory, then its own directory.
If it finds no config file, it falls back to a prefix test and writes a
warning. It never raises an error while it loads, because an error there
stops the proxy from starting.
"""

import os
from pathlib import Path
from typing import Any, Optional, Set, Tuple

import yaml
from litellm._logging import verbose_logger
from litellm.integrations.custom_logger import CustomLogger

PROVIDER_PREFIX = "chatgpt/"


def _candidate_config_paths() -> list[Path]:
    paths: list[Path] = []
    explicit = os.environ.get("LITELLM_CONFIG_PATH")
    if explicit:
        paths.append(Path(explicit))
    config_dir = os.environ.get("LITELLM_CONFIG_DIR")
    if config_dir:
        paths.append(Path(config_dir) / "config.yaml")
    paths.append(Path.cwd() / "config.yaml")
    paths.append(Path(__file__).resolve().parent / "config.yaml")
    return paths


def _find_config() -> Optional[Path]:
    for path in _candidate_config_paths():
        if path.is_file():
            return path
    return None


def _read_aliases(path: Path) -> Set[str]:
    """Return every model_name whose model targets the chatgpt provider."""
    with open(path) as handle:
        config = yaml.safe_load(handle) or {}
    aliases: Set[str] = set()
    for entry in config.get("model_list") or []:
        if not isinstance(entry, dict):
            continue
        params = entry.get("litellm_params") or {}
        target = str(params.get("model") or "")
        name = entry.get("model_name")
        if name and target.startswith(PROVIDER_PREFIX):
            aliases.add(str(name))
    return aliases


class ChatGPTSystemRoleFix(CustomLogger):
    """Converts the system role to the developer role for chatgpt models."""

    def __init__(self) -> None:
        super().__init__()
        self._aliases: Set[str] = set()
        self._signature: Optional[Tuple[str, float]] = None
        self._refresh_aliases()

    def _refresh_aliases(self) -> None:
        """Reload the alias set when the config file changes.

        The proxy restarts on a config change when it runs with --reload,
        so this is usually a no-op. It keeps the hook correct when the
        proxy runs without that flag.
        """
        path = _find_config()
        if path is None:
            if self._signature is not None or not self._aliases:
                verbose_logger.warning(
                    "chatgpt_role_fix: found no config.yaml. The hook now "
                    "matches the %s prefix only. Set LITELLM_CONFIG_PATH.",
                    PROVIDER_PREFIX,
                )
            self._signature = None
            return

        try:
            signature = (str(path), path.stat().st_mtime)
        except OSError:
            return
        if signature == self._signature:
            return

        try:
            self._aliases = _read_aliases(path)
            self._signature = signature
            verbose_logger.debug(
                "chatgpt_role_fix: matched %d chatgpt aliases from %s",
                len(self._aliases),
                path,
            )
        except Exception as exc:  # a broken config must not stop the proxy
            verbose_logger.warning("chatgpt_role_fix: cannot read %s: %s", path, exc)

    def _is_chatgpt(self, model: str) -> bool:
        return model.startswith(PROVIDER_PREFIX) or model in self._aliases

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict[str, Any],
        call_type: str,
    ) -> dict[str, Any]:
        try:
            self._refresh_aliases()
        except Exception:  # never fail a request over the alias cache
            pass

        if not self._is_chatgpt(str(data.get("model", ""))):
            return data

        # The Anthropic Messages API holds the system prompt at the top
        # level. Move it into the messages list so the rename covers it.
        top_level_system = data.pop("system", None)

        messages = data.get("messages")
        if not isinstance(messages, list):
            messages = []

        rewritten: list[Any] = []
        if top_level_system:
            rewritten.append({"role": "developer", "content": top_level_system})

        for message in messages:
            if not isinstance(message, dict):
                rewritten.append(message)
                continue
            updated = dict(message)
            if updated.get("role") == "system":
                updated["role"] = "developer"
            rewritten.append(updated)

        data["messages"] = rewritten
        return data


chatgpt_system_role_fix = ChatGPTSystemRoleFix()
