"""
Custom litellm provider for the Cline API (https://api.cline.bot/api/v1).

Cline wraps successful chat completions in a non-standard envelope
({"data": {...}, "success": true}) instead of returning the OpenAI
completion object at the top level. litellm's openai-compatible client
does not know to unwrap this, so every call fails with
"provider returned a response with no 'choices'" even though the
underlying request succeeded. Error responses are NOT wrapped
({"error": {...}} at the top level), so those already parse correctly.

This handler makes the request directly and unwraps the envelope
before handing the response back to litellm.
"""

from typing import Any

import httpx

from litellm.llms.custom_llm import CustomLLM, CustomLLMError
from litellm.utils import ModelResponse

DEFAULT_API_BASE = "https://api.cline.bot/api/v1"


def _build_payload(model: str, messages: list, optional_params: dict) -> dict:
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
    for key, value in optional_params.items():
        if value is not None and key != "stream":
            payload[key] = value
    return payload


def _unwrap(body: dict) -> dict:
    if isinstance(body, dict) and "data" in body and "choices" not in body:
        return body["data"]
    return body


def _raise_for_status(response: httpx.Response) -> None:
    if response.status_code >= 400:
        raise CustomLLMError(status_code=response.status_code, message=response.text)


class ClineLLM(CustomLLM):
    def completion(
        self,
        model: str,
        messages: list,
        api_base: str,
        custom_prompt_dict: dict,
        model_response: ModelResponse,
        print_verbose,
        encoding,
        api_key,
        logging_obj,
        optional_params: dict,
        acompletion=None,
        litellm_params=None,
        logger_fn=None,
        headers=None,
        timeout=None,
        client=None,
    ):
        base = (api_base or DEFAULT_API_BASE).rstrip("/")
        payload = _build_payload(model, messages, optional_params)
        response = httpx.post(
            f"{base}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                **(headers or {}),
            },
            json=payload,
            timeout=timeout or 60,
        )
        _raise_for_status(response)
        data = _unwrap(response.json())
        return ModelResponse(**data)

    async def acompletion(
        self,
        model: str,
        messages: list,
        api_base: str,
        custom_prompt_dict: dict,
        model_response: ModelResponse,
        print_verbose,
        encoding,
        api_key,
        logging_obj,
        optional_params: dict,
        acompletion=None,
        litellm_params=None,
        logger_fn=None,
        headers=None,
        timeout=None,
        client=None,
    ):
        base = (api_base or DEFAULT_API_BASE).rstrip("/")
        payload = _build_payload(model, messages, optional_params)
        async with httpx.AsyncClient() as async_client:
            response = await async_client.post(
                f"{base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    **(headers or {}),
                },
                json=payload,
                timeout=timeout or 60,
            )
        _raise_for_status(response)
        data = _unwrap(response.json())
        return ModelResponse(**data)


cline_llm = ClineLLM()
