"""Tests for the Cline response handler.

These tests call `unwrap_or_raise` directly with the frozen fixture
bodies. No network call runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "providers"))

from cline_provider import unwrap_or_raise, unwrap_text_or_raise  # noqa: E402
from litellm.llms.custom_llm import CustomLLMError  # noqa: E402

# The audit saw this page from Cloudflare in front of the provider.
HTML_GATEWAY_PAGE = "<html><head><title>502 Bad Gateway</title></head></html>"


def test_wrapped_success_unwraps_and_returns_assistant_content(load_fixture):
    fixture = load_fixture("classify/cline-envelope.json")

    result = unwrap_or_raise(fixture["http_status"], fixture["body"])

    assert result["choices"][0]["message"]["content"] == (
        "Hello! How can I help you today?"
    )


def test_string_error_body_raises_a_readable_message(load_fixture):
    fixture = load_fixture("classify/cline-string-error.json")

    with pytest.raises(CustomLLMError) as excinfo:
        unwrap_or_raise(fixture["http_status"], fixture["body"])

    assert excinfo.value.status_code == fixture["http_status"]
    assert "invalid model format" in excinfo.value.message


def test_string_error_body_raises_even_under_http_200():
    body = {"error": "invalid model format", "success": False}

    with pytest.raises(CustomLLMError) as excinfo:
        unwrap_or_raise(200, body)

    assert excinfo.value.status_code == 502
    assert "invalid model format" in excinfo.value.message


def test_false_success_flag_raises_even_under_http_200():
    body = {"success": False}

    with pytest.raises(CustomLLMError) as excinfo:
        unwrap_or_raise(200, body)

    assert excinfo.value.status_code == 502


def test_false_success_flag_raises_under_a_reported_error_status():
    body = {"success": False}

    with pytest.raises(CustomLLMError) as excinfo:
        unwrap_or_raise(400, body)

    assert excinfo.value.status_code == 400


def test_object_error_value_uses_its_message_field():
    body = {"error": {"message": "model not found", "type": "invalid_request"}}

    with pytest.raises(CustomLLMError) as excinfo:
        unwrap_or_raise(404, body)

    assert excinfo.value.message == "model not found"


def test_object_error_value_without_message_does_not_crash():
    body = {"error": {"type": "invalid_request"}}

    with pytest.raises(CustomLLMError) as excinfo:
        unwrap_or_raise(400, body)

    assert "invalid_request" in excinfo.value.message


def test_an_html_gateway_page_at_a_5xx_status_raises_a_provider_error():
    """A failure body that is not JSON raises a provider error, not a parse error."""
    with pytest.raises(CustomLLMError) as excinfo:
        unwrap_text_or_raise(502, HTML_GATEWAY_PAGE)

    assert excinfo.value.status_code == 502
    assert "502 Bad Gateway" in excinfo.value.message


def test_an_html_page_at_http_200_raises_a_provider_error():
    """A non-JSON body under HTTP 200 raises a provider error reported as 502."""
    with pytest.raises(CustomLLMError) as excinfo:
        unwrap_text_or_raise(200, HTML_GATEWAY_PAGE)

    assert excinfo.value.status_code == 502
    assert "502 Bad Gateway" in excinfo.value.message


def test_a_wrapped_success_read_from_raw_text_still_unwraps(load_fixture):
    """The raw-text entry point unwraps the same envelope the handler receives."""
    fixture = load_fixture("classify/cline-envelope.json")

    result = unwrap_text_or_raise(fixture["http_status"], json.dumps(fixture["body"]))

    assert result["choices"][0]["message"]["content"] == (
        "Hello! How can I help you today?"
    )


@pytest.mark.parametrize(
    "body",
    [None, "plain text", [1, 2, 3], 7],
    ids=["null_body", "json_string_body", "json_array_body", "json_number_body"],
)
def test_a_body_that_is_not_an_object_raises_instead_of_reaching_model_response(body):
    """A body that is not an object cannot build a ModelResponse, so it raises."""
    with pytest.raises(CustomLLMError) as excinfo:
        unwrap_or_raise(200, body)

    assert excinfo.value.status_code == 502


def test_a_success_body_with_no_choices_raises_instead_of_an_empty_response():
    """A success body carrying no `choices` raises rather than build an empty response."""
    with pytest.raises(CustomLLMError) as excinfo:
        unwrap_or_raise(200, {"data": {"id": "gen-1"}, "success": True})

    assert "no 'choices'" in excinfo.value.message
