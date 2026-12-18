"""Keyless tests for the LLM behind the interviewer. No provider is called:
LiteLLM's `completion` is replaced by a scripted one that answers with
LiteLLM's own response types, so what `LiteLLMChat` makes of them is what is
tested — and what it asks for.

Run:  pytest ai_interviewer/tests
"""

from collections.abc import Iterator
from typing import Any

import pytest
from litellm.types.utils import ModelResponse, ModelResponseStream

from ai_interviewer import llm as llm_module
from ai_interviewer.interviewer import (
    END_INTERVIEW,
    END_INTERVIEW_TOOL,
    Delta,
    ToolCall,
)
from ai_interviewer.llm import BASE_URL_VAR, DEFAULT_MODEL, MODEL_VAR, LiteLLMChat

MESSAGES = [{"role": "user", "content": "Hello?"}]


def _chunk(text: str | None = None, tool_calls: list[dict[str, Any]] | None = None) -> ModelResponseStream:
    delta: dict[str, Any] = {"role": "assistant", "content": text}
    if tool_calls:
        delta["tool_calls"] = tool_calls
    return ModelResponseStream(choices=[{"index": 0, "delta": delta, "finish_reason": None}])


def _completion(text: str) -> ModelResponse:
    return ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]
    )


class ScriptedCompletion:
    """Stands in for `litellm.completion`: records each request, answers
    with the next scripted response (streamed when asked to)."""

    def __init__(self, *responses: Any) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.streams_closed = 0

    def __call__(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        response = self._responses.pop(0)
        return self._stream(response) if kwargs.get("stream") else response

    def _stream(self, chunks: list[ModelResponseStream]) -> Iterator[ModelResponseStream]:
        try:
            yield from chunks
        finally:
            self.streams_closed += 1


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> ScriptedCompletion:
    completion = ScriptedCompletion()
    monkeypatch.setattr(llm_module, "completion", completion)
    return completion


def test_the_model_is_named_provider_colon_model_and_sent_as_litellm_names_it() -> None:
    llm = LiteLLMChat("anthropic:claude-sonnet-4-5")

    assert llm.model == "anthropic:claude-sonnet-4-5"
    assert llm._litellm_model == "anthropic/claude-sonnet-4-5"
    # A provider's own path stays as it is.
    assert (
        LiteLLMChat("openrouter:anthropic/claude-sonnet-4-5")._litellm_model == "openrouter/anthropic/claude-sonnet-4-5"
    )

    with pytest.raises(ValueError, match="<provider>:<model>"):
        LiteLLMChat("gpt-4o")
    with pytest.raises(ValueError, match="<provider>:<model>"):
        LiteLLMChat("openai:")


def test_from_env_reads_the_variables_or_takes_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MODEL_VAR, raising=False)
    monkeypatch.delenv(BASE_URL_VAR, raising=False)
    assert LiteLLMChat.from_env().model == DEFAULT_MODEL
    assert LiteLLMChat.from_env()._base_url is None

    monkeypatch.setenv(MODEL_VAR, "ollama_chat:llama3.1")
    monkeypatch.setenv(BASE_URL_VAR, "http://localhost:11434")
    assert LiteLLMChat.from_env().model == "ollama_chat:llama3.1"
    assert LiteLLMChat.from_env()._base_url == "http://localhost:11434"

    monkeypatch.setenv(BASE_URL_VAR, "")  # an empty line in .env
    assert LiteLLMChat.from_env()._base_url is None


def test_stream_yields_the_text_and_the_calls_that_begin(scripted: ScriptedCompletion) -> None:
    scripted._responses.append(
        [
            _chunk("Thank "),
            _chunk("you."),
            _chunk(
                None,
                [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": END_INTERVIEW, "arguments": ""},
                    }
                ],
            ),
            _chunk(None, [{"index": 0, "function": {"arguments": "{}"}}]),  # the call's arguments
            _chunk(None),  # nothing at all
        ]
    )

    llm = LiteLLMChat("openai:gpt-6-luna", "http://localhost:8000/v1")
    deltas = list(llm.stream(MESSAGES, [END_INTERVIEW_TOOL]))

    assert deltas == [Delta("Thank "), Delta("you."), Delta("", (ToolCall(END_INTERVIEW, "call_1"),))]
    assert scripted.requests == [
        {
            "model": "openai/gpt-6-luna",
            "messages": MESSAGES,
            "tools": [END_INTERVIEW_TOOL],
            "stream": True,
            "api_base": "http://localhost:8000/v1",
        }
    ]
    assert scripted.streams_closed == 1


def test_closing_the_stream_closes_the_response(scripted: ScriptedCompletion) -> None:
    scripted._responses.append([_chunk("One. "), _chunk("Two. "), _chunk("Three.")])
    stream = LiteLLMChat("openai:gpt-6-luna").stream(MESSAGES)
    assert next(stream) == Delta("One. ")

    stream.close()

    assert scripted.streams_closed == 1
    assert scripted.requests[0]["tools"] is None  # no tools: none are sent


def test_options_go_with_every_request(scripted: ScriptedCompletion) -> None:
    scripted._responses.extend([[_chunk("Hi.")], _completion("Fine.")])
    llm = LiteLLMChat("anthropic:claude-sonnet-4-5", temperature=0.2)

    list(llm.stream(MESSAGES))
    llm.complete(MESSAGES)

    assert all(request["temperature"] == 0.2 for request in scripted.requests)
    assert all(request["api_base"] is None for request in scripted.requests)


def test_complete_returns_the_whole_reply_as_text(scripted: ScriptedCompletion) -> None:
    scripted._responses.append(_completion("  The candidate did well.\n"))

    assert LiteLLMChat("openai:gpt-6-luna").complete(MESSAGES) == "The candidate did well."
    assert "stream" not in scripted.requests[0] and "tools" not in scripted.requests[0]
