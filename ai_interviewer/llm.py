"""The LLM behind the interviewer — any provider, named in one variable.

The same convention as the GRACE SDK's examples (`GRACE_LLM` there): the model
is `<provider>:<model>` in `INTERVIEWER_MODEL` — `openai:gpt-6-luna` (the
default), `anthropic:claude-sonnet-4-5`, `ollama_chat:llama3.1`, ... — and
called through LiteLLM, which speaks the chat format of the OpenAI API to
every provider. The provider names are LiteLLM's (`openai`, `anthropic`,
`gemini`, `ollama_chat`, `openrouter`, `azure`, ...; `<provider>:<model>` is
sent to it as `<provider>/<model>`). Credentials stay in the provider's own
variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ...; Ollama needs none).
`INTERVIEWER_BASE_URL` points at another server: a local one that speaks the
OpenAI API (vLLM, LM Studio, llama.cpp) is `openai:<model>` with that URL.

`LiteLLMChat` is the interviewer's `ChatModel` (see `interviewer.py`):
`stream` for a turn, `complete` for the written assessment. Nothing else in
this package knows which provider is behind it.

Notes for the interviewer ("the candidate has joined") are sent in the
`developer` role, OpenAI's instruction channel within a conversation; for a
provider without that role LiteLLM sends them as system messages, which
Anthropic's API then takes into the system prompt.
"""

import os
from collections.abc import Iterator, Sequence
from typing import Any

import litellm
from litellm import completion

from ai_interviewer.interviewer import Delta, Message, ToolCall

MODEL_VAR = "INTERVIEWER_MODEL"
BASE_URL_VAR = "INTERVIEWER_BASE_URL"
DEFAULT_MODEL = "openai:gpt-6-luna"

_EXAMPLES = "openai:gpt-6-luna, anthropic:claude-sonnet-4-5, ollama_chat:llama3.1"

# No "Give Feedback / Get Help" banner under every error; the error itself is kept.
litellm.suppress_debug_info = True


class LiteLLMChat:
    """A chat model of any provider, through LiteLLM.

    `model` is `<provider>:<model>`; `base_url` another server for that
    provider (None: the provider's own). Further keyword arguments go to every
    request (`temperature=0.2`, `max_tokens=...`).
    """

    def __init__(self, model: str, base_url: str | None = None, **options: Any) -> None:
        self._model = model
        self._litellm_model = _litellm_name(model)
        self._base_url = base_url or None
        self._options = options

    @classmethod
    def from_env(cls, **options: Any) -> "LiteLLMChat":
        """The model named by `INTERVIEWER_MODEL` (or the default), at the
        server named by `INTERVIEWER_BASE_URL` (or the provider's own)."""
        return cls(os.getenv(MODEL_VAR) or DEFAULT_MODEL, os.getenv(BASE_URL_VAR), **options)

    @property
    def model(self) -> str:
        return self._model

    def stream(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] = ()) -> Iterator[Delta]:
        """The reply as it is produced: its text, and the functions whose
        call begins, piece by piece. Closing the iterator stops the response."""
        chunks = completion(
            model=self._litellm_model,
            messages=list(messages),
            tools=list(tools) or None,
            stream=True,
            api_base=self._base_url,
            **self._options,
        )
        try:
            for chunk in chunks:
                for choice in chunk.choices:
                    delta = choice.delta
                    # A call arrives in pieces too: the first names the
                    # function, the rest carry its arguments.
                    calls = tuple(
                        ToolCall(call.function.name, call.id or "")
                        for call in delta.tool_calls or ()
                        if call.function is not None and call.function.name
                    )
                    if delta.content or calls:
                        yield Delta(delta.content or "", calls)
        finally:
            close = getattr(chunks, "close", None)
            if callable(close):
                close()

    def complete(self, messages: Sequence[Message]) -> str:
        """The whole reply, as text."""
        response = completion(
            model=self._litellm_model, messages=list(messages), api_base=self._base_url, **self._options
        )
        content = response.choices[0].message.content
        return (content or "").strip()


def _litellm_name(spec: str) -> str:
    """`<provider>:<model>` as LiteLLM names it: `<provider>/<model>`."""
    provider, sep, model = spec.partition(":")
    if not sep or not provider or not model:
        raise ValueError(f"the LLM {spec!r} must be named '<provider>:<model>' (e.g. {_EXAMPLES}); see .env.example")
    return f"{provider}/{model}"
