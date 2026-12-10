"""Ready-to-use LLM clients for notebooks and scripts.

Without these classes every notebook started with the same boilerplate::

    import os
    from openai import OpenAI

    openai_client = OpenAI(
        base_url="https://api.orcarouter.ai/v1",
        api_key=os.environ["ORCAROUTER_API_KEY"],
    )

The clients fill in the provider endpoint, read the API key from the matching
environment variable and load the project ``.env`` when needed::

    from llm_app_practise import OpenRouterClient, OrcaRouterClient

    orca = OrcaRouterClient()
    openrouter = OpenRouterClient(model="nvidia/nemotron-3-ultra-550b-a55b:free")

    messages = [{"role": "user", "content": "Hello"}]

    print(orca.ask(messages))
    print(openrouter.ask(messages))

Both subclass :class:`openai.OpenAI`, so ``responses.create`` and
``chat.completions.create`` work exactly as before.

Tool use goes through the same ``ask`` call — pass the tool definitions
to ``tools`` and they are added to the request::

    response = orca.create_response(messages, tools=[search_tool])
    calls = [i for i in response.output if i.type == "function_call"]
    # run the tools, append ``function_call_output`` messages, then:
    print(orca.ask(messages, tools=[search_tool]))
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_BASE_URL = "https://api.orcarouter.ai/v1"
DEFAULT_MODEL = "z-ai/glm-5.3-flash-free"
API_KEY_ENV = "ORCAROUTER_API_KEY"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"


def find_env_file(start: Path | None = None) -> Path | None:
    """Return the nearest ``.env`` file at or above ``start`` (default: cwd)."""
    directory = (start or Path.cwd()).resolve()

    for candidate_dir in (directory, *directory.parents):
        candidate = candidate_dir / ".env"
        if candidate.is_file():
            return candidate

    return None


def load_env_file() -> Path | None:
    """Load ``.env`` without overriding variables that are already set.

    The search starts at the working directory (the notebook folder) and
    falls back to this package, which resolves to the project root for the
    usual ``src/`` layout.
    """
    env_file = find_env_file(Path.cwd()) or find_env_file(
        Path(__file__).resolve().parent
    )

    if env_file is not None:
        load_dotenv(env_file, override=False)

    return env_file


class LLMClient(OpenAI):
    """OpenAI-compatible client with a provider preset and .env key loading.

    Subclass it to point at another OpenAI-compatible provider, or pass
    ``base_url`` and ``api_key`` explicitly.
    """

    base_url_default: str = DEFAULT_BASE_URL
    api_key_env: str = API_KEY_ENV
    model_default: str | None = DEFAULT_MODEL

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> None:
        key = api_key or self._api_key_from_env()

        if not key:
            raise RuntimeError(
                f"{self.api_key_env} is not set. Add it to the .env file at "
                "the project root, or set it in the environment before "
                "starting the notebook kernel."
            )

        super().__init__(
            base_url=base_url or self.base_url_default,
            api_key=key,
            **kwargs,
        )

        # Used by :meth:`ask`; ``responses.create`` still takes its own model.
        self.default_model = model or self.model_default

    def _api_key_from_env(self) -> str | None:
        if key := os.environ.get(self.api_key_env, "").strip():
            return key

        env_file = load_env_file()
        key = os.environ.get(self.api_key_env, "").strip()

        # A blank exported value would block .env with override=False.
        if not key and env_file is not None:
            load_dotenv(env_file, override=True)
            key = os.environ.get(self.api_key_env, "").strip()

        return key or None

    def create_response(
        self,
        prompt: str | list[dict[str, Any]],
        model: str | None = None,
        instructions: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run ``responses.create`` and return the raw response object.

        Use this instead of :meth:`ask` when you pass ``tools``: the model may
        answer with a ``function_call`` item instead of text, so you need
        ``response.output`` to see what it asked for::

            response = orca.create_response(messages, tools=[search_tool])
            for item in response.output:
                if item.type == "function_call":
                    print(item.name, item.arguments, item.call_id)

        ``tools`` is a list of Responses API tool definitions, e.g. function
        tools (``{"type": "function", "name": ..., "parameters": {...}}``) or
        built-ins (``{"type": "web_search"}``). ``tool_choice`` defaults to the
        API's ``"auto"`` when omitted. Extra keyword arguments are forwarded to
        ``responses.create``.
        """
        resolved_model = model or self.default_model

        if not resolved_model:
            raise ValueError(
                f"No model given for {type(self).__name__}. Pass model=... "
                "to create_response() or create the client with model=..."
            )

        request: dict[str, Any] = {
            "model": resolved_model,
            "input": prompt,
        }

        if instructions:
            request["instructions"] = instructions

        if tools:
            request["tools"] = tools

        if tool_choice:
            request["tool_choice"] = tool_choice

        request.update(kwargs)

        return self.responses.create(**request)

    def ask(
        self,
        prompt: str | list[dict[str, Any]],
        model: str | None = None,
        instructions: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """Send a prompt or a messages list and return the answer text.

        ``prompt`` can be a plain string or the usual list of role/content
        dictionaries. The answer text comes from ``response.output_text``,
        which already skips reasoning items that reasoning models put first.

        ``tools`` and ``tool_choice`` are forwarded as-is. When the model
        decides to call a tool, there is no text yet and this returns ``""``;
        use :meth:`create_response` for that first turn, run the tools, then
        call ``ask`` again with the ``function_call_output`` messages.
        """
        response = self.create_response(
            prompt,
            model=model,
            instructions=instructions,
            tools=tools,
            tool_choice=tool_choice,
            **kwargs,
        )
        return response.output_text


class OrcaRouterClient(LLMClient):
    """Client pointed at OrcaRouter, key from ``ORCAROUTER_API_KEY``."""

    base_url_default = DEFAULT_BASE_URL
    api_key_env = API_KEY_ENV
    model_default = DEFAULT_MODEL


class OpenRouterClient(LLMClient):
    """Client pointed at OpenRouter, key from ``OPENROUTER_API_KEY``."""

    base_url_default = OPENROUTER_BASE_URL
    api_key_env = OPENROUTER_API_KEY_ENV
    model_default = OPENROUTER_DEFAULT_MODEL
