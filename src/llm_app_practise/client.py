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
    openrouter = OpenRouterClient()   # default model: nvidia/nemotron-3.5-super-vl:free

    messages = [{"role": "user", "content": "Hello"}]

    print(orca.ask(messages))
    print(openrouter.ask(messages))

Both subclass :class:`openai.OpenAI`, so ``responses.create`` and
``chat.completions.create`` work exactly as before.

``ask``, ``create_response`` and ``parse_response`` (structured output) also
survive a flaky provider: transient errors (503, 429, dropped connections) are
retried after the ``Retry-After`` delay, then the next entry of
``fallback_models`` is tried. ``responses.create`` and ``responses.parse``
called directly keep the plain SDK behaviour.

Tool use goes through the same ``ask`` call — pass the tool definitions
to ``tools`` and they are added to the request::

    response = orca.create_response(messages, tools=[search_tool])
    calls = [i for i in response.output if i.type == "function_call"]
    # run the tools, append ``function_call_output`` messages, then:
    print(orca.ask(messages, tools=[search_tool]))
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
API_KEY_ENV = "OPENROUTER_API_KEY"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Free models only, so nothing is ever billed. Each ":free" model runs on
# one or two volunteer providers with no failover, so a 503 "Provider
# returned error" still happens now and then; the fallbacks cover it.
# Checked on 2026-12-15: all three are up and support structured output
# (``parse_response``). z-ai/glm-5.3:free is last: it was up ~40% that day.
# For fewer failures, use the paid "z-ai/glm-5.3" (pass model=...).
OPENROUTER_DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
OPENROUTER_FALLBACK_MODELS: tuple[str, ...] = (
    "meta/muse-ember-1.1:free",
    "z-ai/glm-5.3:free",
)
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"

# Transient upstream failures worth retrying or handing to the next model.
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})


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


def is_retryable(exc: Exception) -> bool:
    """True for upstream hiccups (5xx, rate limits, dropped connections)."""
    if isinstance(exc, RateLimitError):
        return True

    if isinstance(exc, APIStatusError):
        return exc.status_code in RETRYABLE_STATUS

    return isinstance(exc, APIConnectionError)


def retry_after(exc: Exception, default: float = 1.0) -> float:
    """Seconds the provider asked us to wait, from ``Retry-After`` if sent."""
    response = getattr(exc, "response", None)

    if response is not None:
        try:
            return max(float(response.headers.get("retry-after", default)), 0.1)
        except (TypeError, ValueError):
            pass

    return default


class LLMClient(OpenAI):
    """OpenAI-compatible client with a provider preset and .env key loading.

    Subclass it to point at another OpenAI-compatible provider, or pass
    ``base_url`` and ``api_key`` explicitly.

    :meth:`ask`, :meth:`create_response` and :meth:`parse_response` retry
    transient upstream errors
    (503, 429, dropped connections) on the same model, then move on to
    ``model_default`` and ``fallback_models``. The reply does not say which
    model answered; read ``response.model``. Pass ``fallback_models=[]`` to
    turn the fallbacks off.
    """

    base_url_default: str = DEFAULT_BASE_URL
    api_key_env: str = API_KEY_ENV
    model_default: str | None = DEFAULT_MODEL
    fallback_models: tuple[str, ...] = ()
    max_attempts: int = 3
    retry_backoff: float = 1.5

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        fallback_models: tuple[str, ...] | list[str] | None = None,
        max_attempts: int | None = None,
        retry_backoff: float | None = None,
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

        if fallback_models is not None:
            self.fallback_models = tuple(fallback_models)

        if max_attempts is not None:
            self.max_attempts = max(1, max_attempts)

        if retry_backoff is not None:
            self.retry_backoff = retry_backoff

    def _model_chain(self, model: str, tools: Any) -> list[str]:
        """Models to try, in order, starting with the requested one."""
        chain = [model]

        for candidate in (self.model_default, *self.fallback_models):
            if not candidate or candidate in chain:
                continue

            # Built-in tools (web_search, ...) are server-side and only run
            # with the model the caller picked, so do not swap under them.
            if tools and any(
                (t.get("type") or "function") != "function" for t in tools
            ):
                break

            chain.append(candidate)

        return chain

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
        request: dict[str, Any] = {
            "model": self._resolve_model(model),
            "input": prompt,
        }

        if instructions:
            request["instructions"] = instructions

        if tools:
            request["tools"] = tools

        if tool_choice:
            request["tool_choice"] = tool_choice

        request.update(kwargs)

        return self._call_with_fallback(self.responses.create, request, tools)

    def parse_response(
        self,
        prompt: str | list[dict[str, Any]],
        text_format: type[Any],
        model: str | None = None,
        instructions: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run ``responses.parse`` (structured output) with retries and fallbacks.

        Same retry/fallback behaviour as :meth:`create_response`; the parsed
        object is on ``response.output_parsed``::

            response = client.parse_response(messages, Questions)
            print(response.output_parsed.questions)

        Extra keyword arguments are forwarded to ``responses.parse``.
        """
        request: dict[str, Any] = {
            "model": self._resolve_model(model),
            "input": prompt,
            "text_format": text_format,
        }

        if instructions:
            request["instructions"] = instructions

        request.update(kwargs)

        return self._call_with_fallback(
            self.responses.parse, request, kwargs.get("tools")
        )

    def _resolve_model(self, model: str | None) -> str:
        resolved_model = model or self.default_model

        if not resolved_model:
            raise ValueError(
                f"No model given for {type(self).__name__}. Pass model=... "
                "to the call or create the client with model=..."
            )

        return resolved_model

    def _call_with_fallback(
        self, call: Any, request: dict[str, Any], tools: Any
    ) -> Any:
        """Run ``call(**request)``, retrying transient errors, then falling
        back through :meth:`_model_chain`."""
        models = self._model_chain(request["model"], tools)

        for index, candidate in enumerate(models):
            request["model"] = candidate

            for attempt in range(1, self.max_attempts + 1):
                try:
                    return call(**request)
                except Exception as exc:
                    if not is_retryable(exc):
                        raise

                    last = index == len(models) - 1
                    last_try = attempt == self.max_attempts

                    if last and last_try:
                        raise

                    # Retry the same model (the provider sent Retry-After, so
                    # it is congestion, not a bad model), then move on.
                    time.sleep(retry_after(exc, self.retry_backoff * attempt))

                    if last_try and not last:
                        print(
                            f"{candidate} is unavailable ({type(exc).__name__}: "
                            f"{str(exc).splitlines()[0]}); falling back to "
                            f"{models[index + 1]}",
                            file=sys.stderr,
                        )
                        break

        raise RuntimeError("unreachable")  # pragma: no cover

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
    fallback_models = OPENROUTER_FALLBACK_MODELS
