"""Helpers shared by the LLM app practice notebooks.

``OrcaRouterClient`` and ``OpenRouterClient`` are pre-configured
:class:`openai.OpenAI` clients, so a notebook only needs::

    from llm_app_practise import OpenRouterClient

    client = OpenRouterClient()   # default model: nvidia/nemotron-3.5-super-vl:free
"""

from .client import (
    API_KEY_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    LLMClient,
    OPENROUTER_API_KEY_ENV,
    OPENROUTER_BASE_URL,
    OPENROUTER_DEFAULT_MODEL,
    OpenRouterClient,
    OrcaRouterClient,
    load_env_file,
)


def main() -> None:
    print("Hello from llm-app-practise!")


__all__ = [
    "API_KEY_ENV",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "LLMClient",
    "OPENROUTER_API_KEY_ENV",
    "OPENROUTER_BASE_URL",
    "OPENROUTER_DEFAULT_MODEL",
    "OpenRouterClient",
    "OrcaRouterClient",
    "load_env_file",
    "main",
]
