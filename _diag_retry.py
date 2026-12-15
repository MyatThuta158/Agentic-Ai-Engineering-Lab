"""Throwaway diagnostic: exercise the retry/fallback path with fake failures."""

import os

import httpx
from dotenv import load_dotenv
from openai import InternalServerError, NotFoundError, RateLimitError
from pydantic import BaseModel

from llm_app_practise import OpenRouterClient
from llm_app_practise.evaluation.evaluation_utils import llm_structured

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

MESSAGES = [{"role": "user", "content": "Say hello in five words."}]


class Questions(BaseModel):
    questions: list[str]


def fake_status(exc_type, status, retry_after="0"):
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/responses")
    response = httpx.Response(
        status,
        request=request,
        headers={"retry-after": retry_after},
        json={"message": "Provider returned error", "code": status},
    )
    return exc_type(f"Error code: {status}", response=response, body={})


def make_patched(client, failing, exc):
    original = client.responses.create
    calls = []

    def patched(*args, **kwargs):
        model = kwargs.get("model")
        calls.append(model)
        if model in failing:
            raise exc()
        return original(*args, **kwargs)

    client.responses.create = patched
    return calls


# 1) Default model 503s -> retried, then the first fallback answers.
client = OpenRouterClient()
calls = make_patched(client, {"z-ai/glm-5.3:free"}, lambda: fake_status(InternalServerError, 503))
answer = client.ask(prompt=MESSAGES)
print("[ask 503 -> fallback] calls:", calls)
print("[ask 503 -> fallback] answer:", repr(answer[:100]))

# 2) Two models rate-limited / 503 -> structured output still parses.
client2 = OpenRouterClient()
calls2 = make_patched(
    client2,
    {"z-ai/glm-5.3:free", "nvidia/nemotron-3.5-lightning:free"},
    lambda: fake_status(RateLimitError, 429),
)
result, usage = llm_structured(
    client2,
    "Formulate questions a student might ask about installing Ollama.",
    '{"question": "Ollama: How to install Ollama?", "answer": "Download from ollama.com and run ollama run llama3."}',
    Questions,
)
print("[structured] calls:", calls2)
print("[structured] questions:", result.questions)

# 3) Non-retryable error (400) must surface immediately, no fallback.
client3 = OpenRouterClient()
calls3 = make_patched(client3, {"z-ai/glm-5.3:free"}, lambda: fake_status(NotFoundError, 400))
try:
    client3.ask(prompt=MESSAGES)
except Exception as exc:  # noqa: BLE001
    print("[400] raised:", type(exc).__name__, "calls:", calls3)
