"""Throwaway diagnostic: which free chat models answer structured output now."""

import os

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

INSTRUCTIONS = (
    "You emulate a student who's taking our course. Formulate 5 questions this "
    "student might ask based on a FAQ record. The output should resemble how "
    "people ask questions on the internet."
)


class Questions(BaseModel):
    questions: list[str]


user_prompt = (
    '{"id": "1d0b969028", "course": "llm-zoomcamp", "section": "Module 1: RAG", '
    '"question": "Ollama: How to install Ollama?", "answer": "First, install '
    'Ollama by visiting https://ollama.com/download and choosing your operating '
    'system. Then open a terminal and type ollama run llama3."}'
)

candidates = [
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "z-ai/glm-5.3:free",
    "z-ai/glm-5.3-flash",
]

messages = [
    {"role": "developer", "content": INSTRUCTIONS},
    {"role": "user", "content": user_prompt},
]

for model in candidates:
    print("=" * 70)
    print("MODEL:", model, flush=True)
    try:
        r = client.responses.parse(
            model=model, input=messages, text_format=Questions
        )
        print("PARSED:", r.output_parsed, flush=True)
        print("USAGE:", r.usage.input_tokens, r.usage.output_tokens, flush=True)
    except Exception as exc:  # noqa: BLE001
        print("FAILED:", type(exc).__name__, str(exc)[:300], flush=True)
