"""Throwaway diagnostic: reproduce the 503 and try fallback models."""

import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

messages = [{"role": "user", "content": "Say hello in five words."}]

models = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "z-ai/glm-5.3:free",
    "nvidia/nemotron-3.5-lightning:free",
]

for model in models:
    print("=" * 70)
    print("MODEL:", model)
    try:
        r = client.responses.create(model=model, input=messages)
        print("OK ->", r.output_text[:200].replace("\n", " "))
    except Exception as exc:  # noqa: BLE001
        print("FAILED:", type(exc).__name__, exc)
        body = getattr(exc, "body", None)
        if body:
            print("BODY:", json.dumps(body, indent=2)[:2000])
        resp = getattr(exc, "response", None)
        if resp is not None:
            print("HTTP:", resp.status_code)
            print("GEN-ERR:", resp.headers.get("x-generation-id"))
    sys.stdout.flush()
