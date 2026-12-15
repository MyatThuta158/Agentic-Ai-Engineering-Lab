"""Quick live check of the OpenRouter client, outside Jupyter.

Run from the project root:

    uv run python check_openrouter.py

It uses the current client.py and the key in .env, so a pass here means the
code, key and model are fine; if the notebook still fails, restart its kernel.
"""

import sys

from pydantic import BaseModel

import llm_app_practise.client as llm_client_module
from llm_app_practise import OpenRouterClient
from llm_app_practise.evaluation import llm_structured


class Questions(BaseModel):
    questions: list[str]


def main() -> int:
    client = OpenRouterClient()

    print("client.py     :", llm_client_module.__file__)
    print("default model :", client.default_model)
    print("fallbacks     :", client.fallback_models)
    print()

    messages = [{"role": "user", "content": "Say hello in five words."}]

    try:
        response = client.create_response(messages)
        print(f"ask           : OK ({response.model}) -> {response.output_text!r}")

        result, _ = llm_structured(
            client,
            "Write 2 short questions a student might ask about this FAQ record.",
            '{"question": "Can I still join?", "answer": "Yes, as a self-paced learner."}',
            Questions,
        )
        print("structured    : OK ->", result.questions)
    except Exception as exc:  # noqa: BLE001 - report any failure plainly
        print("FAILED        :", type(exc).__name__, "-", str(exc).splitlines()[0])
        body = getattr(exc, "body", None)
        if body:
            print("details       :", body)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
