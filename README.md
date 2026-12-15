# LLM_App_Practise

## Notebook starter

New notebooks used to repeat the client boilerplate:

```python
import os
from openai import OpenAI

openai_client = OpenAI(
    base_url="https://api.orcarouter.ai/v1",
    api_key=os.environ["ORCAROUTER_API_KEY"],
)
```

`llm_app_practise` ships pre-configured clients that fill in the endpoint,
read the matching API key and load the project `.env` for you.

### OrcaRouter (default model: `z-ai/glm-5.3-flash-free`)

```python
from llm_app_practise import OrcaRouterClient

client = OrcaRouterClient()
```

Key: `ORCAROUTER_API_KEY` in `.env`.

### OpenRouter

Add the OpenRouter key to `.env` at the project root:

```
OPENROUTER_API_KEY=sk-or-v1-...
```

Then:

```python
from llm_app_practise import OpenRouterClient

client = OpenRouterClient()   # defaults to z-ai/glm-5.3:free
```

OpenRouter model IDs are namespaced
(`nvidia/nemotron-3.5-lightning:free`); OrcaRouter accepts short names
(`gpt-5.4-mini`). The `:free` suffix selects the free variant. OpenRouter
also offers the same Responses API, so the call style does not change.

### Handling 503 / 429 "Provider returned error"

Free OpenRouter (and OrcaRouter) endpoints share an upstream pool, so a call
can fail with `InternalServerError: Error code: 503 - Provider returned error`
(e.g. `no JetStream ack within 5000 ms`) or `429` even when the model exists.
`ask()` and `create_response()` retry transient errors on the same model
after the provider's `Retry-After` delay, then try the next entry of
`fallback_models`, so a single congested model no longer fails the cell:

```python
client = OpenRouterClient()                     # z-ai/glm-5.3:free
client.ask(messages)                            # retries, then falls back

# or pick your own order, disable fallbacks, etc.
client = OpenRouterClient(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    fallback_models=["z-ai/glm-5.3:free", "nvidia/nemotron-3.5-lightning:free"],
    max_attempts=3,
)
```

`response.model` shows which model finally answered. Bigger
`max_retries` on the constructor, or `openai_client.with_options(max_retries=...)`
for raw `client.responses.create(...)` calls, also helps.

### Responses API style (both clients)

```python
messages = [
    {"role": "user", "content": "I just discovered the course. Can I join it?"}
]

response = client.responses.create(
    model="nvidia/nemotron-3.5-lightning:free",
    input=messages,
)
response.output_text
```

`client.ask(messages)` calls the same endpoint and returns
`response.output_text` directly, using the model the client was created with.

Select the project `.venv` interpreter as the notebook kernel and
`import llm_app_practise` resolves to the editable install.
