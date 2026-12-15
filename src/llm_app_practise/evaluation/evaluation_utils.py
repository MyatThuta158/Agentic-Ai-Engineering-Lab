import time

from tqdm.auto import tqdm

try:
    # Project-internal RAG base (same search/llm contract as the course's
    # rag_helper.RAGBase), used when this package is imported as a module.
    from ..basic_rag.rag import RAGBase
except ImportError:
    # Fallback for standalone use (e.g. notebook in this folder): the course
    # file sits next to this module.
    from rag_helper import RAGBase


def calc_price(usage):
    input_price_per_million = 0.75
    output_price_per_million = 4.50

    input_cost = (usage.input_tokens / 1_000_000) * input_price_per_million
    output_cost = (usage.output_tokens / 1_000_000) * output_price_per_million
    total_cost = input_cost + output_cost

    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total_cost,
    }


def calc_total_price(usages):
    total_cost = 0.0

    for usage in usages:
        cost = calc_price(usage)
        total_cost = total_cost + cost["total_cost"]

    return total_cost


def resolve_model(client, model=None):
    """Pick the model to use, preferring an explicit one.

    * ``model`` when given (e.g. ``"nvidia/nemotron-3-ultra-550b-a55b:free"``)
    * else the client's own ``default_model`` (``OpenRouterClient`` ->
      ``OPENROUTER_DEFAULT_MODEL``, ``OrcaRouterClient`` -> ``DEFAULT_MODEL``)
    * else the project-wide fallback from :mod:`llm_app_practise.client`

    This keeps the provider and the model in sync: an ``OpenRouterClient``
    never gets sent an OrcaRouter model ID.
    """
    resolved = model or getattr(client, "default_model", None)

    if resolved:
        return resolved

    try:
        from ..client import DEFAULT_MODEL
    except ImportError:  # pragma: no cover - standalone notebook use
        from llm_app_practise.client import DEFAULT_MODEL  # noqa: PLC0415

    return DEFAULT_MODEL


def llm_structured(client, instructions, user_prompt, output_type, model=None):
    messages = [
        {"role": "developer", "content": instructions},
        {"role": "user", "content": user_prompt}
    ]

    response = client.responses.parse(
        model=resolve_model(client, model),
        input=messages,
        text_format=output_type
    )

    return response.output_parsed, response.usage


def llm_structured_retry(
    client,
    instructions,
    user_prompt,
    output_type,
    model=None,
    max_retries=3,
):
    for attempt in range(max_retries):
        try:
            return llm_structured(
                client,
                instructions,
                user_prompt,
                output_type,
                model=model,
            )
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** attempt)


class RAGWithUsage(RAGBase):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.usages = []
        self.last_usage = None

    def reset_usage(self):
        self.usages = []
        self.last_usage = None

    def search(self, query, num_results=5):
        boost_dict = {"question": 1.0, "answer": 2.0, "section": 0.1}
        filter_dict = {"course": self.course}

        return self.index.search(
            query,
            num_results=num_results,
            boost_dict=boost_dict,
            filter_dict=filter_dict
        )

    def llm(self, prompt):
        input_messages = [
            {"role": "developer", "content": self.instructions},
            {"role": "user", "content": prompt}
        ]

        response = self.llm_client.responses.create(
            model=self.model,
            input=input_messages
        )

        self.last_usage = response.usage
        self.usages.append(response.usage)

        return response.output_text

    def total_cost(self):
        return calc_total_price(self.usages)


def map_progress(pool, seq, f):
    results = []

    with tqdm(total=len(seq)) as progress:
        futures = []

        for el in seq:
            future = pool.submit(f, el)
            future.add_done_callback(lambda p: progress.update())
            futures.append(future)

        for future in futures:
            result = future.result()
            results.append(result)

    return results
