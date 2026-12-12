"""Minimal (basic) RAG: search -> context -> prompt -> LLM answer.

The pipeline deliberately stays simple so it is easy to compare with the
advanced RAG implementation that lives beside this package:

1. :meth:`RAGBase.search` retrieves the most relevant FAQ entries.
2. :meth:`RAGBase.build_context` turns them into plain text.
3. :meth:`RAGBase.build_prompt` inserts the context into the prompt template.
4. :meth:`RAGBase.llm` asks the model to answer using only that context.
"""

from __future__ import annotations

from typing import Any

from ..client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    OPENROUTER_BASE_URL,
    OPENROUTER_DEFAULT_MODEL,
    OpenRouterClient,
    OrcaRouterClient,
)

DEFAULT_COURSE = "llm-zoomcamp"
DEFAULT_NUM_RESULTS = 5

BOOST_DICT = {"question": 3.0, "section": 0.5}

INSTRUCTIONS = """\
Your senior page admin of facebook page.Your task is to answer questions from the course participants
based on the provided context.

Use the context to find relevant information and provide accurate
answers. If the answer is not found in the context,
respond with "I don't know."
"""

USER_PROMPT_TEMPLATE = """
Question:
{question}

Context:
{context}
"""


def create_client(
    base_url: str = DEFAULT_BASE_URL,
    api_key: str | None = None,
) -> OrcaRouterClient:
    """Create the OpenAI-compatible client used by :class:`RAGBase`.

    Thin wrapper around :class:`~llm_app_practise.client.OrcaRouterClient`,
    which reads ``ORCAROUTER_API_KEY`` and loads ``.env`` for you.
    """
    return OrcaRouterClient(base_url=base_url, api_key=api_key)


def create_client_openrouter(
    base_url: str = OPENROUTER_BASE_URL,
    api_key: str | None = None,
    model: str | None = OPENROUTER_DEFAULT_MODEL,
) -> OpenRouterClient:
    """Create the OpenAI-compatible client used by :class:`RAGBase`.

    Thin wrapper around :class:`~llm_app_practise.client.OpenRouterClient`,
    which reads ``OPENROUTER_API_KEY`` and loads ``.env`` for you.
    """
    return OpenRouterClient(base_url=base_url, api_key=api_key, model=model)


# Backwards-compatible alias for the original (PEP 8 non-compliant) name.
create_client_OpenRouter = create_client_openrouter


class RAGBase:
    """A basic retrieve-then-generate assistant over an FAQ index."""

    def __init__(
        self,
        index: Any,
        llm_client: Any,
        instructions: str = INSTRUCTIONS,
        prompt_template: str = USER_PROMPT_TEMPLATE,
        course: str = DEFAULT_COURSE,
        model: str | None = None,
    ) -> None:
        self.index = index
        self.llm_client = llm_client
        self.instructions = instructions
        self.course = course
        self.prompt_template = prompt_template
        # By default use the model the client was built with, so an
        # OpenRouterClient never gets sent an OrcaRouter model ID (and vice
        # versa). Fall back to DEFAULT_MODEL for plain OpenAI clients.
        self.model = (
            model
            or getattr(llm_client, "default_model", None)
            or DEFAULT_MODEL
        )

    def search(self, query: str, num_results: int = DEFAULT_NUM_RESULTS) -> list[dict[str, Any]]:
        """Return the ``num_results`` FAQ entries that best match ``query``."""
        filter_dict = {"course": self.course}

        return self.index.search(
            query,
            num_results=num_results,
            boost_dict=BOOST_DICT,
            filter_dict=filter_dict,
        )

    def build_context(self, search_results: list[dict[str, Any]]) -> str:
        """Render retrieved documents as the context block of the prompt."""
        lines = []

        for doc in search_results:
            lines.append(doc["section"])
            lines.append("Q: " + doc["question"])
            lines.append("A: " + doc["answer"])
            lines.append("")

        return "\n".join(lines).strip()

    def build_prompt(self, query: str, search_results: list[dict[str, Any]]) -> str:
        """Fill the prompt template with the question and its context."""
        context = self.build_context(search_results)
        return self.prompt_template.format(
            question=query, context=context
        )

    def llm(self, prompt: str) -> str:
        """Ask the model to answer; returns the response text."""
        input_messages = [
            {"role": "developer", "content": self.instructions},
            {"role": "user", "content": prompt},
        ]

        response = self.llm_client.responses.create(
            model=self.model,
            input=input_messages,
        )

        return response.output_text

    def rag(self, query: str) -> str:
        """Answer ``query`` end to end using retrieved FAQ context."""
        search_results = self.search(query)
        prompt = self.build_prompt(query, search_results)
        answer = self.llm(prompt)
        return answer

