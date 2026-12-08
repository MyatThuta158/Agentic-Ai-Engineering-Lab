"""Basic LLM RAG: FAQ ingestion plus a search -> prompt -> answer pipeline.

This package holds the simple (non-agentic) RAG implementation. An
``advanced_rag`` package will live beside it and reuse or extend these
pieces.

Typical use::

    from llm_app_practise.basic_rag import (
        RAGBase,
        build_index,
        create_client,
        load_faq_data,
    )

    documents = load_faq_data()
    assistant = RAGBase(index=build_index(documents), llm_client=create_client())
    print(assistant.rag("I just discovered the course. Can I join now?"))
"""

from .ingest import build_index, load_faq_data
from .rag import (
    DEFAULT_BASE_URL,
    DEFAULT_COURSE,
    DEFAULT_MODEL,
    DEFAULT_NUM_RESULTS,
    INSTRUCTIONS,
    USER_PROMPT_TEMPLATE,
    RAGBase,
    create_client,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_COURSE",
    "DEFAULT_MODEL",
    "DEFAULT_NUM_RESULTS",
    "INSTRUCTIONS",
    "USER_PROMPT_TEMPLATE",
    "RAGBase",
    "build_index",
    "create_client",
    "load_faq_data",
]
