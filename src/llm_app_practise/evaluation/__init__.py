"""Evaluation utilities for the RAG pipeline.

Re-exports the helpers from :mod:`evaluation_utils` so they can be used as::

    from llm_app_practise.evaluation import RAGWithUsage, calc_total_price

The underlying module mirrors the course's ``04-evaluation/code`` layout;
:mod:`rag_helper` is only needed for standalone (notebook) use.
"""

from .evaluation_utils import (
    RAGWithUsage,
    calc_price,
    calc_total_price,
    llm_structured,
    llm_structured_retry,
    map_progress,
    resolve_model,
)

__all__ = [
    "RAGWithUsage",
    "calc_price",
    "calc_total_price",
    "llm_structured",
    "llm_structured_retry",
    "map_progress",
    "resolve_model",
]
