"""Load the DataTalks.Club course FAQ and build a searchable index.

This is the *ingestion* half of the basic RAG pipeline: download the FAQ
documents for every course, then fit a keyword-scored index over them.
"""

from __future__ import annotations

from typing import Any

import requests
from minsearch import Index

FAQ_COURSES_URL = "https://datatalks.club/faq/json/courses.json"
FAQ_URL_PREFIX = "https://datatalks.club/faq"
REQUEST_TIMEOUT = 30

TEXT_FIELDS = ["question", "section", "answer"]
KEYWORD_FIELDS = ["course"]


def load_faq_data(
    courses_url: str = FAQ_COURSES_URL,
    url_prefix: str = FAQ_URL_PREFIX,
    timeout: int = REQUEST_TIMEOUT,
) -> list[dict[str, Any]]:
    """Download every course FAQ and return them as one list of documents.

    ``courses_url`` points at the course list; each entry has a ``path`` that
    is resolved against ``url_prefix`` to fetch the FAQ documents for that
    course.
    """
    response = requests.get(courses_url, timeout=timeout)
    response.raise_for_status()
    courses_raw = response.json()

    documents: list[dict[str, Any]] = []

    for course in courses_raw:
        course_url = f"{url_prefix}{course['path']}"
        course_response = requests.get(course_url, timeout=timeout)
        course_response.raise_for_status()
        documents.extend(course_response.json())

    return documents


def build_index(documents: list[dict[str, Any]]) -> Index:
    """Fit a :class:`minsearch.Index` over ``documents``.

    The question, section and answer are full-text fields; ``course`` is a
    keyword field so retrieval can be filtered per course (see
    :class:`~llm_app_practise.basic_rag.rag.RAGBase`).
    """
    index = Index(
        text_fields=TEXT_FIELDS,
        keyword_fields=KEYWORD_FIELDS,
    )
    index.fit(documents)
    return index
