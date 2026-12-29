from typing import Any

import pytest

from human_agent_retrieval.query_style import summarize, verdict


def record(question: str, *searches: str) -> dict[str, Any]:
    return {"question": question, "searches": list(searches), "seconds": 2.0}


COPY = record("¿Cuál es la capital de Perú?", "capital Perú")
DIFFERENT = record("¿Cuál es la capital de Perú?", "Lima historia fundación")


def test_summarize_uses_only_the_first_search() -> None:
    summary = summarize([record("capital Perú", "capital Perú", "otra cosa"), COPY], 0.8)
    assert summary.median_overlap == 1.0
    assert summary.near_copies == 2
    assert summary.exact_copies == 1


def test_summarize_counts_records_without_search_apart() -> None:
    summary = summarize([COPY, DIFFERENT, record("¿Qué es?")], 0.8)
    assert (summary.questions, summary.without_search) == (3, 1)
    assert summary.median_overlap == pytest.approx(0.5)


def test_verdict_follows_the_rule() -> None:
    copied, different = summarize([COPY, COPY], 0.8), summarize([DIFFERENT, DIFFERENT], 0.8)
    assert verdict({"a": copied, "b": copied}, 0.8).startswith("stop")
    assert verdict({"a": copied, "b": different}, 0.8).endswith("control: a")
    assert verdict({"a": different, "b": different}, 0.8).startswith("continue: ")
