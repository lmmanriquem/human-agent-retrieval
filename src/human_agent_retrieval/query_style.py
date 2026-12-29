"""Summary of how far the agent's first search is from the person's question."""

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from human_agent_retrieval.overlap import jaccard_overlap, normalize


# Letters compared by the sensitivity measure, which ignores Spanish inflections.
INFLECTION_PREFIX = 5


@dataclass(frozen=True)
class StyleSummary:
    questions: int
    without_search: int
    median_overlap: float
    first_quartile: float
    third_quartile: float
    median_overlap_ignoring_inflection: float
    near_copies: int
    exact_copies: int
    median_question_words: float
    median_search_words: float
    median_seconds: float


def summarize(records: Sequence[Mapping[str, Any]], near_copy_overlap: float) -> StyleSummary:
    """Summarize the first search of each record; records without a search are only counted."""
    searched = [record for record in records if record["searches"]]
    if len(searched) < 2:
        raise ValueError("at least two records with a search are needed")
    pairs = [(record["question"], record["searches"][0]) for record in searched]
    overlaps = [jaccard_overlap(question, search) for question, search in pairs]
    first_quartile, median, third_quartile = statistics.quantiles(overlaps, n=4, method="inclusive")
    return StyleSummary(
        questions=len(records),
        without_search=len(records) - len(searched),
        median_overlap=median,
        first_quartile=first_quartile,
        third_quartile=third_quartile,
        median_overlap_ignoring_inflection=statistics.median(
            jaccard_overlap(question, search, INFLECTION_PREFIX) for question, search in pairs
        ),
        near_copies=sum(overlap >= near_copy_overlap for overlap in overlaps),
        exact_copies=sum(normalize(question) == normalize(search) for question, search in pairs),
        median_question_words=statistics.median(len(question.split()) for question, _ in pairs),
        median_search_words=statistics.median(len(search.split()) for _, search in pairs),
        median_seconds=statistics.median(record["seconds"] for record in records),
    )


def verdict(summaries: Mapping[str, StyleSummary], near_copy_overlap: float) -> str:
    """Apply the rule fixed before measuring."""
    copied = [name for name, s in summaries.items() if s.median_overlap >= near_copy_overlap]
    if len(copied) == len(summaries):
        return "stop: the agent nearly copies the question in every dataset"
    if copied:
        return f"continue, with these datasets as control: {', '.join(copied)}"
    return "continue: the agent writes differently in every dataset"
