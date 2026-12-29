"""Searches that already contain the answer: the agent knew it before searching."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from human_agent_retrieval.overlap import normalize

# Shorter names match by chance.
MIN_NAME_LENGTH = 3


@dataclass(frozen=True)
class LeakCount:
    measurable: int
    in_first_search: int
    in_any_search: int


def answer_names(answer: Mapping[str, Any]) -> list[str]:
    """Spanish and English names of a Mintaka answer, plus the form the annotator wrote."""
    names = [str(answer.get("mention") or "")]
    for item in answer.get("answer") or []:
        if isinstance(item, Mapping):
            labels = item.get("label") or {}
            names += [labels[language] for language in ("es", "en") if labels.get(language)]
        else:
            names.append(str(item))
    return [name for name in names if len(normalize(name)) >= MIN_NAME_LENGTH]


def mentions(text: str, names: Iterable[str]) -> bool:
    """Whether the text contains any of the names as whole words."""
    padded = f" {normalize(text)} "
    return any(f" {normalize(name)} " in padded for name in names)


def count_leaks(
    records: Sequence[Mapping[str, Any]], names_by_id: Mapping[str, Sequence[str]]
) -> LeakCount:
    """Count leaks, leaving out questions whose own text already contains the answer."""
    measurable = [
        (record["searches"], names_by_id[record["id"]])
        for record in records
        if names_by_id[record["id"]] and not mentions(record["question"], names_by_id[record["id"]])
    ]
    return LeakCount(
        measurable=len(measurable),
        in_first_search=sum(mentions(s[0], names) for s, names in measurable if s),
        in_any_search=sum(any(mentions(t, names) for t in s) for s, names in measurable),
    )
