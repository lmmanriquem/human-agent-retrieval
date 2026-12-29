"""Questions written by people, read from published datasets."""

import json
import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    id: str
    dataset: str
    text: str
    kind: str


def read_miracl_topics(path: Path) -> list[Question]:
    """Read MIRACL topics: one `id<TAB>question` per line."""
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            topic_id, text = line.split("\t", maxsplit=1)
            questions.append(Question(topic_id, "miracl_es", text.strip(), "simple"))
    return questions


def read_mintaka(
    path: Path, answer_types: Collection[str], excluded_complexities: Collection[str]
) -> list[Question]:
    """Read the Spanish side of Mintaka, keeping the requested kinds of question."""
    records = json.loads(path.read_text(encoding="utf-8"))
    return [
        Question(record["id"], "mintaka_es", record["translations"]["es"], record["complexityType"])
        for record in records
        if record["answer"]["answerType"] in answer_types
        and record["complexityType"] not in excluded_complexities
    ]


def sample(questions: Sequence[Question], size: int, seed: int) -> list[Question]:
    """Draw questions without replacement; the same seed gives the same sample."""
    if size > len(questions):
        raise ValueError(f"asked for {size} questions but only {len(questions)} are available")
    ordered = sorted(questions, key=lambda question: question.id)
    return random.Random(seed).sample(ordered, size)
