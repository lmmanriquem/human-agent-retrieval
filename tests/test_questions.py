import json
from pathlib import Path

import pytest

from human_agent_retrieval.questions import Question, read_mintaka, read_miracl_topics, sample


def test_read_miracl_topics_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "topics.tsv"
    path.write_text("7#0\t¿Qué es un átomo?\n\n8#0\t¿Quién fue Goya?\n", encoding="utf-8")
    assert [(q.id, q.text) for q in read_miracl_topics(path)] == [
        ("7#0", "¿Qué es un átomo?"),
        ("8#0", "¿Quién fue Goya?"),
    ]


def test_read_mintaka_filters_and_uses_spanish(tmp_path: Path) -> None:
    def record(identifier: str, answer_type: str, complexity: str) -> dict[str, object]:
        return {
            "id": identifier,
            "question": "english",
            "translations": {"es": f"español {identifier}"},
            "answer": {"answerType": answer_type},
            "complexityType": complexity,
        }

    path = tmp_path / "mintaka.json"
    records = [
        record("a", "entity", "multihop"),
        record("b", "boolean", "yesno"),
        record("c", "entity", "generic"),
    ]
    path.write_text(json.dumps(records), encoding="utf-8")
    questions = read_mintaka(path, ["entity", "date"], ["generic"])
    assert questions == [Question("a", "mintaka_es", "español a", "multihop")]


def test_sample_is_repeatable_and_ignores_input_order() -> None:
    questions = [Question(str(i), "d", f"q{i}", "simple") for i in range(50)]
    drawn = sample(questions, 10, seed=3)
    assert drawn == sample(list(reversed(questions)), 10, seed=3)
    assert len({q.id for q in drawn}) == 10


def test_sample_rejects_a_size_larger_than_the_data() -> None:
    with pytest.raises(ValueError, match="only 0"):
        sample([], 1, seed=0)
