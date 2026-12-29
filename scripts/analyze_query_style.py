"""Analyse the recorded searches of test 1 and export pairs to read by hand.

Usage: python scripts/analyze_query_style.py outputs/query_style --pairs pairs.md
"""

import argparse
import dataclasses
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from human_agent_retrieval.answer_leak import answer_names, count_leaks  # noqa: E402
from human_agent_retrieval.overlap import content_words  # noqa: E402
from human_agent_retrieval.query_style import INFLECTION_PREFIX  # noqa: E402

PAIRS_PER_DATASET = 15
PAIRS_SEED = 20261229


def adds_words(record: dict[str, Any]) -> bool:
    """Whether the first search has a content word that the question lacks."""
    question, search = (
        {word[:INFLECTION_PREFIX] for word in content_words(text)}
        for text in (record["question"], record["searches"][0])
    )
    return bool(search - question)


def pairs_table(records: list[dict[str, Any]]) -> str:
    rows = ["| # | Pregunta de la persona | Primera búsqueda del agente | ¿Distinta? (sí / no) |"]
    rows.append("|---|---|---|---|")
    for number, record in enumerate(records, start=1):
        rows.append(f"| {number} | {record['question']} | {record['searches'][0]} | |")
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pairs", type=Path, required=True)
    arguments = parser.parse_args()

    lines = (arguments.run / "records.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    chosen = []
    for dataset in sorted({record["dataset"] for record in records}):
        searched = [r for r in records if r["dataset"] == dataset and r["searches"]]
        several = sum(len(r["searches"]) > 1 for r in searched)
        print(f"{dataset}: adds words {sum(map(adds_words, searched))}/{len(searched)}, "
              f"several searches at once {several}/{len(searched)}")
        chosen += random.Random(PAIRS_SEED).sample(searched, PAIRS_PER_DATASET)

    mintaka = json.loads((ROOT / "data/mintaka_dev.json").read_text(encoding="utf-8"))
    names = {question["id"]: answer_names(question["answer"]) for question in mintaka}
    leaks = count_leaks([r for r in records if r["dataset"] == "mintaka_es"], names)
    print(f"mintaka_es answer already in the search: {dataclasses.asdict(leaks)}")
    arguments.pairs.write_text(pairs_table(chosen), encoding="utf-8")


if __name__ == "__main__":
    main()
