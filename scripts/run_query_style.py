"""Test 1: record the first search an agent writes for questions asked by people.

Usage: python scripts/run_query_style.py --output outputs/query_style [--limit N]
Running it again with the same output resumes where it stopped.
"""

import argparse
import dataclasses
import hashlib
import json
import platform
import sys
import time
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from human_agent_retrieval.agent import AgentSettings, ask  # noqa: E402
from human_agent_retrieval.query_style import summarize, verdict  # noqa: E402
from human_agent_retrieval.questions import (  # noqa: E402
    Question,
    read_mintaka,
    read_miracl_topics,
    sample,
)


def fetch(source: dict[str, Any]) -> Path:
    path = ROOT / source["path"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(source["url"], timeout=60) as reply:
            path.write_bytes(reply.read())
    return path


def draw_questions(
    config: dict[str, Any], limit: int | None
) -> tuple[list[Question], dict[str, str]]:
    sources = config["sources"]
    paths = {name: fetch(source) for name, source in sources.items()}
    mintaka = sources["mintaka_es"]
    pools = [
        read_miracl_topics(paths["miracl_es"]),
        read_mintaka(
            paths["mintaka_es"], mintaka["answer_types"], mintaka["excluded_complexities"]
        ),
    ]
    size, seed = config["sample"]["questions_per_dataset"], config["sample"]["seed"]
    drawn = [question for pool in pools for question in sample(pool, size, seed)[:limit]]
    return drawn, {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in paths.items()}


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def record_searches(
    questions: list[Question], settings: AgentSettings, seed: int, path: Path
) -> None:
    done = {(record["dataset"], record["id"]) for record in read_records(path)}
    pending = [q for q in questions if (q.dataset, q.id) not in done]
    started = time.perf_counter()
    with path.open("a", encoding="utf-8") as output:
        for count, question in enumerate(pending, start=1):
            turn = ask(settings, question.text, seed)
            record = {
                "dataset": question.dataset,
                "id": question.id,
                "kind": question.kind,
                "question": question.text,
                **dataclasses.asdict(turn),
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            remaining = (time.perf_counter() - started) / count * (len(pending) - count)
            end = time.strftime("%H:%M", time.localtime(time.time() + remaining))
            print(f"{count}/{len(pending)} {turn.seconds:.1f}s, expected end {end}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/query_style.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="questions per dataset, for a short trial")
    arguments = parser.parse_args()

    config = tomllib.loads(arguments.config.read_text(encoding="utf-8"))
    settings = AgentSettings(**config["agent"])
    questions, hashes = draw_questions(config, arguments.limit)
    arguments.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config": config,
        "data_sha256": hashes,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    metadata_text = json.dumps(metadata, indent=2, ensure_ascii=False)
    (arguments.output / "metadata.json").write_text(metadata_text, encoding="utf-8")
    records_path = arguments.output / "records.jsonl"
    record_searches(questions, settings, config["sample"]["seed"], records_path)

    records, threshold = read_records(records_path), config["rule"]["near_copy_overlap"]
    summaries = {
        name: summarize([r for r in records if r["dataset"] == name], threshold)
        for name in config["sources"]
    }
    result = {
        "summaries": {name: dataclasses.asdict(summary) for name, summary in summaries.items()},
        "verdict": verdict(summaries, threshold),
    }
    text = json.dumps(result, indent=2)
    (arguments.output / "summary.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
