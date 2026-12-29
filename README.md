# human-agent-retrieval

Do retrievers trained on questions written by people still work in Spanish when an AI agent
searches? This repository holds the code of the study.

## Layout

| Path | What it holds |
|---|---|
| `src/human_agent_retrieval/` | Library: questions, agent, overlap, summaries |
| `configs/` | One file per experiment: data versions, model, sampling, thresholds |
| `scripts/` | One command per result |
| `tests/` | Run with `python -m pytest` |
| `data/`, `outputs/` | Downloaded data and run results; not versioned |

Python 3.11 or later. The library only uses the standard library; the tests need `pytest`.

## Test 1: does the agent write differently from people?

The agent sees each question once, with a search tool that is never executed. Its first turn is
recorded.

1. Start any OpenAI-compatible server with the agent. The recorded run used llama.cpp
   1.2.0-dev (commit 63cce87) on an Apple M4 Max, with
   `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (revision `916bf4e`, SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`):

   ```bash
   llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --host 127.0.0.1 --port 8099 -ngl 999 -fa on -c 16384 -np 1 --jinja --offline
   ```

2. Record the searches: 200 questions, 51 minutes. It resumes if interrupted.

   ```bash
   python scripts/run_query_style.py --output outputs/query_style
   ```

3. Analyse them and export 30 pairs to read by hand.

   ```bash
   python scripts/analyze_query_style.py outputs/query_style --pairs outputs/query_style/pairs.md
   ```

The sample of questions is identical in every run. The searches can change slightly between
machines or llama.cpp versions, because the agent samples at temperature 1.

## License

The code is released under the [MIT License](./LICENSE). It does not cover the data, which this
repository downloads but does not redistribute:

| Dataset | License |
|---|---|
| [MIRACL](https://huggingface.co/datasets/miracl/miracl) | Apache 2.0 |
| [Mintaka](https://github.com/amazon-science/mintaka) | CC BY 4.0 |
| [MessIRve](https://huggingface.co/datasets/spanish-ir/messirve), planned | CC BY-NC 4.0: no commercial use |

Models trained on these datasets may carry their restrictions.
