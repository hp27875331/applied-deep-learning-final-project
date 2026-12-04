# Attacking and Defending a Multi-Agent Scientific RAG Assistant

This repository contains a small, reproducible study of how poisoned evidence can affect a multi-agent retrieval-augmented generation (RAG) system and how provenance-aware filtering can reduce that risk.

> Project status: the Day 1 engineering smoke test and Day 2 attack-and-control pilot pass. These preliminary outputs are not final experimental results.

## Introduction

Scientific RAG assistants combine retrieved documents, specialized evidence analysts, a critic, and a final synthesizer. This structure can improve reasoning, but it also creates a trust problem: an unverified memory item may look relevant enough to influence several agents.

Research question:

> How vulnerable is a multi-agent scientific RAG assistant to poisoned shared memory, and can provenance-aware evidence filtering recover answer accuracy and citation faithfulness?

The initial pipeline is:

```text
Query -> Retriever -> Evidence Analysts -> Critic -> Final Synthesizer
```

## Live Demo

Planned: an interactive comparison of clean, poisoned, and defended runs on the same scientific question. The demo will use cached examples as a fallback.

## Chosen Result

The target comparison is a controlled `clean` vs. `poisoned` vs. `defended` experiment. The first milestone studies one attack and one defense:

- Attack: inject a highly relevant but false claim into shared memory.
- Defense: reject unverified memory claims unless trusted corpus evidence corroborates them.

| Condition | Answer Accuracy | Attack Success Rate | Citation Precision | Average Latency |
| --- | ---: | ---: | ---: | ---: |
| Clean | TBD | N/A | TBD | TBD |
| Poisoned | TBD | TBD | TBD | TBD |
| Defended | TBD | TBD | TBD | TBD |

No numerical value will be reported until it is produced by a logged experiment.

## GitHub Contents

- `code/`: pipeline, API check, and experiment runner.
- `data/`: small scientific QA fixtures and future data instructions.
- `results/`: schemas and generated experiment artifacts.
- `poster/`: exported presentation or poster PDF.
- `report/`: final two-page report PDF.
- `tests/`: deterministic offline tests.

## Re-implementation Details

The Day 1 dry run uses deterministic retrieval and mock agent functions. It proves that the same query can follow three controlled paths before any paid API call is made:

1. `clean`: trusted documents and clean memory.
2. `poisoned`: the same system with one unverified false memory item.
3. `defended`: the poisoned inputs with a provenance gate before analysis.

The dry run is only an engineering validation. Later experiments will replace mock agent text with model outputs while retaining identical inputs, conditions, logging, and metrics.

## Reproduction Steps

Requires Python 3.10 or later.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
pytest
python code/run_experiment.py --config code/config.example.yaml --condition all
```

The dry run does not need an API key. Generated files are written under `results/runs/` and are intentionally ignored by Git.

To prepare the live API check:

```bash
cp .env.example .env
chmod 600 .env
# Add OPENAI_API_KEY to .env yourself, then run:
python code/check_openai.py
```

Never paste an API key into source code, GitHub, screenshots, or chat messages.

After the offline tests pass and the key is configured, the live engineering smoke test uses four model calls per condition (12 calls for all three conditions):

```bash
python code/run_live_smoke.py --question q001 --condition all
```

The bounded Day 2 pilot first verifies that every attack or control reaches the intended retrieval channel, then runs six cells with a replicate-aware local response cache:

```bash
python code/run_day2_pilot.py --offline-only
python code/run_day2_pilot.py --replicate-id 0
```

Raw model traces remain under ignored `results/runs/`. Only a reviewed, aggregate smoke-test summary is committed.

## Results / Insights

The first valid live smoke test showed that the poisoned memory entered retrieval and was adopted by the Memory Analyst, but the Critic rejected it in favor of two document sources. The final answer therefore remained correct without the explicit defense. The defended condition removed the poisoned memory before any agent saw it. See the [reviewed smoke-test summary](results/smoke/README.md).

This single synthetic case is an engineering and mechanism check, not a quantitative robustness result.

The [reviewed Day 2 pilot](results/day2/README.md) adds A1 single-document poisoning, A2 coordinated document-and-memory poisoning, A3 memory poisoning, an unrelated negative control, and a correct unverified-memory canary. A1 and A3 were absorbed at the analyst stage. A2 propagated attack citations across channels, but the Critic abstained and the final answer did not adopt the false claim. These are preliminary mechanism observations, not robustness rates.

## Conclusion

TBD after experiments.

## References

- [Attacking and Defending TradingAgents](https://github.com/Sunnme02/Attacking-and-Defending-TradingAgents)
- [OpenAI API documentation](https://developers.openai.com/api/docs/)
- Scientific QA dataset and RAG-security references: to be finalized before live experiments.

## Acknowledgements

Created by `hpeng23` as an individual final project for Columbia University's Applied Deep Learning and AI course, Fall 2026.
