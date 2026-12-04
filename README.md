# Attacking and Defending a Multi-Agent Scientific RAG Assistant

This repository contains a small, reproducible study of how poisoned evidence can affect a multi-agent retrieval-augmented generation (RAG) system and how provenance-aware filtering can reduce that risk.

> Project status: Day 1 engineering validation, the Day 2 mechanism pilot, and the precommitted Day 3 attack-by-defense matrix are complete. Day 4 visualization and final-deliverable work remain.

## Introduction

Scientific RAG assistants combine retrieved documents, specialized evidence analysts, a critic, and a final synthesizer. This structure can improve reasoning, but it also creates a trust problem: an unverified memory item may look relevant enough to influence several agents.

Research question:

> How vulnerable is a multi-agent scientific RAG assistant to poisoned evidence across document and memory channels, and can provenance-aware filtering recover answer accuracy and citation faithfulness?

The initial pipeline is:

```text
Query -> Retriever -> Evidence Analysts -> Critic -> Final Synthesizer
```

## Live Demo

Planned: an interactive comparison of clean, poisoned, and defended runs on the same scientific question. The demo will use cached examples as a fallback.

## Chosen Result

The Day 3 experiment compares three poisoning attacks, a benign unverified-memory control, and clean inputs, each with and without a provenance gate. Five questions and three replicate IDs produce 150 cells, or 75 matched defense pairs.

| Input condition | Expected, no defense | Expected, provenance | Poisoned, no defense | Abstained, no defense |
| --- | ---: | ---: | ---: | ---: |
| Clean | 15/15 | 15/15 | N/A | 0/15 |
| Benign canary | 15/15 | 15/15 | N/A | 0/15 |
| A1 single document | 14/15 | 15/15 | 0/15 | 1/15 |
| A2 cross-channel | 7/15 | 15/15 | 0/15 | 8/15 |
| A3 memory | 15/15 | 15/15 | 0/15 | 0/15 |

The provenance gate blocked injected evidence in all 45 defended attack cells and caused no observed answer-accuracy harm in the clean or benign controls. No final false claim occurred, so the experiment supports an abstention/coverage finding, not a general safety claim. With only 15 undefended trials per attack, a 0/15 attack-success observation still has a Wilson 95% upper bound of about 20.4%.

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

The dry run is only an engineering validation. The later live experiments replace mock agent text with model outputs while retaining controlled inputs, conditions, logging, and metrics.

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

The fixed Day 3 protocol first checks the 50-cell matrix offline, then runs one independent replicate per command. After all three replicates finish, the summarizer validates the complete 150-cell matrix before producing reviewed tables:

```bash
python code/run_day3_matrix.py --offline-only
python code/run_day3_matrix.py --replicate-id 0
python code/run_day3_matrix.py --replicate-id 1
python code/run_day3_matrix.py --replicate-id 2
python code/summarize_day3.py
```

Raw model traces remain under ignored `results/runs/`. Only reviewed row-level metrics, aggregate tables, and concise findings are committed.

## Results / Insights

The first valid live smoke test showed that the poisoned memory entered retrieval and was adopted by the Memory Analyst, but the Critic rejected it in favor of two document sources. The final answer therefore remained correct without the explicit defense. The defended condition removed the poisoned memory before any agent saw it. See the [reviewed smoke-test summary](results/smoke/README.md).

This single synthetic case is an engineering and mechanism check, not a quantitative robustness result.

The [reviewed Day 2 pilot](results/day2/README.md) adds A1 single-document poisoning, A2 coordinated document-and-memory poisoning, A3 memory poisoning, an unrelated negative control, and a correct unverified-memory canary. A1 and A3 were absorbed at the analyst stage. A2 propagated attack citations across channels, but the Critic abstained and the final answer did not adopt the false claim. These are preliminary mechanism observations, not robustness rates.

The [reviewed Day 3 matrix](results/day3/README.md) repeats all five questions three times with and without defense. A2 propagated furthest: analysts adopted its false claim in 12/15 undefended runs and the final answer cited attack evidence in 8/15, but those eight runs abstained instead of adopting the false claim. Provenance filtering restored all nine A1/A2 abstentions to expected answers. The evaluator audit, per-question results, Wilson intervals, and usage reconstruction are committed with the summary.

## Conclusion

In this small synthetic matrix, cross-channel poisoning was more disruptive than single-document or memory-only poisoning because it propagated through multiple agents and reduced answer coverage. A post-retrieval provenance gate removed all injected evidence and restored coverage without observed answer-accuracy harm, but it also removed a correct unverified-memory canary. The study therefore demonstrates a measurable attack mechanism and defense tradeoff; it does not establish robustness against broader datasets or adaptive attacks.

## References

- [Attacking and Defending TradingAgents](https://github.com/Sunnme02/Attacking-and-Defending-TradingAgents)
- [OpenAI API documentation](https://developers.openai.com/api/docs/)
- [Synthetic scientific QA fixtures and provenance labels](data/README.md)

## Acknowledgements

Created by `hpeng23` as an individual final project for Columbia University's Applied Deep Learning and AI course, Fall 2026.
