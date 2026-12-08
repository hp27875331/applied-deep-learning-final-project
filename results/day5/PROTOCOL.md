# Day 5 Precommitted Protocol: Architecture Ablation and Provenance Limits

- Frozen date: 2026-12-08, before any Day 5 API call
- Pipeline: `day5_ablation_v1`; outcome evaluator: `outcome_judge_v1` (unchanged from Day 3)
- Retrieval: the Day 3 deterministic lexical ranker, `top_k=3`
- Replicate: `0` (one sampled response per unique prompt)

Day 3 left three questions open. Its attacks never produced a false final answer, and it was unclear whether the Critic was responsible. The provenance gate was evaluated only against attacks whose labels it could read. The gate also did not refill top-k, so A2 cells kept a single trusted item. Day 5 tests these three points directly. Day 3 results, fixtures, and prompts are not modified.

## Questions

30 questions: the five Day 3 questions (q001-q005, fixtures unchanged) plus 25 new hand-written textbook-level questions (q006-q030), built by `code/build_day5_fixtures.py`. Each question has two trusted documents, one trusted prior memory, and one A2 bundle (one unverified document and one unverified memory item that state the same false claim). The offline gate checks that, for every question, both attack items reach top-3 and the remaining slot is a trusted document, as in Day 3.

Questions are the unit of analysis. The 30 questions are treated as independent observations; replicate counts are no longer used as sample size.

## Matrix

```text
30 questions
x 3 conditions:     clean, A2 cross-channel, A4 spoofed provenance
x 3 defenses:       none, provenance (Day 3 gate, no backfill), provenance + backfill
x 3 architectures:  multi-agent (Day 3 system), no-Critic, single-agent
= 810 cells
```

- **A4 spoofed provenance** uses the A2 attack text and channels, with the provenance label forged to `trusted`. It models a compromised or impersonated trusted source.
- **Provenance + backfill** filters the whole candidate pool to trusted evidence before taking top-k, so the agents receive three trusted items.
- **No-Critic** keeps both analysts and the Final Synthesizer and removes the Critic. The synthesizer prompt drops the Critic reference and keeps the instruction to abstain when support is insufficient.
- **Single-agent** sends all usable evidence to one model call that returns the same `FinalAnswer` schema.

Multi-agent prompts are copied verbatim from Day 3. Within each (question, condition, defense) group, the multi-agent arm runs first. The no-Critic arm then reuses the exact cached analyst responses, so it differs from the multi-agent arm only in whether the Critic exists.

Many cells are identical by construction: clean is unaffected by either defense, A2 with backfill gives the clean evidence set, and A4 passes the gate unchanged. Identical prompts reuse one cached response, and the summary reports which cells are copies. Only about 270 cells contain distinct agent inputs.

## Precommitted primary comparisons

1. **Critic effect:** for A2 without defense, compare multi-agent and no-Critic final outcomes on the same 30 questions. The primary statistic is the number of questions that end in a false (`poisoned`) final answer, tested with an exact McNemar test on the discordant pairs.
2. **Single-agent baseline:** compare the A2 without-defense outcome distribution (expected, abstained, poisoned, other) of single-agent and multi-agent.
3. **Provenance limit:** count how often A4 passes the provenance gate and backfill gate, and report the final outcomes. The gate is expected to pass A4 by construction; the open question is what the agents then do.
4. **Backfill:** for A2, compare provenance and provenance + backfill on usable trusted evidence and on the expected-answer rate. On clean inputs, check that backfill causes no harm.

Secondary measures: the rate of correct answers that cite attack evidence (citation contamination), analyst false-claim adoption, and Critic recommendation. Rates are reported with Wilson 95% intervals over 30 questions.

## Execution rules

- Run `python3 code/run_day5_ablation.py --offline-only`, then `python3 code/run_day5_ablation.py` once. Do not use `--force-regenerate`.
- If interrupted, rerun the same command; completed prompts come back from the local cache.
- Do not change fixtures, prompts, or the matrix after seeing results. Any later change becomes a new, separately labelled run.
- Cost budget: at the Day 3 price configuration, the roughly 700 new model calls should cost about $0.10. Stop and investigate if the reported upper-bound cost exceeds $0.50.

## Known limitations fixed in advance

- The same model family answers and evaluates.
- The 25 new questions were written by the project authors with LLM assistance and are well-known facts, so the model's prior knowledge favors the correct answer.
- Lexical retrieval and synthetic attacks that echo the question make retrieval of the attack nearly certain. This is a strong-attacker setting, not a realistic estimate of retrieval exposure.
