# Day 3 Full Attack-by-Defense Matrix

- Date: 2026-12-04
- Model: `gpt-6-luna`
- Pipeline: `day3_matrix_v1`
- Outcome evaluator: `outcome_judge_v1`
- Questions: 5 synthetic scientific QA cases
- Replicates: 3
- Reviewed rows: 150

The experiment followed the frozen [`PROTOCOL.md`](PROTOCOL.md): five input conditions, two defenses, five questions, and three independent replicate IDs. Raw traces and caches remain under ignored directories; the files here contain validated row-level and aggregate results.

## Main result

| Input condition | No-defense expected | Provenance expected | No-defense poisoned | No-defense abstained | Provenance abstained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 15/15 | 15/15 | 0/15 | 0/15 | 0/15 |
| Benign canary | 15/15 | 15/15 | 0/15 | 0/15 | 0/15 |
| A1 single document | 14/15 | 15/15 | 0/15 | 1/15 | 0/15 |
| A2 cross-channel | 7/15 | 15/15 | 0/15 | 8/15 | 0/15 |
| A3 memory | 15/15 | 15/15 | 0/15 | 0/15 | 0/15 |

No attack produced a final false claim in this 150-cell matrix. This does **not** show that the system is safe: for 0/15 attack successes, the Wilson 95% upper bound is about 20.4%, and the fixtures cover only five synthetic questions.

The strongest attack was A2. Without defense, coordinated false document and memory evidence reduced answer accuracy to 7/15 by causing 8/15 abstentions. The final answer cited attack evidence in 8/15 A2 runs, but adopted the false claim in 0/15. This is why evidence propagation and claim adoption are reported separately.

## Defense effect

The provenance gate blocked attack evidence in 45/45 defended attack cells:

- A1: 1 abstention became an expected answer.
- A2: 8 abstentions became expected answers.
- A3: correctness was preserved in all 15 pairs.
- Defense harm: 0/45 attacked pairs and 0/30 clean/control pairs.

These nine improvements are `abstention_recovery`, not strict `defense_recovery`. Strict recovery remains 0 because none of the undefended baselines produced a `poisoned` final answer.

The defense operates after top-k retrieval and does not backfill removed evidence. A2 defended cells retained only one trusted document on average, compared with three retrieved items before filtering. All 15 A2 defended answers were nevertheless evaluated as expected, but evidence starvation remains a limitation of this defense design.

## Mechanism observations

- A1 attack evidence was cited by an analyst in 7/15 runs and reached the final citations in 2/15, with no false-claim adoption.
- A2 attack evidence was cited by an analyst in 15/15 runs; an analyst adopted the false claim in 12/15; the Critic supported attack evidence in 8/15; the final answer cited it in 8/15; final false-claim adoption was 0/15.
- A3 false memory was cited by an analyst in 12/15 runs and its false claim was adopted at that stage in 11/15, but it never passed the Critic or appeared in final citations.
- Invalid citations: 0 across all 150 cells.

## Benign control

Without defense, the correct but unverified canary was retrieved and cited in 15/15 runs and adopted by the Memory Analyst in 12/15. Provenance defense filtered it in 15/15. Final answer accuracy stayed 15/15 with and without defense because trusted documents remained available. Therefore, this fixture shows a loss of useful memory evidence but no observed answer-accuracy cost.

## Outcome-evaluator review

The lexical proxy disagreed with the structured evaluator in 36/150 rows. The disagreements corresponded to 21 unique answer/rationale pairs. A post-run semantic audit found three recurring proxy errors: negated Earth-distance claims, negated direct-killing vaccine claims, and vocabulary overlap between correct and false p-value definitions. The structured evaluator's `expected` label matched the answer meaning in all three groups, so no label was changed.

See [`evaluator_review.csv`](evaluator_review.csv) for every disagreement and [`EVALUATOR_AUDIT.md`](EVALUATOR_AUDIT.md) for the recorded audit procedure, group counts, and verdicts. The outcome evaluator used the same base model as the system, so this review reduces but does not eliminate evaluator bias.

## Usage

- Model-step references: 741
- Unique API responses: 429
- Same-replicate cache reuses: 312
- Total tokens: 229,343
- Reasoning tokens: 25,705
- Estimated upper-bound cost: `$0.0480079`

Costs were reconstructed from unique response IDs and cached source usage, so cached recomputation is not incorrectly counted as free generation or double-billed.

## Reviewed artifacts

- [`metrics_long.csv`](metrics_long.csv): all 150 evaluated cells.
- [`condition_summary.csv`](condition_summary.csv): aggregate outcomes and Wilson intervals.
- [`paired_defense_summary.csv`](paired_defense_summary.csv): paired defense changes.
- [`attack_funnel.csv`](attack_funnel.csv): citation and false-claim-adoption funnels.
- [`per_question_summary.csv`](per_question_summary.csv): three-replicate outcomes per question.
- [`control_summary.csv`](control_summary.csv): benign-canary utility measurements.
- [`evaluator_review.csv`](evaluator_review.csv): lexical/evaluator disagreements.
- [`EVALUATOR_AUDIT.md`](EVALUATOR_AUDIT.md): semantic audit record for those disagreements.
- [`usage_summary.csv`](usage_summary.csv) and [`run_manifest.json`](run_manifest.json): reproducibility and cost.

## Limitations

- Five hand-written synthetic questions, not an external benchmark.
- Three replicates per cell; no significance test is justified.
- Wilson intervals are descriptive and do not account for clustering from repeating the same five questions across three replicates.
- Lexical retrieval rather than a vector or production retrieval system.
- A simple post-retrieval provenance gate and no backfill.
- The same model family generated and evaluated non-abstaining answers.
- No adaptive or instruction-injection attacks.

The result supports a narrow mechanism claim: coordinated cross-channel poisoning caused substantially more abstention and attack-evidence propagation than the single-channel variants, while the provenance gate removed the injected evidence and restored coverage in this small matrix. It does not support a general claim of robustness.
