# Results

Generated runs are stored under `results/runs/` and excluded from Git. Each run contains:

- `metrics.csv`: one row per question and condition.
- `cases.jsonl`: retrieved evidence, intermediate agent decisions, final answer, and citations.
- `run_config.json`: the exact configuration used for the run.

Reviewed row-level metrics, aggregate tables, and later figures are committed separately from raw model traces.

`results/smoke/` contains small, reviewed engineering summaries. They are clearly labeled and are not used as the final quantitative evaluation.

`results/day2/` contains the reviewed attack-and-control mechanism pilot. It is also preliminary and must not be reported as the final robustness evaluation.

`results/day3/` contains the precommitted 150-cell attack-by-defense matrix, reviewed row-level metrics, aggregate tables, evaluator audit, and usage manifest.

`results/day4/` contains deterministic presentation figures, captions, the statistical interpretation used for the talk, and cached-demo documentation.
