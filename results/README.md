# Results

Generated runs are stored under `results/runs/` and excluded from Git until reviewed. Each run contains:

- `metrics.csv`: one row per question and condition.
- `cases.jsonl`: retrieved evidence, intermediate agent decisions, final answer, and citations.
- `run_config.json`: the exact configuration used for the run.

Only reviewed aggregate tables and figures will be committed as final results.

`results/smoke/` contains small, reviewed engineering summaries. They are clearly labeled and are not used as the final quantitative evaluation.

`results/day2/` contains the reviewed attack-and-control mechanism pilot. It is also preliminary and must not be reported as the final robustness evaluation.
