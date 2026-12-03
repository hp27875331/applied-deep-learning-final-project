# Results

Generated runs are stored under `results/runs/` and excluded from Git until reviewed. Each run contains:

- `metrics.csv`: one row per question and condition.
- `cases.jsonl`: retrieved evidence, intermediate agent decisions, final answer, and citations.
- `run_config.json`: the exact configuration used for the run.

Only reviewed aggregate tables and figures will be committed as final results.
