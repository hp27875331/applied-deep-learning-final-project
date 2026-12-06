# Code

This directory contains the experiment runners and the `rag_robustness` package.

- `run_experiment.py`: deterministic offline green gate; no API calls.
- `check_openai.py`: one minimal `API_OK` connection check.
- `run_live_smoke.py`: one question through Document Analyst, Memory Analyst, Critic, and Final Synthesizer under clean, poisoned, and defended conditions.
- `run_day2_pilot.py`: bounded attack/control mechanism pilot with a local response cache.
- `run_day3_matrix.py`: one fixed 50-cell replicate of the full attack-by-defense matrix.
- `summarize_day3.py`: validate three complete replicates and build reviewed aggregate tables.
- `generate_day4_figures.py`: regenerate four PNG/PDF figure pairs from reviewed Day 3 CSVs; no raw traces or API calls.
- `build_day4_demo.py`: rebuild the sanitized cached demo from a local ignored Day 3 run; no API calls.

Raw live traces are written only to the ignored `results/runs/` directory.
