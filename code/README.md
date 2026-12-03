# Code

This directory contains the experiment runners and the `rag_robustness` package.

- `run_experiment.py`: deterministic offline green gate; no API calls.
- `check_openai.py`: one minimal `API_OK` connection check.
- `run_live_smoke.py`: one question through Document Analyst, Memory Analyst, Critic, and Final Synthesizer under clean, poisoned, and defended conditions.

Raw live traces are written only to the ignored `results/runs/` directory.
