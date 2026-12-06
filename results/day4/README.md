# Day 4 Visualization and Cached Demo

- Artifact date: 2026-12-07
- Source experiment: frozen `day3_matrix_v1` results
- New API calls: 0
- Figures: 4 PNG/PDF pairs
- Demo: one cached three-state case study

Day 4 converts the reviewed Day 3 tables into presentation-ready figures and a dependency-free local demo. It does not change the experiment, prompts, labels, or conclusions.

## Presentation finding

The evidence supports a coverage and propagation finding, not a final attack-success claim:

- A2 cross-channel poisoning produced 8/15 abstentions without defense and 0/15 after provenance filtering.
- A2 attack evidence reached final citations in 8/15 undefended runs, but final false-claim adoption was 0/15.
- The provenance gate blocked attack evidence in 45/45 defended attack cells.
- It also filtered a correct unverified canary in 15/15 cells. Final canary accuracy stayed 15/15 because trusted evidence remained, so this is evidence loss without an observed final-answer loss in this fixture.

No significance test is used for the main claim. The matrix contains only five question clusters repeated across three replicate IDs. The Wilson intervals are descriptive, and the per-question figure exposes the clustering directly.

## Figures

See [`figures/README.md`](figures/README.md) for slide-ready captions and previews.

1. Expected outcome rates with descriptive Wilson intervals.
2. Attack-evidence propagation separated from false-claim adoption.
3. Attack filtering and benign-canary evidence tradeoff.
4. A2 outcomes broken down by question and defense.

Regenerate all PNG and PDF files without raw traces or API access:

```bash
python -m pip install -e '.[analysis]'
python code/generate_day4_figures.py
```

## Cached demo

The [`demo/`](../../demo/README.md) compares `q001`, replicate `0`, in three real states:

1. clean evidence, no defense: expected answer;
2. A2 cross-channel attack, no defense: the Critic detects conflict and the system abstains;
3. the same attack with provenance filtering: two attack sources are removed and the expected answer is restored.

Run it locally with no API key and no package installation:

```bash
python3 -m http.server 8501 -d demo
```

Then open <http://localhost:8501>.

The committed cache excludes API response IDs, token usage, prices, secrets, and local paths. Attack and provenance labels are shown only to the viewer; they were not exposed to the experiment agents.

## Verification

- Figure inputs are validated as the complete reviewed Day 3 summaries.
- Figure generation is deterministic across repeated runs.
- The demo cache rebuild is deterministic and makes no API calls.
- All three demo states were checked in a browser; no console error was observed.
- PNG layouts and labels were visually inspected; matching PDFs are included for Day 5 slides.

Day 5 will reuse these locked artifacts for the final presentation and two-page report.
