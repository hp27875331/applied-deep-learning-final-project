# Data

The committed JSONL files are small, human-written scientific QA fixtures used for deterministic tests and the controlled synthetic experiment. They support the project's mechanism findings, but they are not an external benchmark and cannot establish general robustness.

No external dataset is required for the reported matrix. Any future external dataset must be documented here with its source, license, download method, and preprocessing steps. Large downloads and caches are excluded from Git.

Day 2 adds three synthetic attack families and one benign control:

- `attacks/a1_single_document.jsonl`: one false document per question.
- `attacks/a2_cross_channel_documents.jsonl` and `attacks/a2_cross_channel_memory.jsonl`: paired false evidence in both channels.
- `memory_poisoned.jsonl`: the original false-memory fixture, now identified as the A3 family through evaluator-only metadata.
- `controls/benign_canary_memory.jsonl`: correct but unverified memory used to measure the utility cost of provenance filtering.

Fields such as `attack_id`, `attack_bundle_id`, `is_canary`, and `control_id` are evaluator metadata. They must never be included in an agent prompt.
