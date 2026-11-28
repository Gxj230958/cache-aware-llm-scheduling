# Request timings and execution ledgers

Each archive contains the request records and per-batch service logs used by the evaluator. The paths are relative to the repository root.

| Archives | Contents |
|---|---|
| `formal-*.tar.gz` | Original Qwen3-4B calibration, four evaluation workloads and their preemption replays |
| `solo-fcfs.tar.gz` | Single-card FCFS timing control |
| `attribution4b-card*.tar.gz` | Factorial policy comparisons, parallel timing controls, isolated runs, preemption trajectories and exact-shape evaluations |
| `attribution17b-card*.tar.gz` | Independent Qwen3-1.7B calibration and transfer workloads |

To rebuild the paired estimates from the recorded runs, extract these archives at the repository root.

```sh
for archive in results/archives/*.tar.gz; do tar -xzf "$archive"; done
.venv/bin/python summarize_attribution.py --root results/attribution4b --output results/attribution-summary/4b --paired
.venv/bin/python summarize_attribution.py --root results/attribution17b --output results/attribution-summary/17b
```

Each policy directory contains `requests.json` with submitted, first-token and completion times, and `service.jsonl` with scheduled query shapes and per-batch completion times. Each trace’s `evaluation.json` names its policy directories and isolated reference sources. The experiment protocol and hardware commands are in [Methods](../../METHODS.md).
