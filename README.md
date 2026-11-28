# Cache-aware fair scheduling on Ascend

I changed how vLLM Ascend assigns service to tenants when requests share a batch or rebuild evicted KV state. On a mixed-length Qwen3-4B stream, the maximum gap between backlogged tenants fell from 2.55 to 1.15 s. Across eight paired seeds, the policy had a 13.4% smaller service gap and 1.55% lower throughput than profiled virtual token counting.

[English research report](REPORT.md) · [PDF](REPORT.pdf) · [Methods and reproduction](METHODS.md) · [Paired measurements](results/attribution-summary/4b/paired.csv)

![Paired policy effects](results/attribution-summary/figures/paired-effects.png)

## Experiment

The research scheduler extends vLLM Ascend with weighted virtual service, live prefix-aware reservations and separate accounting for new work and KV rematerialization. Four launch/replay attribution arms share the same physical batch-cost model. FCFS, token VTC, profiled VTC, the original executed-work policy and a single-worker DLPM port provide comparisons. Qwen3-4B and Qwen3-1.7B run using local prefix caching, chunked prefill and continuous batching on Ascend 910B2C.

The [traces](workloads/paired) cross document reuse and arrival bursts at fixed request lengths. A separate BurstGPT window retains the measured arrival offsets and token counts. Every policy run has a same-device isolated reference for every executed query/context/prompt shape. The [per-run 4B data](results/attribution-summary/4b/runs.csv), [1.7B transfer data](results/attribution-summary/17b/runs.csv) and [raw ledgers](results/archives) include the full set of outcomes. The [original study](HISTORICAL.md) retains the 48-run baseline.

## Running the scheduler

Use the [pinned Ascend runtime](configs/environment.json), the public [4B](configs/model_source.json) and [1.7B](configs/model_source_17b.json) checkpoints, and an idle 910B2C.

```bash
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-experiment.txt
git clone https://github.com/vllm-project/vllm-ascend.git upstream/vllm-ascend
git -C upstream/vllm-ascend checkout e18643f8a4d5bd9990727654318ad069ea0b56e2
git -C upstream/vllm-ascend apply ../../patches/compute_service.patch
source /usr/local/Ascend/cann/set_env.sh
COMPILE_CUSTOM_KERNELS=0 .venv/bin/python -m pip install --no-deps --no-build-isolation -e upstream/vllm-ascend
bash run_on_card.sh 0 0-5 -m pytest -q --confcutdir=upstream/vllm-ascend/tests/ut/core \
  upstream/vllm-ascend/tests/ut/core/test_compute_service.py \
  upstream/vllm-ascend/tests/ut/core/test_compute_service_scheduler.py test_evaluate.py test_paired_traces.py
```

The [experiment commands](METHODS.md#running-the-attribution-study) run the single-card attribution ablation or the full paired and transfer experiments. To regenerate tables from the archived executions, extract the archives at the repository root and run the two `summarize_attribution.py` commands in Methods. Source logs include real request timestamps, cache contexts, scheduled chunks and preemption positions.
