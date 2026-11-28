# Executed compute service with cached and chunked inference

## Service accounting

Each request carries a user identifier and weight in `SamplingParams.extra_args`. For an executed chunk containing `q` query tokens after `c` context tokens, the scheduler charges

```text
launch_ms / requests_in_batch
    + token_ms * q
    + attention_pair_ms * (q*c + q*(q+1)/2)
    + decode_token_ms * decode_queries
```

`decode_queries` counts queries beyond the original prompt. Cached prefix tokens do not require projections or MLP execution, but remain attention keys. Recomputed tokens after preemption receive the same executed-work charge as other queries. The batch overhead is divided once among requests that execute in the batch. Nonnegative least squares fits the four coefficients to separately measured calibration batches.

Each user has a virtual service counter, incremented by charged service divided by weight. Queue construction reserves estimated service as requests are selected, so multiple requests from one user do not all receive the same priority. A returning user starts no earlier than the current service floor. When running slots are full, admission may preempt a request belonging to an overrepresented user to admit a waiting user below its weighted share. The worker removes the preempted request from its persistent batch before resumption.

## Controlled policies

All comparisons use the same public Qwen3-4B checkpoint, prefix cache, chunked prefill configuration, operator implementation, arrival schedule and output-token limits. FCFS retains the underlying queue order. The three service-based policies share virtual counters, reservations and admission mechanics, differing in what they charge:

| Policy | Charged service |
|---|---|
| Token VTC | Logical input tokens plus twice generated output tokens |
| Profiled VTC | Logical prefill and decode queries, weighted by separately fitted execution coefficients |
| Executed work | Actual query/context work, including cache reuse, recomputation and shared batch overhead |

Both logical policies charge the cached prompt once and avoid charging recomputation again. Token VTC charges every generated output, including the first output produced by prefill: a completed request with `P` input tokens and `N` outputs costs `P + 2*N`. Profiled VTC uses separately fitted query costs, so its corresponding count is `P` prefill queries and `N-1` decode queries. The first output's work is included in prefill execution. The implementations adapt the VTC virtual-service framework to this engine's cache and chunk scheduling; they are controlled accounting comparisons within a shared admission implementation.

## Workloads and runtime

The model uses BF16, greedy decoding with fixed output-token limits, maximum context length 2,048, at most eight running requests, a 512-token batch budget and 64-token long-prefill chunks. The synchronous engine uses an asynchronous client to submit requests independently of completion. `VLLM_BATCH_INVARIANT=1` selects the public Triton batch-invariant matrix kernels in this installation; the remaining operators use the supported Ascend runtime. Compilation and warmup precede the measured workload; client elapsed time includes queueing, scheduling and request execution.

Each workload contains four equal-weight users with eight requests each. Output-token limits are 16, 32, 24 and 48 tokens by user. Prompts come from public SQuAD 2.0 documents and questions. The first 16 source articles form calibration data; remaining articles form evaluation data. Actual token IDs, document titles and arrival times are retained in `workloads/`.

| Workload | Arrival and cache structure |
|---|---|
| Shared | Even-numbered users reuse document prefixes; requests arrive every 25 ms |
| Mixed | Request-specific documents and mixed prompt/output lengths, every 25 ms |
| Burst | Four requests per user arrive at zero, four at 500 ms; shared prefixes for even-numbered users |
| Rejoin | User zero first submits two requests, then returns at 2.1–2.35 s; other users follow the 25 ms pattern |

Each engine first warms total query counts 1–512 with the official `compile_sizes` interface and output-projection batch sizes 1–8 through a worker extension. These ranges cover the matrix specializations admitted by the fixed batch budget and running-request limit. Later independent processes reuse the on-disk kernel cache. Engine initialization including query warmup, output-projection warmup, and workload warmup are recorded separately from measured requests.

Before each measured workload, the prefix cache is reset and the designated shared prefixes are primed. A complete warmup workload precedes this reset. Calibration and each policy/repetition run in independent processes. Three calibration runs produce one fixed coefficient file before policy evaluation. Main results contain three independent runs per policy and workload in an exclusive measurement window.

## Independent service reference

Separate processes execute the same requests one at a time. Each recorded reference batch contains one request, and its duration spans scheduler dispatch to model-output return. A reference shape is the exact tuple `(query_tokens, context_tokens, prompt_tokens)`. The evaluator uses the median independently measured duration for that shape to value every batch member in a policy run. Token counters have weighted-token units; profiled and executed-work counters have estimated-millisecond units. The reported fairness metric uses independent reference milliseconds for all policies, with user weights dimensionless. This reference does not use the scheduler's fitted coefficients.

Preemption can create recomputation chunks absent from uninterrupted isolated execution. `build_replay.py` gathers each observed request's initial cache position and complete ordered preemption points across all policy runs. `ReferenceScheduler` replays each distinct trajectory through real model execution in isolation, resetting and priming its initial prefix cache. Ordinary isolated runs and these replay runs jointly form the reference table. Evaluation requires a measured reference for every executed shape.

For a pair of users, the fairness metric tracks the absolute difference in their independently valued service increments, divided by user weights, during each continuously backlogged overlap interval. It reports the maximum at batch-completion samples. A third user's arrival preserves an existing pair's interval; an actual idle period ends it. Per-user service totals are retained separately. Slowdown divides each request's shared-service latency by its median uninterrupted isolated latency, then averages by user. Throughput counts completed output tokens over measured client elapsed time; P95 first-token latency includes queueing.

## Research context and scope

[VTC](https://danyangzhuo.com/papers/OSDI24-VTC.pdf) already supports configurable and measured cost functions and tracks service with virtual counters. This project studies joint accounting for prefix reuse, executed chunks, decode contexts and dynamic-batch overhead in a concrete Ascend engine. Its preemptive admission implementation and independent-reference experiments do not inherit VTC's nonpreemptive theoretical bound.

The study uses one dense model, one host, equal weights in measured workloads and local prefix caching. Unequal weights are exercised by the unit tests. The isolated reference assigns a reproducible service value to work; it is not a decomposition of simultaneous physical NPU time. The fixed cost model approximates changing batch efficiency. Output-token limits control generated work, and evaluation concerns scheduling behavior rather than answer quality. Remote KV transfer and speculative decoding are outside the implemented workload.

## Batch-cost attribution experiment

The physical batch model sums a fixed dispatch term, an executed-query term, a query–context attention term and a decode-query term. Each query belongs to either prefill or decode according to its position relative to the end of the prompt. Cached positions below the executed context contribute keys to attention. They contribute zero executed queries. On the archived Qwen3-4B calibration the fitted attention coefficient is zero.

The four ablation arms share one batch model, admission rule, cache probe and reservation procedure. **Equal** divides the dispatch term by the number of requests in the batch. **Phase-weighted** divides it proportionally to the request's executed prefill and decode counts weighted by the independently fitted profiled-VTC coefficients. Both allocations conserve total predicted physical batch cost.

**Tenant replay** assigns all executed cost to the request's tenant. **System replay** uses the largest logical position previously available to this request. Within a chunk starting at position c, the replay length is the intersection of the executed interval with positions below that high-water mark. The replay account receives its exact variable cost, including attention at its original context, and the fraction of this request's launch share corresponding to its phase-weighted replay work. The tenant receives the remainder. Work still present in the prefix cache generates zero replay charge. The high-water mark survives preemption and is discarded when the request departs. The physical total is the sum of both accounts.

The admission prediction for the four experimental arms probes vLLM's live local prefix cache before estimating the next bounded chunk. Reservations use the same attribution function as committed service. The original executed-work scheduler retains its original queue predictor. Comparing the two equal/tenant implementations therefore measures a separate prediction change. The four-arm comparison holds that change fixed.

The single-worker DLPM comparator chooses requests with the longest live matched prefix among tenants with positive deficit. It replenishes nonpositive counters when every waiting tenant has depleted its balance. Admission debits one unit per uncached extend token, followed by two units per generated output token. Only the requests that the engine actually admits commit their provisional counters. Running requests follow vLLM's chunked continuous batching. DLPM uses its own admission mechanism. Each model selects one quantum from 64, 256 and 1,024 using elapsed time on the disjoint calibration stream. The comparator implements the local algorithm in the engine configuration studied here. [Locality-aware Fair Scheduling in LLM Serving, Algorithm 1](https://arxiv.org/html/2501.14312v1)

## Paired traces and experimental unit

Eight seeds each define sixteen requests across four tenants. Private and shared-prefix conditions preserve every request's tenant, prompt length and output budget. Sharing enables document-prefix reuse for two tenants. The long-document and cacheable assignments rotate across seeds. Arrival timing varies independently between a staggered stream and two bursts. The four cells therefore have identical length vectors within a seed. Each seed is assigned a separate Ascend 910B2C, and every policy for that seed runs on that card. Policy and cell orders vary across cards. The four original 32-request streams provide a separate workload comparison.

Each worker uses six CPU cores on the NUMA node local to its NPU, four OpenMP threads and one OpenBLAS thread. An eight-worker FCFS timing probe starts the measured interval at a common barrier and compares the median and same-card elapsed times with the solo run.

A resident model warms the same total query sizes 1–512 and output-projection sizes 1–8 as the original study. Before each trial, the engine drains, resets virtual service, deficit counters, replay positions, the service log and the prefix cache, then runs a full workload warmup. It resets the cache again and primes the same declared prefixes before the timed trial. The same four-tenant stream executes in isolation on the same device. Additional single-request trajectories reproduce observed preemption positions and initial cached context for missing query/context/prompt shapes. Evaluation requires an exact match for every charged shape and preserves independent per-request isolated latency. The physical evaluator credits each executed query, including work performed after preemption, to the tenant whose request executed it under every policy.

The primary endpoint is the maximum independent service gap within overlapping continuous backlog intervals. Throughput, P95 time to first token, worst mean tenant slowdown and recomputation characterize the tradeoff. For a given metric and cell, the percent change is 100 times the policy value divided by the reference value, minus 100. Each seed contributes one paired effect. The all-cell estimate first averages the four effects within a seed and then averages across the eight seeds. Percentile intervals use 20,000 resamples of the eight seed blocks and a fixed random seed of 41617. The intervals describe variation across the sampled traces and assigned cards. The descriptive original-stream and cross-model comparisons each have one timed run per policy and condition.

The external workload uses the earliest consecutive group of sixteen feasible, successful requests within a 120-second window in the first BurstGPT CSV. It preserves original timestamps and both token counts. Prompt IDs are reconstructed independently, and tenant IDs cycle across four clients. A separate load-sensitivity check divides the original arrival offsets by eight while keeping every request and output budget fixed. The native-rate trace and the accelerated trace each use one fixed device across policies. The trace contains length and arrival information without the original prompt contents or tenant identities. [BurstGPT dataset and schema](https://github.com/HPMLL/BurstGPT)

The prespecified combined policy uses phase-weighted launch shares and a system replay account. Profiled VTC is the primary external comparator. The equal-launch, tenant-replay arm is the within-design control. The other baseline and cell-specific intervals describe the mechanism and use unadjusted 95% intervals.

## Running the attribution study

After applying the scheduler patch and installing the runtime above, the commands below run the eight matched 4B streams and the four original 1.7B streams. Each command expects the local public checkpoint directories shown and an idle set of the specified devices. The two launches may be run sequentially. Calibration and replay logs are retained beside the policy runs.

```bash
bash run_on_card.sh 0 0-5 experiment.py --model ../.cache/models/Qwen3-4B \
  --workload mixed --requests workloads/mixed.json --accounting fcfs \
  --coefficients results/formal/costs.json --output results/solo-fcfs
.venv/bin/python launch_study.py --output results/attribution4b --pilot \
  --solo-pilot results/solo-fcfs/requests.json
bash run_on_card.sh 0 0-5 run_attribution.py --card 0 --model ../.cache/models/Qwen3-4B \
  --output results/attribution4b/card0 --coefficients results/formal/costs.json --quantum 256 \
  --traces workloads/paired/burstgpt-8x.json --policies profiled equal_tenant weighted_system dlpm
.venv/bin/python launch_transfer.py --output results/attribution17b
.venv/bin/python summarize_attribution.py --root results/attribution4b \
  --output results/attribution-summary/4b --paired
.venv/bin/python summarize_attribution.py --root results/attribution17b \
  --output results/attribution-summary/17b
.venv/bin/python plot_attribution.py --summary results/attribution-summary/4b \
  --transfer results/attribution-summary/17b --output results/attribution-summary/figures
```

For a single-card reproduction of the mechanism experiment, select one workload and keep the coefficients and quantum fixed. Each `evaluation.json` records the shape coverage, every policy's service gap, latency, throughput and per-tenant slowdown.

```bash
bash run_on_card.sh 0 0-5 run_attribution.py --card 0 --model ../.cache/models/Qwen3-4B \
  --coefficients results/formal/costs.json --traces workloads/mixed.json \
  --policies equal_tenant weighted_tenant equal_system weighted_system profiled dlpm \
  --quantum 256 --output results/single-card
```
