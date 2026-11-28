# Who pays for a shared inference batch?

**Xingjian Guo**  ·  Independent research  ·  November 2026

On Qwen3-4B, a change in how tenants share fixed batch cost cut the largest mixed-length service gap from **2.55 to 1.22 seconds**. Assigning rematerialization to a separate system account brought the gap to **1.15 seconds**, close to profiled virtual token counting (VTC) at **1.15 seconds**. The original mixed-length stream had been the largest regression of executed-work accounting.

Across eight matched seeds and four prefix/arrival conditions, phase-weighted accounting with system replay changed the maximum independent service gap by **−13.4% [−16.7, −9.7]** and generated-token throughput by **−1.6% [−3.0, −0.3]** relative to profiled VTC. The largest reduction occurred with shared prefixes and burst arrivals, **−37.0% [−42.8, −31.2]**. Brackets give paired 95% bootstrap intervals.

The implementation extends vLLM Ascend’s single-worker scheduler. The evaluation includes **337 Qwen3-4B policy runs and 28 Qwen3-1.7B policy runs**, covering 6,864 timed requests. Independently timed single-request executions and preemption replays supply a reference for every scheduled query shape.

## Where the mixed-length regression came from

A dynamic batch may run a 64-token prefill chunk for one tenant and one decode query for another. The fitted Qwen3-4B model spends about 34 ms on fixed dispatch per batch. Dividing that term equally charges both requests a similar amount, even when they perform different work. On three archived mixed-length runs, fixed dispatch represented **94.9%** of predicted cost. Only **2.39%** of predicted cost covered work below the request’s previous high-water mark.

![Batch-cost composition and mixed-length ablation](results/attribution-summary/figures/mixed-mechanism.png)

**Figure 1.** Left, median fixed-dispatch share over three archived Qwen3-4B runs per workload. Right, four live policies on the same original mixed-length stream. The dashed line is profiled VTC. The accounting labels give the launch rule and the recipient of replay cost.

The ablation crosses two decisions. Equal and phase-weighted rules split the same fixed batch cost. Phase weights use separately calibrated prefill and decode coefficients. The tenant-replay rule bills all executed work to that tenant. The system-replay rule transfers only the already available portion of a re-executed chunk to the system account. Both rules reserve service using the live cached prefix before admission. All four arms conserve total predicted batch cost.

| Launch / replay | Service gap (s) | Output tok/s | P95 TTFT (s) | Worst tenant slowdown |
|---|---:|---:|---:|---:|
| Profiled VTC | 1.15 | 148.5 | 4.43 | 3.17× |
| Equal / tenant | 2.55 | 146.5 | 4.26 | 2.86× |
| Equal / system | 2.93 | 151.8 | 3.89 | 2.82× |
| Phase / tenant | 1.22 | 152.9 | 4.17 | 3.00× |
| Phase / system | 1.15 | 153.1 | 4.24 | 2.94× |

System replay alone changed the mixed-length gap by +15.0%. Phase weighting with tenant replay changed it by −52.1%. Each entry is a single same-card comparison on this stream.

## Prefix reuse changes the outcome

Each of eight seeds supplies the same sixteen requests to four conditions. Two controls independently toggle document-prefix reuse and burst arrivals. In the shared condition, two of four tenants have a stable document prefix primed before timed arrivals. Private prompts have distinct leading markers. Tenant roles rotate across seeds. Each seed stays on one physical card across all policies. The primary outcome credits each executed query with the measured time of exactly matching isolated execution. The maximum gap is measured only while both tenants are continuously backlogged.

![Paired service gap and throughput effects](results/attribution-summary/figures/paired-effects.png)

**Figure 2.** Phase-weighted accounting with system replay compared with profiled VTC and the equal-launch, tenant-replay control. Dots show means across eight seeds. Whiskers show seed-block percentile intervals. A lower service gap and higher throughput favor the combined policy.

| Prefix / arrivals | Service gap vs. profiled VTC | Throughput vs. profiled VTC |
|---|---:|---:|
| Private / staggered | +3.6% [−4.1, +13.5] | +0.5% [−1.3, +2.4] |
| Private / burst | +2.2% [+0.0, +5.5] | −0.9% [−1.6, −0.3] |
| Shared / staggered | −22.6% [−28.4, −16.5] | −5.3% [−9.7, −1.5] |
| Shared / burst | −37.0% [−42.8, −31.2] | −0.6% [−2.0, +1.0] |
| Four-cell mean | −13.4% [−16.7, −9.7] | −1.6% [−3.0, −0.3] |

Enabling prefix reuse changed the relative service-gap effect by **-32.7 percentage points** averaged over arrival patterns (95% interval -37.6 to -28.3). The comparison holds tenant, prompt length and output budget fixed within each request.

## Fairness, throughput and latency

All entries compare the same combined policy against the named reference. Differences are first paired within a seed and condition. Each of the eight seeds then contributes one four-condition mean.

| Reference | Service gap | Throughput | P95 TTFT | Worst tenant slowdown |
|---|---:|---:|---:|---:|
| FCFS | −67.3% [−69.4, −65.5] | +1.1% | −17.0% | −16.7% |
| Token VTC | −19.2% [−25.6, −12.4] | −3.1% | −6.8% | +0.8% |
| Profiled VTC | −13.4% [−16.7, −9.7] | −1.6% | +2.1% | −0.5% |
| DLPM | −25.1% [−39.4, −10.0] | −0.8% | −23.2% | −6.4% |
| Original compute | −7.0% [−14.9, +0.3] | −1.1% | −4.1% | −0.6% |
| Equal / tenant | −7.8% [−17.7, +0.3] | −0.9% | −4.9% | −1.9% |

Against the original executed-work policy, the mean change in gap was −7.0% [−14.9, +0.3]. Against the four-arm equal/tenant control it was −7.8% [−17.7, +0.3]. Both intervals span zero. Phase weighting has a clear effect on the original mixed-length case, while its advantage over the previous scheduler across all paired streams is less certain. Relative to profiled VTC, P95 TTFT changed by +2.1% [−0.6, +4.7] and worst-user slowdown by −0.5% [−1.5, +0.7].

DLPM ranks eligible waiting requests by live cached-prefix length. It spends one deficit unit per uncached extend token at admission and two per generated output token. The single-worker port keeps running requests under vLLM’s continuous batching. The frozen quantum was selected on the calibration workload for each model. [DLPM algorithm](https://arxiv.org/html/2501.14312v1)

## Cross-model transfer

![Two-model service gap on four original workloads](results/attribution-summary/figures/cross-model.png)

**Figure 3.** Maximum service gap for each policy relative to profiled VTC on the same model and stream. Each cell is a single live policy run, evaluated against same-device isolated references. The 1.7B model uses its own dispatch and phase coefficients.

On the original Qwen3-1.7B mixed-length stream, the equal/tenant gap was 1.25 s. Phase weighting alone increased it to 1.71 s. The combined phase/system gap was 1.20 s and profiled VTC reached 1.09 s. The 4B rejoin stream shows the cost of changing the two rules together. Its equal/tenant gap was 2.16 s and its phase/system gap was 2.84 s.

## BurstGPT arrivals at two loads

The external stream preserves the arrival offsets and lengths of 16 consecutive eligible BurstGPT requests spanning 97 s, with 5,495 requested output tokens. Prompt contents and four round-robin tenants are reconstructed. This is a check on measured arrival and length structure. [BurstGPT trace and schema](https://github.com/HPMLL/BurstGPT)

| BurstGPT policy | Service gap (s) | Output tok/s | P95 TTFT (s) | Worst slowdown |
|---|---:|---:|---:|---:|
| FCFS | 4.03 | 47.0 | 0.73 | 1.08× |
| Token VTC | 3.83 | 47.0 | 0.72 | 1.06× |
| Profiled VTC | 3.83 | 47.0 | 0.71 | 1.08× |
| DLPM | 3.93 | 47.1 | 0.72 | 1.08× |
| Original compute | 4.03 | 47.1 | 0.72 | 1.06× |
| Equal / tenant | 3.86 | 47.0 | 0.72 | 1.07× |
| Equal / system | 3.69 | 46.9 | 0.73 | 1.08× |
| Phase / tenant | 3.77 | 46.9 | 0.73 | 1.07× |
| Phase / system | 3.86 | 47.0 | 0.73 | 1.08× |

A separate load-sensitivity run divides each arrival offset by eight, reducing the arrival span to 12.125 s with identical requests and output budgets. The two loads use separate devices, with all policies sharing one device within a load. The native-rate phase/system run peaked at 5 outstanding requests, versus 11 in the accelerated check. The engine has eight running slots.

| 8× arrival rate | Service gap (s) | Output tok/s | P95 TTFT (s) | Worst slowdown |
|---|---:|---:|---:|---:|
| Profiled VTC | 28.15 | 125.4 | 3.58 | 6.09× |
| DLPM | 24.75 | 115.9 | 6.31 | 5.95× |
| Equal / tenant | 28.22 | 124.6 | 3.59 | 6.08× |
| Phase / system | 28.15 | 120.8 | 3.88 | 6.57× |

Under the accelerated arrival stream, the phase/system and profiled-VTC gaps were 28.15 s and 28.15 s. Throughput changed by −3.7%. DLPM achieved the smallest gap among these four policies and the highest P95 time to first token. The synthetic shared-prefix advantage does not carry over to this reconstructed private-prompt window.

## Measurement and limitations

All workers use one Ascend 910B2C for inference. The 4B pilot completed the identical 32-request FCFS stream in 6.84 s alone and a median of 6.63 s over eight simultaneous single-card workers. Each policy trial starts from a drained model and fresh accounting state, receives a full workload warmup, and uses the same cache reset and prefix priming. Frozen coefficients are calibrated separately from evaluation requests.

The primary gap values physical work performed on behalf of each tenant. P95 time to first token and worst mean slowdown measure how users experience that allocation. The two objectives can favor different policies. Dense Qwen models, local KV caching, fixed output lengths, equal tenant weights and one host bound the hardware evidence. Each seed is tied to a card. The paired intervals therefore include variation across both traces and their assigned devices. Cell-specific and secondary-comparator intervals are unadjusted. The BurstGPT stream has reconstructed tenants and offers one descriptive external check.

The complete artifacts include [per-run 4B measurements](results/attribution-summary/4b/runs.csv), [paired uncertainty estimates](results/attribution-summary/4b/paired.csv), [factor contrasts](results/attribution-summary/4b/factor_effects.csv), [1.7B measurements](results/attribution-summary/17b/runs.csv) and [raw timing and replay archives](results/archives). The [methods and run commands](METHODS.md) specify the workload construction and accounting rules. The [original four-workload study](HISTORICAL.md) reports three independent process repetitions per baseline.
