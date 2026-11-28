"""Create matched prefix-by-burst workloads and a timestamped BurstGPT slice."""

import argparse
import csv
import json
import random
from pathlib import Path


def paired(seed, root):
    rng = random.Random(4817 + seed)
    bank = json.loads((root / "mixed.json").read_text())["requests"]
    bank = [r["prompt_token_ids"] for r in bank]
    rng.shuffle(bank)
    # Every length and output budget appears equally often at every seed and factor level.
    lengths = [256, 1024, 384, 768]
    budgets = [16, 32, 24, 48]
    jobs = []
    for i in range(16):
        u, n = i % 4, i // 4
        role = (u + seed) % 4
        jitter = rng.random() * 0.08
        # Distinct markers prevent accidental cross-request sharing in the cold condition.
        jobs.append((u, n, role, jitter))
    for shared in (0, 1):
        for burst in (0, 1):
            rows = []
            for u, n, role, jitter in jobs:
                i = n * 4 + u
                reused = bool(shared and (u + seed // 4) % 4 in (0, 2))
                j = u if reused else i
                length = lengths[role]
                base = bank[j]
                prefix = [18000 + j] + (base * ((length // len(base)) + 1))[
                    : length - 33
                ]
                suffix = [20000 + i] + bank[15 - i][-31:]
                rows.append(
                    dict(
                        request_id=f"s{seed}-u{u}-{n}",
                        user=str(u),
                        weight=1.0,
                        arrival=(float(n // 2) * 0.60 if burst else 0.20 * n + jitter),
                        prompt_token_ids=prefix + suffix,
                        max_tokens=budgets[role],
                        shared_prefix=reused,
                    )
                )
            yield (
                f"s{seed}-p{shared}b{burst}",
                dict(
                    seed=seed,
                    shared=shared,
                    burst=burst,
                    source="SQuAD 2.0 tokenized evaluation partition; fixed-length document replay",
                    requests=sorted(rows, key=lambda r: r["arrival"]),
                ),
            )


def external(path):
    # Earliest contiguous group of 16 successful, model-length-compatible requests in 120 s.
    window = []
    with path.open() as handle:
        for index, record in enumerate(csv.DictReader(handle)):
            q, k = int(record["Request tokens"]), int(record["Response tokens"])
            if not (q > 0 and k > 0 and q + k <= 2048):
                window = []
                continue
            t = int(record["Timestamp"])
            window = [row for row in window if t - row[1] <= 120]
            window.append((index, t, q, k))
            if len(window) == 16:
                break
    if len(window) != 16:
        raise ValueError("Slice contains no eligible contiguous window")
    rows = []
    for i, (row, t, q, k) in enumerate(window):
        rng = random.Random(54001 + row)
        rows.append(
            dict(
                request_id=f"burstgpt-{row}",
                user=str(i % 4),
                weight=1.0,
                arrival=float(t - window[0][1]),
                prompt_token_ids=rng.choices(range(100, 16000), k=q),
                max_tokens=k,
                shared_prefix=False,
                source_row=row,
                source_timestamp_s=t,
            )
        )
    return dict(
        source="https://github.com/HPMLL/BurstGPT/blob/main/data/BurstGPT_1.csv",
        license="CC BY 4.0",
        attribution="Yuxin Wang et al., BurstGPT (KDD 2025)",
        reconstruction="Original arrival offsets and token counts. Four round-robin tenants and synthetic prompt IDs.",
        requests=rows,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("workloads"))
    parser.add_argument("--burstgpt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in range(8):
        for name, trace in paired(seed, args.root):
            (args.output / f"{name}.json").write_text(
                json.dumps(trace, separators=(",", ":")) + "\n"
            )
    if args.burstgpt:
        observed = external(args.burstgpt)
        (args.output / "burstgpt.json").write_text(
            json.dumps(observed, separators=(",", ":")) + "\n"
        )
        stressed = observed | {
            "arrival_rate_multiplier": 8,
            "requests": [
                r | {"arrival": r["arrival"] / 8} for r in observed["requests"]
            ],
        }
        (args.output / "burstgpt-8x.json").write_text(
            json.dumps(stressed, separators=(",", ":")) + "\n"
        )


if __name__ == "__main__":
    main()
