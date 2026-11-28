"""Distribute matched 910B traces, preserving one card for every policy on a trace."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="../.cache/models/Qwen3-4B")
    parser.add_argument("--coefficients", default="results/formal/costs.json")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--solo-pilot", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    originals = ["mixed", "shared", "burst", "rejoin"]
    arms = [
        "equal_tenant",
        "weighted_tenant",
        "equal_system",
        "weighted_system",
        "profiled",
        "compute",
        "fcfs",
        "token",
        "dlpm",
    ]

    def worker(card):
        root = args.output / f"card{card}"
        traces = [f"workloads/{originals[card]}.json"] if card < 4 else []
        traces += [
            f"workloads/paired/s{card}-p{(i // 2 + card // 2) % 2}b{(i + card) % 2}.json"
            for i in range(4)
        ]
        if card == 7:
            traces.append("workloads/paired/burstgpt.json")
        start = (card % 4) * 6 + (48 if card >= 4 else 0)
        cmd = [
            "bash",
            "run_on_card.sh",
            str(card),
            f"{start}-{start + 5}",
            "run_attribution.py",
            "--card",
            str(card),
            "--model",
            args.model,
            "--coefficients",
            args.coefficients,
            "--output",
            str(root),
            "--seed",
            str(card),
            "--traces",
            *traces,
            "--policies",
            *arms,
        ]
        if card == 0:
            cmd += ["--tune-dlpm"]
        else:
            cmd += ["--quantum-file", str(args.output / "card0/dlpm-quantum.json")]
        if args.pilot:
            cmd += ["--pilot-group", str(args.output / "pilot"), "--pilot-workers", "8"]
        if args.solo_pilot:
            cmd += ["--solo-pilot", str(args.solo_pilot)]
        with (args.output / f"card{card}.log").open("a", buffering=1) as log:
            return card, subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT
            ).returncode

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(8)))
    if any(code for _, code in results):
        raise SystemExit(str(results))


if __name__ == "__main__":
    main()
