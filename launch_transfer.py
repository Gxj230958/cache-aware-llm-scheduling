"""Calibrate and evaluate Qwen3-1.7B on the four retained workloads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="../.cache/models/Qwen3-1.7B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cards", type=int, nargs=2, default=[4, 5])
    parser.add_argument("--cpus", nargs=2, default=["48-53", "54-59"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    calibration = args.output / f"card{args.cards[0]}"

    def worker(index):
        card = args.cards[index]
        root = args.output / f"card{card}"
        if index == 0:
            settings = ["--calibrate", "--tune-dlpm"]
            initial = "results/formal/costs.json"
            traces = ["mixed", "burst"]
        else:
            while not (calibration / "dlpm-quantum.json").exists():
                if (calibration / "failed").exists():
                    return 1
                time.sleep(2)
            settings = ["--quantum-file", str(calibration / "dlpm-quantum.json")]
            initial = str(calibration / "costs.json")
            traces = ["shared", "rejoin"]
        command = [
            "bash",
            "run_on_card.sh",
            str(card),
            args.cpus[index],
            "run_attribution.py",
            "--card",
            str(card),
            "--model",
            args.model,
            "--output",
            str(root),
            "--coefficients",
            initial,
            "--seed",
            str(index * 3),
            "--traces",
            *(f"workloads/{w}.json" for w in traces),
            "--policies",
            "equal_tenant",
            "weighted_tenant",
            "equal_system",
            "weighted_system",
            "profiled",
            "compute",
            "dlpm",
            *settings,
        ]
        with (args.output / f"card{card}.log").open("a") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode and index == 0:
            calibration.mkdir(exist_ok=True)
            (calibration / "failed").touch()
        return result.returncode

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(worker, range(2)))
    if any(outcomes):
        raise SystemExit(str(outcomes))


if __name__ == "__main__":
    main()
