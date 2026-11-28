"""Run single-card paired comparisons with a drained, warm, resident model."""

import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from vllm import SamplingParams

from evaluate import shape
from experiment import create_engine, run_trial


def batches(directory):
    with (directory / "service.jsonl").open() as f:
        for line in f:
            yield json.loads(line)


def replay_rows(trace, runs, reference):
    originals = {r["request_id"]: r for r in trace["requests"]}
    known = {
        shape(w)
        for b in batches(reference)
        for w in b["work"]
        if w["user"] in {r["user"] for r in originals.values()}
    }
    variants = {}
    for run in runs:
        paths, cuts = defaultdict(list), defaultdict(list)
        for b in batches(run):
            for w in b["work"]:
                if w["logical_request_id"] in originals:
                    paths[w["logical_request_id"]].append(shape(w))
            for event in b["preemptions"]:
                cuts[event["logical_request_id"]].append(event["computed_tokens"])
        for rid, shapes in paths.items():
            key = (rid, shapes[0][1], tuple(cuts[rid]))
            variants[key] = set(shapes) - known
    missing = set().union(*variants.values())
    rows = []
    while missing:
        key = max(variants, key=lambda k: len(variants[k] & missing))
        rid, cached, points = key
        rows.append(
            originals[rid]
            | dict(
                request_id=f"replay-{len(rows)}-{rid}",
                arrival=0.0,
                original_request_id=rid,
                reference_preemptions=points,
                reference_cached_tokens=cached,
            )
        )
        missing -= variants[key]
    return rows


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--coefficients", type=Path, required=True)
    parser.add_argument("--traces", nargs="+", type=Path, required=True)
    parser.add_argument("--policies", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--card", type=int, required=True)
    parser.add_argument("--quantum", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--pilot-group", type=Path)
    parser.add_argument("--pilot-workers", type=int)
    parser.add_argument("--solo-pilot", type=Path)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--tune-dlpm", action="store_true")
    parser.add_argument("--quantum-file", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cal = json.loads(args.coefficients.read_text())
    co, pr = cal["coefficients"], cal["profiled_coefficients"]
    started = time.perf_counter()
    llm = create_engine(
        SimpleNamespace(model=args.model, accounting="fcfs", quantum=args.quantum),
        args.output / "engine.jsonl",
        co,
        pr,
        "trial_scheduler.TrialScheduler",
    )
    initialization = time.perf_counter() - started
    projection = await llm.collective_rpc("warmup_output_projection")

    async def run(
        trace,
        path,
        directory,
        mode,
        isolated=False,
        replay=False,
        quantum=None,
        before_measure=None,
    ):
        if (directory / "requests.json").is_file():
            saved = json.loads((directory / "requests.json").read_text())["config"]
            expected = dict(
                requests=str(path),
                model=args.model,
                accounting=mode,
                isolated=isolated,
                replay=replay,
                quantum=quantum or args.quantum,
                card=args.card,
                coefficients=str(args.coefficients),
            )
            if any(saved[k] != v for k, v in expected.items()):
                raise ValueError(f"Run settings differ at {directory}")
            return
        if directory.exists():
            directory.rename(
                directory.with_name(directory.name + f".incomplete-{time.time_ns()}")
            )
        directory.mkdir(parents=True)
        params = dict(
            accounting=mode,
            quantum=quantum or args.quantum,
            coefficients=co,
            profiled_coefficients=pr,
            log=str((directory / "service.jsonl").resolve()),
            replay=replay,
        )
        async for _ in llm.generate(
            {"prompt_token_ids": [29]},
            SamplingParams(
                temperature=0,
                max_tokens=1,
                extra_args={"fair_user": "warmup-control", "trial": params},
            ),
            f"control-{directory.name}",
        ):
            pass
        if not await llm.reset_prefix_cache():
            raise RuntimeError("Cache reset failed at trial boundary")
        cfg = SimpleNamespace(
            model=args.model,
            accounting=mode,
            quantum=params["quantum"],
            workload=trace,
            coefficients=args.coefficients,
            requests=path,
            isolated=isolated,
            replay=replay,
            repeat=args.seed,
            card=args.card,
            output=directory,
        )
        print(f"START {directory}", flush=True)
        await run_trial(llm, cfg, co, pr, initialization, projection, before_measure)
        data = json.loads((directory / "requests.json").read_text())
        expected = json.loads(path.read_text())["requests"]
        if {r["logical_request_id"]: r["output_tokens"] for r in data["requests"]} != {
            r["request_id"]: r["max_tokens"] for r in expected
        }:
            raise ValueError(f"Incomplete generation in {directory}")

    try:
        if args.pilot_group:

            async def barrier():
                args.pilot_group.mkdir(parents=True, exist_ok=True)
                (args.pilot_group / f"card-{args.card}.ready").touch()
                while len(list(args.pilot_group.glob("*.ready"))) < args.pilot_workers:
                    await asyncio.sleep(0.1)

            await run(
                "mixed",
                Path("workloads/mixed.json"),
                args.output / "parallel-fcfs",
                "fcfs",
                before_measure=barrier,
            )
            pilot = json.loads(
                (args.output / "parallel-fcfs/requests.json").read_text()
            )
            (args.pilot_group / f"card-{args.card}.seconds").write_text(
                str(pilot["elapsed_s"])
            )
            if args.solo_pilot:
                from statistics import median

                while (
                    len(list(args.pilot_group.glob("*.seconds"))) < args.pilot_workers
                ):
                    await asyncio.sleep(0.2)
                durations = [
                    float(p.read_text())
                    for p in sorted(args.pilot_group.glob("*.seconds"))
                ]
                solo = json.loads(args.solo_pilot.read_text())["elapsed_s"]
                if max(durations[0], median(durations)) > 1.10 * solo:
                    raise RuntimeError(
                        f"Parallel FCFS pilot exceeds 10% host-interference limit: {durations}, solo {solo}"
                    )
        if args.calibrate:
            logs = []
            for repeat in range(3):
                target = args.output / f"calibration-{repeat}"
                await run(
                    "calibration", Path("workloads/calibration.json"), target, "fcfs"
                )
                logs.append(str(target / "service.jsonl"))
            fitted = args.output / "costs.json"
            subprocess.run(
                [sys.executable, "fit_cost.py", *logs, "--output", str(fitted)],
                check=True,
            )
            cal = json.loads(fitted.read_text())
            co, pr = cal["coefficients"], cal["profiled_coefficients"]
            args.coefficients = fitted
        if args.tune_dlpm:
            # Equal opportunity for the three quanta; only disjoint calibration data enter the choice.
            runs = []
            for q in (64, 256, 1024):
                target = args.output / f"dlpm-q{q}"
                await run(
                    "calibration",
                    Path("workloads/calibration.json"),
                    target,
                    "dlpm",
                    quantum=q,
                )
                result = json.loads((target / "requests.json").read_text())
                runs.append((result["elapsed_s"], q))
            args.quantum = min(runs)[1]
            (args.output / "dlpm-quantum.json").write_text(
                json.dumps(
                    {
                        "quantum": args.quantum,
                        "elapsed_s": dict((q, t) for t, q in runs),
                    }
                )
                + "\n"
            )
        for n, path in enumerate(args.traces):
            name = path.stem
            group = args.output / name
            group.mkdir(exist_ok=True)
            policies = args.policies.copy()
            shift = (args.seed + n) % len(policies)
            policies = policies[shift:] + policies[:shift]
            runs = []
            for policy in policies:
                mode, _, q = policy.partition("@")
                if mode == "dlpm" and args.quantum_file:
                    while not args.quantum_file.exists():
                        await asyncio.sleep(1)
                    q = str(json.loads(args.quantum_file.read_text())["quantum"])
                runs.append(group / policy)
                await run(name, path, runs[-1], mode, quantum=int(q) if q else None)
            if args.timing_only:
                continue
            reference = group / "isolated"
            await run(name, path, reference, "fcfs", True)
            refs = [reference]
            trace = json.loads(path.read_text())
            rows = replay_rows(trace, runs, reference)
            if rows:
                replay = group / "trajectories.json"
                replay.write_text(
                    json.dumps({"requests": rows}, separators=(",", ":")) + "\n"
                )
                await run(name, replay, group / "replay", "fcfs", True, True)
                refs.append(group / "replay")
            subprocess.run(
                [
                    sys.executable,
                    "evaluate.py",
                    "--reference",
                    *map(str, refs),
                    "--runs",
                    *map(str, runs),
                    "--output",
                    str(group / "evaluation.json"),
                ],
                check=True,
            )
    finally:
        llm.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
