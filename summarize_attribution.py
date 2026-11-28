"""Paired seed-level contrasts for the prefix-by-burst experiment."""

import argparse
import csv
import json
import math
from pathlib import Path
import re

import numpy as np

METRICS = (
    "max_backlogged_service_gap_ms",
    "output_tokens_per_s",
    "p95_ttft_s",
    "worst_user_slowdown",
)


def write_csv(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(root):
    rows = []
    for path in sorted(root.glob("card*/*/evaluation.json")):
        ev = json.loads(path.read_text())
        trace = path.parent.name
        matched = re.fullmatch(r"s(\d+)-p([01])b([01])", trace)
        seed, prefix, burst = (
            map(int, matched.groups()) if matched else (None, None, None)
        )
        for r in ev["runs"]:
            directory = Path(r["directory"])
            req = json.loads((directory / "requests.json").read_text())
            expected = json.loads(Path(req["config"]["requests"]).read_text())[
                "requests"
            ]
            completed = req["requests"]
            if {x["logical_request_id"]: x["output_tokens"] for x in completed} != {
                x["request_id"]: x["max_tokens"] for x in expected
            }:
                raise ValueError(f"Workload mismatch in {directory}")
            outstanding = peak = 0
            events = [(r["submitted_s"], 1) for r in completed] + [
                (r["finished_s"], -1) for r in completed
            ]
            for _, change in sorted(events):
                outstanding += change
                peak = max(peak, outstanding)
            recompute = 0
            system_ms = tenant_ms = 0.0
            metered = r["accounting"] in {
                "equal_tenant",
                "equal_system",
                "weighted_tenant",
                "weighted_system",
            }
            co = req["coefficients"]
            progress = {}
            num_batches = 0
            for line in (directory / "service.jsonl").read_text().splitlines():
                b = json.loads(line)
                if not b["work"] or b["work"][0]["user"].startswith("warmup"):
                    continue
                num_batches += 1
                physical = co["launch_ms"]
                charged = 0.0
                for w in b["work"]:
                    rid = w["logical_request_id"]
                    c, q = w["context_tokens"], w["query_tokens"]
                    overlap = max(0, min(q, progress.get(rid, 0) - c))
                    if "replay_tokens" in w:
                        assert w["replay_tokens"] == overlap
                        decode = q - min(q, max(0, w["prompt_tokens"] - c))
                        physical += (
                            co["token_ms"] * q
                            + co["decode_token_ms"] * decode
                            + co["attention_pair_ms"] * (q * c + q * (q + 1) / 2)
                        )
                        charged += w["tenant_ms"] + w["system_ms"]
                        system_ms += w["system_ms"]
                        tenant_ms += w["tenant_ms"]
                    recompute += overlap
                    progress[rid] = max(progress.get(rid, 0), c + q)
                if metered and not math.isclose(
                    physical, charged, rel_tol=1e-12, abs_tol=1e-10
                ):
                    raise ValueError(
                        f"Batch cost does not balance in {directory}, batch {b['batch']}"
                    )
            rows.append(
                dict(
                    trace=trace,
                    seed=seed,
                    prefix=prefix,
                    burst=burst,
                    card=req["config"]["card"],
                    policy=r["accounting"],
                    requests=len(completed),
                    peak_outstanding=peak,
                    output_tokens=sum(x["output_tokens"] for x in completed),
                    reference_shapes=ev["reference_shapes"],
                    worst_user_slowdown=max(r["mean_slowdown_by_user"].values()),
                    **{k: r[k] for k in METRICS[:-1]},
                    recomputed_tokens=recompute,
                    system_replay_ms=system_ms if metered else None,
                    tenant_charged_ms=tenant_ms if metered else None,
                    batches=num_batches,
                    max_submission_lateness_ms=1000
                    * max(x["submitted_s"] - x["arrival"] for x in completed),
                )
            )
    return rows


def contrasts(rows):
    rng = np.random.default_rng(41617)
    matched = [r for r in rows if r["seed"] is not None]
    if not matched:
        return []
    seeds = sorted({r["seed"] for r in matched})
    if seeds != list(range(8)):
        raise ValueError("The paired 4B analysis requires all eight trace seeds")
    idx = rng.integers(0, len(seeds), (20000, len(seeds)))
    by = {(r["seed"], r["prefix"], r["burst"], r["policy"]): r for r in matched}
    main = "weighted_system"
    comparisons = [
        (main, p)
        for p in (
            "fcfs",
            "token",
            "profiled",
            "compute",
            "dlpm",
            "equal_tenant",
            "equal_system",
            "weighted_tenant",
        )
    ]
    comparisons += [
        ("weighted_tenant", "equal_tenant"),
        ("equal_system", "equal_tenant"),
    ]
    result = []
    for a, b in comparisons:
        for metric in METRICS:
            for cells in [[(p, q)] for p in (0, 1) for q in (0, 1)] + [
                [(0, 0), (0, 1), (1, 0), (1, 1)]
            ]:
                delta = []
                relative = []
                for seed in seeds:
                    pairs = [
                        (by[seed, p, q, a][metric], by[seed, p, q, b][metric])
                        for p, q in cells
                    ]
                    delta.append(np.mean([x - y for x, y in pairs]))
                    relative.append(np.mean([100 * (x / y - 1) for x, y in pairs]))
                values = dict()
                for key, x in (("delta", delta), ("percent", relative)):
                    lo, hi = np.percentile(np.array(x)[idx].mean(axis=1), [2.5, 97.5])
                    values.update({key: np.mean(x), key + "_lo": lo, key + "_hi": hi})
                result.append(
                    dict(
                        policy=a,
                        reference=b,
                        metric=metric,
                        cell=("all" if len(cells) > 1 else "p%db%d" % cells[0]),
                        paired_seeds=len(seeds),
                        **values,
                    )
                )
    return result


def factor_effects(rows):
    """Within-seed changes in the policy contrast, expressed in percentage points."""
    lookup = {
        (r["seed"], r["prefix"], r["burst"], r["policy"]): r
        for r in rows
        if r["seed"] is not None
    }
    draws = np.random.default_rng(41617).integers(0, 8, (20000, 8))
    effects = []
    for metric in METRICS:
        values = {"prefix": [], "burst": [], "prefix_x_burst": []}
        for seed in range(8):
            cell = {
                (p, b): 100
                * (
                    lookup[seed, p, b, "weighted_system"][metric]
                    / lookup[seed, p, b, "profiled"][metric]
                    - 1
                )
                for p in (0, 1)
                for b in (0, 1)
            }
            values["prefix"].append(
                (cell[1, 1] + cell[1, 0] - cell[0, 1] - cell[0, 0]) / 2
            )
            values["burst"].append(
                (cell[1, 1] + cell[0, 1] - cell[1, 0] - cell[0, 0]) / 2
            )
            values["prefix_x_burst"].append(
                cell[1, 1] - cell[1, 0] - cell[0, 1] + cell[0, 0]
            )
        for factor, v in values.items():
            lo, hi = np.percentile(np.array(v)[draws].mean(axis=1), [2.5, 97.5])
            effects.append(
                dict(
                    metric=metric, factor=factor, mean_pp=np.mean(v), lo_pp=lo, hi_pp=hi
                )
            )
    return effects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    rows = summarize(args.root)
    if not rows:
        raise ValueError("No evaluated runs")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "runs.csv", rows)
    if args.paired:
        write_csv(args.output / "paired.csv", contrasts(rows))
        write_csv(args.output / "factor_effects.csv", factor_effects(rows))


if __name__ == "__main__":
    main()
