"""Quantify launch and rematerialization charges on retained scheduler executions."""

import argparse
import csv
import json
from pathlib import Path
import statistics

from vllm_ascend.core.compute_service import Work, CostModel


def audit(directory):
    data = json.loads((directory / "requests.json").read_text())
    ids = {r["logical_request_id"] for r in data["requests"]}
    model = CostModel(**data["coefficients"])
    profile = data["profiled_coefficients"]
    progress, totals = (
        {},
        dict(
            launch_ms=0.0,
            replay_ms=0.0,
            physical_ms=0.0,
            moved_launch_ms=0.0,
            replayed_queries=0,
        ),
    )
    batches = 0
    for line in (directory / "service.jsonl").read_text().splitlines():
        batch = json.loads(line)
        items = [
            Work(**{k: row[k] for k in Work.__dataclass_fields__})
            for row in batch["work"]
            if row["logical_request_id"] in ids
        ]
        if not items:
            continue
        equal = model.attribute(items, progress, profile, False, False)
        weighted = model.attribute(items, progress, profile, True, False)
        batches += 1
        totals["launch_ms"] += model.launch_ms
        for w in items:
            a = equal[w.request_id]
            totals["physical_ms"] += a["tenant_ms"]
            totals["replay_ms"] += a["replay_ms"]
            totals["replayed_queries"] += a["replay_tokens"]
            totals["moved_launch_ms"] += 0.5 * abs(
                a["launch_ms"] - weighted[w.request_id]["launch_ms"]
            )
            progress[w.request_id] = max(
                progress.get(w.request_id, 0), w.context_tokens + w.query_tokens
            )
    return dict(
        batches=batches,
        **totals,
        launch_pct=100 * totals["launch_ms"] / totals["physical_ms"],
        replay_pct=100 * totals["replay_ms"] / totals["physical_ms"],
        moved_launch_pct=100 * totals["moved_launch_ms"] / totals["launch_ms"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        dict(workload=w, repeat=r, **audit(args.historical / f"{w}_compute_{r}"))
        for w in ("shared", "mixed", "burst", "rejoin")
        for r in range(3)
    ]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    for w in ("shared", "mixed", "burst", "rejoin"):
        print(
            w,
            {
                k: round(
                    statistics.median(row[k] for row in rows if row["workload"] == w), 2
                )
                for k in ("launch_pct", "replay_pct", "moved_launch_pct")
            },
        )


if __name__ == "__main__":
    main()
