"""Pack independently inspectable request timings, service ledgers and reference inputs."""

import argparse
from pathlib import Path
import tarfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    root = args.root
    groups = (
        ["shared", "mixed", "burst", "rejoin", "calibration"]
        if args.historical
        else sorted(p.name for p in root.glob("card*") if p.is_dir())
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for group in groups:
        candidates = root.glob(group + "*") if args.historical else (root / group,)
        with tarfile.open(
            args.output / f"{root.name}-{group}.tar.gz", "w:gz", compresslevel=5
        ) as out:
            for entry in sorted(candidates):
                files = entry.rglob("*") if entry.is_dir() else [entry]
                for path in sorted(files):
                    if (
                        not path.is_file()
                        or path.suffix not in (".json", ".jsonl")
                        or ".incomplete-" in str(path)
                    ):
                        continue
                    out.add(path, arcname=path.relative_to(root.parent.parent))


if __name__ == "__main__":
    main()
