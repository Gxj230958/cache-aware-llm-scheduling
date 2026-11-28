"""Render the paired effects, cross-model ablation and project cover."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

INK = "#342d28"
RUST = "#a44629"
OLIVE = "#66713d"
GOLD = "#c18c3b"
GRID = "#e7e0d6"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#9e9388",
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight", pad_inches=0.10)
    fig.savefig(
        directory / f"{name}.png", dpi=260, bbox_inches="tight", pad_inches=0.10
    )
    plt.close(fig)


def paired_effects(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.55), sharey=True)
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.23, top=0.84, wspace=0.16)
    labels = [
        "Private · steady",
        "Private · burst",
        "Shared · steady",
        "Shared · burst",
        "All four cells",
    ]
    cells = ["p0b0", "p0b1", "p1b0", "p1b1", "all"]
    for ax, metric, title in zip(
        axes,
        ["max_backlogged_service_gap_ms", "output_tokens_per_s"],
        ["A    Maximum service gap", "B    Output throughput"],
    ):
        for ref, dy, color, marker in [
            ("profiled", -0.10, RUST, "o"),
            ("equal_tenant", 0.10, OLIVE, "s"),
        ]:
            for i, cell in enumerate(cells):
                r = next(
                    r
                    for r in rows
                    if r["metric"] == metric
                    and r["policy"] == "weighted_system"
                    and r["reference"] == ref
                    and r["cell"] == cell
                )
                lo, v, hi = (
                    float(r[k]) for k in ("percent_lo", "percent", "percent_hi")
                )
                ax.plot([lo, hi], [i + dy] * 2, color=color, lw=1.7)
                ax.plot(
                    v, i + dy, marker=marker, ms=5.3, color=color, mec="white", mew=0.55
                )
        ax.axvline(0, c=INK, lw=0.8)
        ax.axhline(3.5, c=GRID, lw=0.85)
        ax.grid(axis="x", color=GRID, lw=0.65)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.set_xlabel("Paired change (%)")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(5), labels)
    axes[0].set_ylim(4.5, -0.55)
    fig.legend(
        handles=[
            Line2D([], [], color=RUST, marker="o", label="vs. profiled VTC"),
            Line2D(
                [],
                [],
                color=OLIVE,
                marker="s",
                label="vs. equal launch / tenant replay",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.54, -0.01),
        frameon=False,
        ncol=2,
    )
    save(fig, out, "paired-effects")


def mechanism(rows, historical, out):
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(8.5, 3.15), gridspec_kw={"width_ratios": [1, 1.12]}
    )
    fig.subplots_adjust(left=0.15, right=0.97, top=0.79, bottom=0.23, wspace=0.62)
    names = ["mixed", "shared", "burst", "rejoin"]
    for i, workload in enumerate(names):
        subset = [r for r in historical if r["workload"] == workload]
        launch = np.median([float(r["launch_pct"]) for r in subset])
        ax.barh(i, launch, height=0.46, color=GOLD)
        ax.barh(i, 100 - launch, left=launch, height=0.46, color="#e6ddd0")
        ax.text(
            launch - 1.8, i, f"{launch:.1f}%", va="center", ha="right", fontsize=8.5
        )
    ax.set_yticks(range(4), ["Mixed", "Shared", "Burst", "Rejoin"])
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of predicted batch cost (%)")
    ax.set_title(
        "A    Fixed dispatch dominates", loc="left", fontweight="bold", fontsize=11
    )
    data = {
        r["policy"]: float(r["max_backlogged_service_gap_ms"]) / 1000
        for r in rows
        if r["trace"] == "mixed"
    }
    arms = ["equal_tenant", "weighted_tenant", "equal_system", "weighted_system"]
    labels = ["Equal / tenant", "Phase / tenant", "Equal / system", "Phase / system"]
    for i, key in enumerate(arms):
        value = data[key]
        bx.barh(
            i, value, height=0.46, color=OLIVE if key.startswith("weighted") else RUST
        )
        bx.text(value + 0.04, i, f"{value:.2f}", va="center", fontsize=8.5)
    bx.axvline(data["profiled"], c=INK, ls="--", lw=1.0)
    bx.set_yticks(range(4), labels)
    bx.set_ylim(3.5, -0.5)
    bx.set_xlim(0, max(data[k] for k in arms) * 1.22)
    bx.set_xlabel("Maximum service gap (s)")
    bx.set_title(
        "B    Mixed-length ablation", loc="left", fontweight="bold", fontsize=11
    )
    for axes in (ax, bx):
        axes.grid(axis="x", color=GRID, lw=0.55)
        axes.set_axisbelow(True)
        axes.spines["left"].set_visible(False)
        axes.tick_params(axis="y", length=0)
    save(fig, out, "mixed-mechanism")


def transfers(rows4, rows17, out):
    models = [("Qwen3-4B", rows4), ("Qwen3-1.7B", rows17)]
    names = ["mixed", "shared", "burst", "rejoin"]
    arms = [
        "equal_tenant",
        "weighted_tenant",
        "equal_system",
        "weighted_system",
        "profiled",
        "dlpm",
        "compute",
    ]
    arm_labels = [
        "Equal / tenant",
        "Phase / tenant",
        "Equal / system",
        "Phase / system",
        "Profiled VTC",
        "DLPM",
        "Original compute",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.84, bottom=0.15, wspace=0.16)
    palettes = mpl.colors.LinearSegmentedColormap.from_list(
        "reduction", [OLIVE, "#faf6ed", RUST]
    )
    norm = mpl.colors.TwoSlopeNorm(vmin=-100, vcenter=0, vmax=100)
    for ax, (name, rows) in zip(axes, models):
        tbl = {
            (r["trace"], r["policy"]): float(r["max_backlogged_service_gap_ms"])
            for r in rows
        }
        matrix = np.array(
            [[100 * (tbl[w, p] / tbl[w, "profiled"] - 1) for w in names] for p in arms]
        )
        ax.imshow(matrix, cmap=palettes, norm=norm, aspect="auto")
        for i, row in enumerate(matrix):
            for j, v in enumerate(row):
                rgb = np.asarray(palettes(norm(v))[:3])
                linear = np.where(
                    rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
                )
                luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
                ax.text(
                    j,
                    i,
                    f"{v:+.0f}%" if abs(v) > 0.49 else "0%",
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    color="white" if luminance < 0.23 else INK,
                )
        ax.set_xticks(range(4), ["Mixed", "Shared", "Burst", "Rejoin"])
        ax.set_yticks(range(len(arms)), arm_labels)
        ax.set_title(name, loc="left", fontweight="bold", fontsize=11)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(
        0.17,
        0.025,
        "Maximum service gap relative to profiled VTC. Negative values indicate a smaller gap.",
        fontsize=9,
    )
    save(fig, out, "cross-model")


def cover(rows, out):
    labels = ["Private, steady", "Private, burst", "Shared, steady", "Shared, burst"]
    cells = ["p0b0", "p0b1", "p1b0", "p1b1"]
    selected = [
        next(
            r
            for r in rows
            if r["policy"] == "weighted_system"
            and r["reference"] == "profiled"
            and r["metric"] == "max_backlogged_service_gap_ms"
            and r["cell"] == c
        )
        for c in cells
    ]
    fig, ax = plt.subplots(figsize=(6, 4), facecolor="#faf7ef")
    ax.set_facecolor("#faf7ef")
    fig.subplots_adjust(left=0.35, right=0.80, top=0.74, bottom=0.22)
    fig.text(
        0.065, 0.91, "Who pays for a shared batch?", fontsize=16, fontweight="bold"
    )
    fig.text(0.065, 0.82, "Maximum service gap vs. profiled VTC", fontsize=12)
    for i, r in enumerate(selected):
        v, lo, hi = (float(r[k]) for k in ["percent", "percent_lo", "percent_hi"])
        color = RUST if v > 0 else OLIVE
        ax.plot([lo, hi], [i] * 2, lw=2.3, c=color, solid_capstyle="round")
        ax.plot(v, i, "o", ms=7, color=color, mec="white", mew=0.75)
        ax.text(
            1.035,
            i,
            f"{v:+.1f}%".replace("-", "−"),
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=12.5,
            fontweight="bold",
            color=color,
        )
    ax.axvline(0, lw=0.9, c=INK)
    ax.set_ylim(3.55, -0.55)
    ax.set_yticks(range(4), labels, fontsize=13)
    ax.grid(axis="x", color=GRID, lw=0.65)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-40, -20, 0], ["−40%", "−20%", "0%"], fontsize=10)
    ax.set_axisbelow(True)
    fig.text(
        0.065,
        0.055,
        "Qwen3-4B   ·   Eight paired seeds   ·   95% intervals",
        fontsize=10.5,
    )
    path = out / "cover.svg"
    fig.savefig(path)
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paired = read(args.summary / "paired.csv")
    paired_effects(paired, args.output)
    mechanism(
        read(args.summary / "runs.csv"),
        read(args.summary.parent / "historical_accounting.csv"),
        args.output,
    )
    cover(paired, args.output)
    if args.transfer:
        transfers(
            read(args.summary / "runs.csv"),
            read(args.transfer / "runs.csv"),
            args.output,
        )


if __name__ == "__main__":
    main()
