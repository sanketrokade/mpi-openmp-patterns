#!/usr/bin/env python3
"""
plot_results.py — turn a reduction benchmark CSV into plots.

Usage:
    python3 plot_results.py <path/to/results.csv> [--outdir DIR]

Produces in the output directory (default: same dir as CSV):
    timing_vs_size.png    time per iteration vs array size, per implementation
    speedup_vs_builtin.png  speedup of each impl relative to MPI_Reduce
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


IMPL_STYLE = {
    "naive":   {"color": "#d95f02", "marker": "o", "label": "naive (gather-at-root)"},
    "tree":    {"color": "#1b9e77", "marker": "s", "label": "tree (hand-written)"},
    "builtin": {"color": "#7570b3", "marker": "^", "label": "builtin (MPI_Reduce)"},
}


def load(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Use median across iterations — robust to one-off stalls.
    grouped = (df.groupby(["implementation", "n_procs", "array_size"])
                 ["time_sec"].median().reset_index())
    grouped = grouped.rename(columns={"time_sec": "time_median_sec"})
    return grouped


def plot_timing(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for impl, style in IMPL_STYLE.items():
        sub = df[df["implementation"] == impl].sort_values("array_size")
        if sub.empty:
            continue
        ax.plot(sub["array_size"], sub["time_median_sec"] * 1000,
                color=style["color"], marker=style["marker"],
                label=style["label"], linewidth=1.5)

    nprocs = int(df["n_procs"].iloc[0])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Array size (doubles per rank)")
    ax.set_ylabel("Time per reduction (ms, median of 5)")
    ax.set_title(f"Reduction time vs array size  —  {nprocs} MPI ranks")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")


def plot_speedup(df: pd.DataFrame, out: Path) -> None:
    pivot = df.pivot_table(index="array_size",
                           columns="implementation",
                           values="time_median_sec")
    if "builtin" not in pivot.columns:
        print("  skipping speedup plot: no 'builtin' baseline in CSV")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for impl, style in IMPL_STYLE.items():
        if impl not in pivot.columns:
            continue
        speedup = pivot["builtin"] / pivot[impl]
        ax.plot(pivot.index, speedup, color=style["color"],
                marker=style["marker"], label=style["label"], linewidth=1.5)

    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Array size (doubles per rank)")
    ax.set_ylabel("Speedup relative to MPI_Reduce")
    nprocs = int(df["n_procs"].iloc[0])
    ax.set_title(f"Speedup vs MPI_Reduce  —  {nprocs} MPI ranks  (higher is better)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path, help="results.csv from the benchmark")
    ap.add_argument("--outdir", type=Path, default=None,
                    help="output directory for PNGs (default: CSV's dir)")
    args = ap.parse_args()

    if not args.csv.is_file():
        print(f"error: {args.csv} not found", file=sys.stderr)
        return 1

    outdir = args.outdir or args.csv.parent
    outdir.mkdir(parents=True, exist_ok=True)

    df = load(args.csv)
    plot_timing(df, outdir / "timing_vs_size.png")
    plot_speedup(df, outdir / "speedup_vs_builtin.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
