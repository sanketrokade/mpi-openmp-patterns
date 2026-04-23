#!/usr/bin/env python3
"""
plot_saxpy.py — turn a SAXPY benchmark CSV into thread-scaling plots.

Usage:
    python3 plot_saxpy.py <path/to/results.csv> [--outdir DIR]

Produces in the output directory (default: same dir as CSV):
    speedup_vs_threads.png   speedup = T_serial / T_parallel, per array size
    efficiency_vs_threads.png  efficiency = speedup / n_threads
    time_vs_size.png         absolute time at max thread count
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


IMPL_STYLE = {
    "serial":            {"color": "#888888", "marker": "x"},
    "parallel_for":      {"color": "#1b9e77", "marker": "s"},
    "parallel_for_simd": {"color": "#7570b3", "marker": "^"},
}

SIZE_LABEL = {
    1 << 16: "N = 2^16 (0.5 MiB)",
    1 << 20: "N = 2^20 (8 MiB)",
    1 << 24: "N = 2^24 (128 MiB)",
}


def load(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    g = (df.groupby(["implementation", "n_threads", "array_size"])
           ["time_sec"].median().reset_index()
           .rename(columns={"time_sec": "time_median_sec"}))
    return g


def serial_times(df: pd.DataFrame) -> dict:
    """Map array_size -> serial time at 1 thread. Baseline for speedup."""
    serial = df[df["implementation"] == "serial"]
    return dict(zip(serial["array_size"], serial["time_median_sec"]))


def plot_speedup(df: pd.DataFrame, out: Path) -> None:
    baseline = serial_times(df)
    sizes = sorted(df["array_size"].unique())

    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4.5),
                              sharey=True, squeeze=False)
    axes = axes[0]

    for ax, size in zip(axes, sizes):
        t_serial = baseline.get(size)
        if t_serial is None:
            continue
        sub = df[(df["array_size"] == size) &
                 (df["implementation"] != "serial")].sort_values("n_threads")
        for impl in ["parallel_for", "parallel_for_simd"]:
            impl_rows = sub[sub["implementation"] == impl]
            if impl_rows.empty:
                continue
            speedup = t_serial / impl_rows["time_median_sec"]
            style = IMPL_STYLE[impl]
            ax.plot(impl_rows["n_threads"], speedup,
                    color=style["color"], marker=style["marker"],
                    label=impl.replace("_", " "), linewidth=1.5)

        # ideal linear-scaling reference
        threads = sorted(sub["n_threads"].unique())
        ax.plot(threads, threads, color="black", linestyle="--",
                linewidth=0.8, alpha=0.5, label="ideal (linear)")

        ax.set_title(SIZE_LABEL.get(size, f"N = {size}"))
        ax.set_xlabel("Threads")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.set_xticks(threads)

    axes[0].set_ylabel("Speedup vs serial")
    axes[-1].legend(frameon=False, loc="best")
    fig.suptitle("SAXPY speedup vs thread count", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def plot_efficiency(df: pd.DataFrame, out: Path) -> None:
    baseline = serial_times(df)
    sizes = sorted(df["array_size"].unique())

    fig, ax = plt.subplots(figsize=(8, 5))
    for size in sizes:
        t_serial = baseline.get(size)
        if t_serial is None:
            continue
        sub = (df[(df["array_size"] == size) &
                  (df["implementation"] == "parallel_for_simd")]
               .sort_values("n_threads"))
        if sub.empty:
            continue
        speedup = t_serial / sub["time_median_sec"]
        efficiency = speedup / sub["n_threads"]
        ax.plot(sub["n_threads"], efficiency,
                marker="o", linewidth=1.5,
                label=SIZE_LABEL.get(size, f"N = {size}"))

    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Threads")
    ax.set_ylabel("Parallel efficiency  (speedup / threads)")
    ax.set_title("SAXPY parallel efficiency — parallel_for_simd")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=False)
    ax.set_ylim(0, 1.2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")


def plot_time_vs_size(df: pd.DataFrame, out: Path) -> None:
    max_threads = df["n_threads"].max()
    sub = df[(df["n_threads"] == max_threads) |
             (df["implementation"] == "serial")]

    fig, ax = plt.subplots(figsize=(8, 5))
    for impl, style in IMPL_STYLE.items():
        rows = sub[sub["implementation"] == impl].sort_values("array_size")
        if rows.empty:
            continue
        label = impl.replace("_", " ")
        if impl != "serial":
            label += f" ({max_threads} threads)"
        ax.plot(rows["array_size"], rows["time_median_sec"] * 1000,
                color=style["color"], marker=style["marker"],
                label=label, linewidth=1.5)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Array size (doubles)")
    ax.set_ylabel("Time per SAXPY (ms, median of 5)")
    ax.set_title("SAXPY time vs array size")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()

    if not args.csv.is_file():
        print(f"error: {args.csv} not found", file=sys.stderr)
        return 1

    outdir = args.outdir or args.csv.parent
    outdir.mkdir(parents=True, exist_ok=True)

    df = load(args.csv)
    plot_speedup(df,     outdir / "speedup_vs_threads.png")
    plot_efficiency(df,  outdir / "efficiency_vs_threads.png")
    plot_time_vs_size(df, outdir / "time_vs_size.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
