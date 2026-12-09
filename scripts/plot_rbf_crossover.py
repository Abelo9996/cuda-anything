"""Generate the RBF comparison from the published transcripts (requires matplotlib 3.6+)."""

from collections import defaultdict
from pathlib import Path
import re
from statistics import median

import matplotlib.pyplot as plt


ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"
DEVICES = [
    ("RTX 4060", "demo-rtx4060-rbf.txt", "#2453a6", "o", -0.11),
    ("Apple M4", "demo-apple-m4.txt", "#92500e", "D", 0.11),
]
CASE = re.compile(r"^\d+\s+([0-9.]+) kB\s+.+?\s+([0-9.]+)x\s*$", re.MULTILINE)


def recorded_cases(filename):
    text = (ASSETS / filename).read_text(encoding="utf-8")
    groups = defaultdict(list)
    for size, speedup in CASE.findall(text):
        groups[float(size)].append(float(speedup))
    cutoff = re.search(r"(?:The port wins|use the port) from ([0-9.]+) kB of input upward", text)
    if not cutoff or float(cutoff[1]) not in groups:
        raise ValueError(f"Missing measured crossover in {filename}")
    return groups, float(cutoff[1])


def main():
    fig, ax = plt.subplots(figsize=(9, 5.25))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.75, bottom=0.25)
    fig.text(0.045, 0.92, "When does the GPU beat the CPU?", size=23, weight="bold")
    fig.text(0.047, 0.85, "Same Python RBF kernel, compared with each machine’s own CPU", size=12)
    sizes = None
    for name, filename, color, symbol, offset in DEVICES:
        groups, cutoff = recorded_cases(filename)
        if sizes is None:
            sizes = sorted(groups)
        elif sizes != sorted(groups):
            raise ValueError("The recordings must cover the same input sizes")
        for i, size in enumerate(sizes):
            values = groups[size]
            middle = median(values)
            ax.errorbar(
                i + offset, middle, yerr=[[middle - min(values)], [max(values) - middle]],
                fmt=symbol, color=color, markersize=6, capsize=4,
                label=f"{name}  ·  first win at {cutoff:g} kB" if i == 0 else None,
            )

    ax.set_yscale("log")
    ticks = [0.1, 0.5, 1, 5, 10, 50]
    ax.set_yticks(ticks, [f"{value:g}×" for value in ticks])
    ax.set_xticks(range(len(sizes)), [f"{size:g} kB" for size in sizes])
    ax.set_xlim(-0.45, len(sizes) - 0.55)
    ax.set_ylabel("Function speedup")
    ax.set_xlabel("Recorded input size")
    ax.grid(axis="y", which="major", color="#dbe0e7", linewidth=0.7)
    ax.axhline(1, color="#343d49", linestyle="--", linewidth=1.25, zorder=1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", which="both", length=0)
    ax.legend(loc="lower right", facecolor="white", framealpha=1, edgecolor="none", fontsize=10)
    fig.text(0.047, 0.08, "Above 1×, the GPU was faster. Points show medians. Bars span the printed cases at each size.", size=10)
    fig.savefig(ASSETS / "rbf-crossover.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
