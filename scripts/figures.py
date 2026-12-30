"""Draw the two documentation figures from the checked-in counts and timings."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
INK, LABEL, GRID = "#10233e", "#41566f", "#dce6ec"
TEAL, BLUE, RED = "#08796f", "#295c99", "#af3c2c"
PALE = "#c7def4"


def load(path):
    return json.loads((ROOT / path).read_bytes())


def frame(stacked):
    if stacked:
        fig, (left, right) = plt.subplots(2, 1, figsize=(5.9, 8.15))
        fig.subplots_adjust(top=0.874, bottom=0.097, left=0.16, right=0.967, hspace=0.81)
    else:
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.38))
        fig.subplots_adjust(top=0.754, bottom=0.177, left=0.078, right=0.98, wspace=0.26)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, labelsize=10, colors=LABEL)
        ax.spines[:].set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#9aacbc")
        ax.grid(axis="y", linewidth=0.7, color=GRID)
    if not stacked:
        fig.add_artist(
            Line2D([0.536, 0.536], [0.105, 0.92], transform=fig.transFigure, color=GRID, lw=1)
        )
    return fig, left, right


def header(ax, tag, title, subtitle):
    ax.text(0, 1.267, tag, transform=ax.transAxes, fontsize=9.4, weight="bold", color=TEAL)
    ax.text(0, 1.142, title, transform=ax.transAxes, fontsize=14, weight="bold", color=INK)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=10.2, color=LABEL)


def finish(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=216, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def overview(stacked):
    row = load("kernellab_eval/data/batches.json")["15"]["boolq"]
    total = row["size"]
    floor = sum(row["steps"]["1250"]) - 2 * total // 100
    x, y, correct = [], [], 0
    for i, hits in enumerate(row["steps"]["2500"], 1):
        done = min(i * 16, total)
        correct += hits
        x.append(done)
        y.append(correct + total - done)
        if y[-1] < floor:
            break
    x, y = x[-8:], y[-8:]
    fig, a, b = frame(stacked)
    header(
        a,
        "A    /    ONE CANDIDATE",
        "When a task can no longer pass",
        "BoolQ   ·   Checkpoint 1,250 to 2,500   ·   16 per batch",
    )
    a.set_xlim(x[0] - 3, x[-1] + 7)
    a.set_ylim(floor - 17, max(y) + 8)
    a.set_yticks([1960, 1980, 2000, 2020])
    a.set_xticks(x[::2] + [x[-1]])
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    a.axhspan(floor - 17, floor, color="#fff3ee", zorder=-1)
    a.axhline(floor, color=RED, lw=1.25, linestyle=(0, (4, 3)))
    a.text(x[0], floor + 2.4, f"{floor:,} required", color=RED, fontsize=10.5, weight="bold")
    a.plot(x, y, color=TEAL, lw=2.35, marker="o", ms=7.5, mec="white", mew=1.2)
    a.scatter(x[-1], y[-1], s=110, marker="X", color=RED, edgecolor="white", lw=1, zorder=4)
    a.annotate(
        f"{y[-2]:,}",
        xy=(x[-2], y[-2]),
        xytext=(1, 11),
        textcoords="offset points",
        fontsize=10.5,
        weight="bold",
        color=TEAL,
    )
    a.annotate(
        f"Stop at {y[-1]:,}",
        xy=(x[-1], y[-1]),
        xytext=(-9, -10),
        ha="right",
        textcoords="offset points",
        fontsize=10.5,
        weight="bold",
        color=RED,
    )
    a.set_ylabel("Best possible final score", labelpad=10)
    a.set_xlabel("Questions scored on BoolQ", labelpad=10)

    windows = load("results/windows.json")["per_character"]["results"]["all"]
    header(
        b,
        "B    /    CHECKPOINT REPLAY",
        "How much of a suite gets skipped?",
        "1,008 runs   ·   Five tasks   ·   Full starting baseline",
    )
    width = 0.33
    b.set_xticks([0, 1, 2], ["All checkpoints", "Last quarter", "Final pair"])
    b.set_xlim(-0.52, 2.52)
    b.set_ylim(0, 55)
    b.set_yticks(range(0, 51, 10))
    b.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    b.set_ylabel("Share of questions skipped", labelpad=8)
    for name, label, side, color, border, hatch in [
        ("smallest", "Smallest task first", -1, PALE, BLUE, "///"),
        ("history", "Prior scores", 1, TEAL, TEAL, None),
    ]:
        values = [windows[k]["saved_pct"][name] for k in ("full", "late", "pair")]
        bars = b.bar(
            [i + side * 0.18 for i in range(3)],
            values,
            width,
            label=label,
            color=color,
            edgecolor=border,
            hatch=hatch,
            linewidth=0.9,
        )
        b.bar_label(
            bars,
            labels=[f"{value:.1f}%" for value in values],
            padding=4,
            fontsize=9.7,
            color=INK,
            weight="bold",
        )
    b.legend(
        loc="upper right",
        fontsize=9.5,
        borderaxespad=0,
        handlelength=1.5,
        labelcolor=INK,
        facecolor="white",
        framealpha=1,
        edgecolor="white",
    )
    b.set_xlabel("Checkpoints included in each run", labelpad=10)
    finish(fig, "checkpoint-replay-mobile.png" if stacked else "checkpoint-replay.png")


def times(stacked):
    studies = [
        ("Original", "prompt_ci", BLUE, "o", -0.18),
        ("Repeat", "replication", TEAL, "D", 0.18),
    ]
    fig, a, b = frame(stacked)
    for ax, name, title, subtitle in [
        (
            a,
            "edits",
            "Two rejected prompt edits",
            "Combined time for both edits in each process",
        ),
        (b, "unchanged", "Unchanged prompt", "One approval per process, 96 questions scored"),
    ]:
        header(ax, ("A" if ax is a else "B") + "    /    CPU TIMING", title, subtitle)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(0, 128 if ax is a else 64)
        ax.set_xticks([0, 1, 2], ["Full suite", "Alphabetical", "Cheapest first"])
        ax.set_ylabel("Time to decision (seconds)", labelpad=9)
        ax.set_xlabel("Evaluation order", labelpad=10)
        for label, study, color, marker, shift in studies:
            costs = load(f"studies/prompts/{study}/numbers.json")["statistics"][name]["costs"]
            for i, key in enumerate(("all", "alphabetical", "cheapest")):
                row, x = costs[key], i + shift
                ax.bar(x, row["mean_s"], 0.32, color=color, alpha=0.14)
                ax.hlines(row["mean_s"], x - 0.16, x + 0.16, colors=color, lw=2)
                ax.scatter(
                    [x - 0.09, x, x + 0.09],
                    row["observed_s"],
                    label=label if i == 0 else None,
                    marker=marker,
                    s=38,
                    color=color,
                    edgecolor="white",
                    lw=0.9,
                    zorder=4,
                )
                ax.annotate(
                    f"{row['mean_s']:.2f}",
                    (x, max(row["observed_s"])),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9.5,
                    weight="bold",
                    color=color,
                )
        ax.legend(
            loc="upper right",
            ncol=2,
            fontsize=9.5,
            borderaxespad=0,
            handlelength=1,
            handletextpad=0.5,
            columnspacing=1.3,
            facecolor="white",
            framealpha=1,
            edgecolor="white",
            labelcolor=INK,
        )
    finish(fig, "prompt-timing-mobile.png" if stacked else "prompt-timing.png")


if __name__ == "__main__":
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "axes.labelcolor": INK,
            "axes.labelsize": 10.5,
            "hatch.linewidth": 0.55,
        }
    ):
        for stacked in (False, True):
            overview(stacked)
            times(stacked)
