"""Render post-evaluation diagnostics from an evaluated FIB-SEM run."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter

from .download import ROOT
from .evaluate import answer_slots, coverage, frozen_rankings
from .fibsem import CLASSES, SHAPE, SLOTS, load_cases
from .rank import OUTPUT
from .review import BUDGET, TILE, review_weights, tile_totals
from .scoring import normalize

INK = "#162c42"
MUTED = "#496179"
GREEN = "#00796e"
ORANGE = "#c55322"
PAPER = "#f7f9fa"
COLORS = (INK, "#9d77d1", "#25c6b7", "#ff784f", "#afd3ff")
NAMES = {
    "disagreement": "Model disagreement",
    "boundary_density": "Boundary density",
    "hybrid": "Disagreement + intensity",
    "intensity": "Intensity residual",
    "random": "Random expectation",
}


def percent(value):
    return "N/A" if value is None else f"{value:.1%}"


def overview(folder, target, *, split=None):
    if split is None:
        stats = json.loads((folder / "summary.json").read_text())
    else:
        stats = json.loads((folder / "comparison.json").read_text())["splits"][split]
    with (folder / "review.csv").open(newline="") as src:
        rows = [r for r in csv.DictReader(src) if split is None or r["split"] == split]
    fig = Figure(figsize=(11, 4.65), facecolor=PAPER)
    fig.text(.04, .895, "How many error pixels fall inside the review area?",
             fontsize=18, color=INK, weight="bold")
    size = stats["tile_size"]
    total = (SHAPE[0] // size) * (SHAPE[1] // size)
    label = "images" if split is None else f"{split} images"
    fig.text(.04, .82, f"FIB-SEM    /    {stats['images']} {label}    /    "
             f"{stats['budget']} of {total} tiles per image    /    Each tile is {size} × {size} px",
             fontsize=11, color=MUTED)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.245, right=.916, bottom=.185, top=.69, wspace=.37)
    for i, (metric, label, color) in enumerate((
        ("coverage", "All errors", GREEN),
        ("shared_coverage", "Unanimous errors", ORANGE),
    )):
        ax = axes[i]
        ax.set_title(label, loc="left", weight="bold", color=color, pad=10)
        for y, name in enumerate(NAMES):
            points = [float(r[metric]) for r in rows if r["queue"] == name and r[metric]]
            score = stats["review"][name][metric]
            ax.scatter(points, [y] * len(points), color=color, alpha=.28, s=36, linewidths=0)
            if score is not None:
                ax.scatter(score, y, marker="D", s=65, color=color, edgecolor="white", zorder=3)
            ax.text(1.05, y, percent(score), va="center", color=INK, weight="bold")
        ax.set_yticks(range(len(NAMES)), list(NAMES.values()) if not i else [""] * len(NAMES))
        ax.set_xticks(np.arange(0, 1.01, .25))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlim(-.025, 1.025)
        ax.set_ylim(len(NAMES) - .5, -.5)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce4ec")
        ax.tick_params(length=0, pad=8, colors=INK)
    fig.text(.04, .045, "Dots show individual images. Diamonds show the mean. "
             "Unanimous errors occur where all three models predict the same wrong class.",
             fontsize=9.5, color=MUTED)
    fig.savefig(target, dpi=120)


def example(case, row, reference, folder, target):
    slot = row["candidate_id"]
    stem = f"{case.image_id}_{slot}"
    with np.load(folder / f"{stem}.npz") as maps:
        d, r, fallback = maps["disagreement"], maps["intensity"], bool(maps["fallback"])
    mask = case.masks[SLOTS.index(slot)]
    weights = review_weights(tile_totals(d))
    errors = mask != reference
    covered = coverage(weights, errors)
    fig = Figure(figsize=(13, 7.6), facecolor=PAPER)
    axes = fig.subplots(2, 3).ravel()
    fig.subplots_adjust(left=.023, right=.977, top=.819, bottom=.057, wspace=.045, hspace=.30)
    tie = "   ·   tied for first" if "top_tie" in row["flags"] else ""
    fig.text(.024, .936, f"FIB-SEM    /    {case.image_id}    /    Model mask {slot}{tie}",
             fontsize=17, weight="bold", color=INK)
    score = float(row["dice_to_reference"])
    dice = f"{score:.3f}" if np.isfinite(score) else "N/A"
    fig.text(.024, .89, f"Foreground Dice   {dice}        "
             f"Review budget   {BUDGET} of {weights.size} tiles        "
             f"Error pixels in review area   {percent(covered)}", fontsize=11, color=MUTED)
    titles = ["SEM image", "Selected mask over SEM", "Model disagreement",
              "Intensity residual" if not fallback else "Intensity unavailable · fallback to disagreement",
              "Review area by disagreement", "Errors vs. proofread mask"]
    for ax, title in zip(axes, titles):
        ax.set_axis_off()
        ax.set_title(title, fontsize=11, weight="bold", color=INK, loc="left", pad=6)
    image = normalize(case.image)
    for i in [0, 1, 4, 5]:
        axes[i].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(mask, cmap=ListedColormap(COLORS), vmin=0, vmax=4, alpha=.70,
                   interpolation="nearest")
    for ax, array in [(axes[2], d), (axes[3], r)]:
        ax.imshow(array, cmap="inferno", vmin=0, vmax=max(float(array.max()), 1e-8),
                  interpolation="nearest")
        ax.text(.02, .035, f"0 – {array.max():.2f}", transform=ax.transAxes,
                color="white", fontsize=9, bbox=dict(facecolor=INK, edgecolor="none", alpha=.85))
    for y, x in np.argwhere(weights > 0):
        axes[4].add_patch(Rectangle((x * TILE - .5, y * TILE - .5), TILE, TILE,
                                    edgecolor="#59fff0", facecolor="#04d5bd",
                                    alpha=.65 * weights[y, x], linewidth=.8))
    axes[5].imshow(np.ma.masked_where(~errors, errors), cmap=ListedColormap(["#ff4726"]),
                   interpolation="nearest")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, CLASSES)],
               loc="lower left", bbox_to_anchor=(.017, .001), ncol=5, frameon=False,
               handlelength=1, columnspacing=1.3, labelcolor=INK, fontsize=9)
    fig.text(.976, .021, "SEM and masks adapted from Berger & Darrow (2026)  ·  Zenodo 24786597  ·  CC BY 4.0",
             ha="right", fontsize=8.5, color=MUTED)
    fig.savefig(target / f"{stem}.png", dpi=110)
    fig.clear()


def render(root=ROOT, out=OUTPUT):
    blind = frozen_rankings(out)
    folder = out / "evaluation"
    if not (folder / "summary.json").is_file():
        raise ValueError("This diagnostic report requires an evaluated run")
    refs = answer_slots(root / "key.csv", blind)
    target = out / "figures"
    target.mkdir(exist_ok=True)
    overview(folder, target / "coverage.png")
    with (folder / "models.csv").open(newline="") as src:
        models = list(csv.DictReader(src))
    for case in load_cases(root, len(blind)):
        rows = [r for r in models if r["case_id"] == case.image_id]
        best = min(float(r["combined_rank"]) for r in rows)
        ref = case.masks[SLOTS.index(refs[case.image_id])]
        for row in rows:
            if float(row["combined_rank"]) == best:
                example(case, row, ref, folder, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(render(args.data, args.out))
