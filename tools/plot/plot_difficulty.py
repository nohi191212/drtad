"""Fig 9: Difficulty DG — per-class AP breakdown on hard vs easy domains."""
from __future__ import annotations

from pathlib import Path
import numpy as np

TIOU_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
CLASS_NAMES = ["down", "put grounding rod", "take grounding rod", "up", "verification"]


def plot_difficulty_dg(rows: list[dict], path: Path) -> None:
    """Grouped bar chart: per-class AP for ActionFormer vs GDTAD on hard/easy."""
    import matplotlib.pyplot as plt

    # Gather the 4 difficulty experiments
    needed = {
        "AF_hard": "E16_AF_diff_hard",
        "GDTAD_hard": "E17_GDTAD_diff_hard",
        "AF_easy": "E18_AF_diff_easy",
        "GDTAD_easy": "E19_GDTAD_diff_easy",
    }

    results = {}
    for key, label in needed.items():
        match = [r for r in rows if r["label"] == label]
        if match and match[0].get("per_class"):
            results[key] = match[0]["per_class"]

    if len(results) < 2:
        print("[plot_difficulty] insufficient difficulty results, skipping")
        return

    # Compute per-class average AP (over tIoU thresholds) for each setting
    def class_avg_ap(per_class: dict, cls: str) -> float:
        aps = per_class.get(cls, {})
        vals = [aps.get(str(t), 0) for t in TIOU_THRESHOLDS]
        return np.mean(vals) * 100 if vals else 0

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, diff_level, af_key, gdtad_key in [
        (axes[0], "Hard", "AF_hard", "GDTAD_hard"),
        (axes[1], "Easy", "AF_easy", "GDTAD_easy"),
    ]:
        if af_key not in results or gdtad_key not in results:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        x = np.arange(len(CLASS_NAMES))
        width = 0.35
        af_vals = [class_avg_ap(results[af_key], cls) for cls in CLASS_NAMES]
        gdtad_vals = [class_avg_ap(results[gdtad_key], cls) for cls in CLASS_NAMES]

        ax.bar(x - width / 2, af_vals, width, label="ActionFormer", color="#4472C4", edgecolor="white")
        ax.bar(x + width / 2, gdtad_vals, width, label="GDTAD", color="#ED7D31", edgecolor="white")

        # Annotate delta
        for i, (af, gd) in enumerate(zip(af_vals, gdtad_vals)):
            delta = gd - af
            color = "green" if delta > 0 else "red"
            y_max = max(af, gd)
            ax.annotate(f"{delta:+.1f}", xy=(i, y_max), ha="center", fontsize=8, color=color, xytext=(0, 3),
                        textcoords="offset points")

        ax.set_title(f"Difficulty = {diff_level}")
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Average per-class AP (%)")
    fig.suptitle("Cross-Domain Generalization: Difficulty (ActionFormer vs GDTAD)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[plot_difficulty] saved to {path}")
