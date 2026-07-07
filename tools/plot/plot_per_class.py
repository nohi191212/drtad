"""Fig 5: Per-Class AP Radar Chart."""
from __future__ import annotations

from pathlib import Path
import numpy as np

TIOU_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
CLASS_NAMES = ["down", "put grounding rod", "take grounding rod", "up", "verification"]


def plot_per_class_radar(rows: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    af = next((r for r in rows if r["label"] == "E01_AF_src_b2"), None)
    gdtad = next((r for r in rows if r["label"] == "E05_GDTAD_src_b2"), None)
    if not af or not gdtad:
        print("[plot_per_class] Missing AF or GDTAD results for source_b2, skipping")
        return

    categories = CLASS_NAMES
    af_vals = []
    gdtad_vals = []
    for cls in categories:
        af_ap = af.get("per_class", {}).get(cls, {})
        gdtad_ap = gdtad.get("per_class", {}).get(cls, {})
        af_vals.append(np.mean([af_ap.get(str(t), 0) for t in TIOU_THRESHOLDS]) * 100 if af_ap else 0)
        gdtad_vals.append(np.mean([gdtad_ap.get(str(t), 0) for t in TIOU_THRESHOLDS]) * 100 if gdtad_ap else 0)

    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    af_vals += af_vals[:1]
    gdtad_vals += gdtad_vals[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.fill(angles, af_vals, alpha=0.25, color="#4472C4", label="ActionFormer")
    ax.fill(angles, gdtad_vals, alpha=0.25, color="#ED7D31", label="GDTAD")
    ax.plot(angles, af_vals, color="#4472C4", linewidth=2)
    ax.plot(angles, gdtad_vals, color="#ED7D31", linewidth=2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_title("Per-Class AP on PGO source_b2")
    ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
