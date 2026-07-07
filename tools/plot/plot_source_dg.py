"""Fig 3: Source Domain Generalization Bar Chart."""
from __future__ import annotations

from pathlib import Path
import numpy as np


def plot_source_dg_bars(rows: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    source_rows = [r for r in rows if r["group"] == "source" and r["section"] == "4.3_Main"]
    domains = ["source_b2", "source_filtered", "source_other", "source_discarded"]
    models = ["ActionFormer", "GDTADActionFormer", "CSCANTransformer", "CSCANMamba2"]
    colors = ["#4472C4", "#ED7D31", "#A5A5A5", "#FFC000"]

    x = np.arange(len(domains))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (model, color) in enumerate(zip(models, colors)):
        values = []
        for dom in domains:
            match = [r for r in source_rows if r["model"] == model and r["domain"] == dom]
            values.append(match[0]["Avg_mAP"] * 100 if match and match[0].get("Avg_mAP") is not None else 0)
        ax.bar(x + i * width, values, width, label=model, color=color, edgecolor="white", linewidth=0.5)

    ax.set_ylabel("Average mAP (%)")
    ax.set_xlabel("Test Domain")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([d.replace("source_", "") for d in domains])
    ax.legend(loc="upper right", frameon=True)
    ax.set_title("Source Domain Generalization on PGO")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
