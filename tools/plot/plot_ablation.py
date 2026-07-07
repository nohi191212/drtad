"""Fig 4: Ablation Waterfall Chart."""
from __future__ import annotations

from pathlib import Path


def plot_ablation_waterfall(rows: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    full = next((r for r in rows if r["label"] == "E05_GDTAD_src_b2"), None)
    if not full or full.get("Avg_mAP") is None:
        print("[plot_ablation] Full GDTAD result missing, skipping")
        return

    baseline = full["Avg_mAP"] * 100
    abls = [
        ("GDTAD\n(full)", "E05_GDTAD_src_b2"),
        ("w/o L_align", "E11_no_align"),
        ("w/o L_aug", "E12_no_aug"),
        ("w/o basis\nreg", "E13_no_basis"),
        ("w/o DAD", "E14_no_dad"),
        ("K=8 bases", "E15_bases8"),
    ]

    names = []
    values = []
    for name, label in abls:
        match = [r for r in rows if r["label"] == label]
        v = match[0]["Avg_mAP"] * 100 if match and match[0].get("Avg_mAP") is not None else None
        if v is not None:
            names.append(name)
            values.append(v)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4472C4"] + ["#ED7D31"] * (len(values) - 1)
    bars = ax.bar(names, values, color=colors, edgecolor="white", linewidth=0.5)

    for i, (bar, v) in enumerate(zip(bars, values)):
        if i > 0:
            delta = v - baseline
            color = "red" if delta < 0 else "green"
            ax.annotate(f"{delta:+.1f}%", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9, color=color)

    ax.set_ylabel("Average mAP (%)")
    ax.set_title("Ablation Study on PGO source_b2")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
