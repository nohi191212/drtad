"""Fig 8: Training Curves (loss + mAP over epochs)."""
from __future__ import annotations

from pathlib import Path
import json
import re

EXPS_DIR = Path(__file__).resolve().parents[2] / "exps" / "pgo"


def _load_curve_points(log_path: Path) -> tuple[list[float], list[float], list[float], list[float]]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")

    try:
        structured = json.loads(text)
    except json.JSONDecodeError:
        structured = None

    if isinstance(structured, list):
        epochs = [float(e["epoch"]) for e in structured if "epoch" in e and "loss" in e]
        losses = [float(e["loss"]) for e in structured if "epoch" in e and "loss" in e]
        evals = [e for e in structured if "val_avg_mAP" in e]
        eval_epochs = [float(e.get("epoch", i + 1)) for i, e in enumerate(evals)]
        maps = [float(e["val_avg_mAP"]) * 100 for e in evals]
        return epochs, losses, eval_epochs, maps

    epochs: list[float] = []
    losses: list[float] = []
    eval_epochs: list[float] = []
    maps: list[float] = []
    pending_map: float | None = None

    for line in text.splitlines():
        m = re.search(r"\[(\d+)\]\[(\d+)/(\d+)\].*?\bLoss=([0-9.]+)", line)
        if m:
            epoch = int(m.group(1)) + int(m.group(2)) / max(1, int(m.group(3)))
            epochs.append(epoch)
            losses.append(float(m.group(4)))
            continue

        m = re.search(r"Epoch\s+(\d+)\s+finished,.*?\bLoss=([0-9.]+)", line)
        if m:
            epochs.append(float(int(m.group(1)) + 1))
            losses.append(float(m.group(2)))
            continue

        m = re.search(r"Average-mAP:\s+([0-9.]+)\s+\(%\)", line)
        if m:
            pending_map = float(m.group(1))
            continue

        m = re.search(r"epoch:\s+(\d+),\s+mAP:", line)
        if m and pending_map is not None:
            eval_epochs.append(float(m.group(1)))
            maps.append(pending_map)
            pending_map = None

    if pending_map is not None:
        eval_epochs.append(float(len(maps) + 1))
        maps.append(pending_map)

    return epochs, losses, eval_epochs, maps


def plot_training_curves(rows: list[dict], path: Path, exps_dir: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    exps_dir = exps_dir or EXPS_DIR
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    representative = ["E01_AF_src_b2", "E05_GDTAD_src_b2", "E09_CSCAN-T_src_b2", "E10_CSCAN-M_src_b2"]
    colors = ["#4472C4", "#ED7D31", "#A5A5A5", "#FFC000"]
    labels_map = {
        "E01_AF_src_b2": "ActionFormer",
        "E05_GDTAD_src_b2": "GDTAD",
        "E09_CSCAN-T_src_b2": "CSCAN-T",
        "E10_CSCAN-M_src_b2": "CSCAN-M",
    }

    for label, color in zip(representative, colors):
        match = [r for r in rows if r["label"] == label]
        if not match:
            continue
        log_path = exps_dir / match[0]["work_dir"] / "outputs" / "log.json"
        if not log_path.exists():
            continue

        epochs, losses, eval_epochs, maps_vals = _load_curve_points(log_path)
        if epochs:
            ax1.plot(epochs, losses, color=color, label=labels_map.get(label, label), linewidth=1.5)

        if eval_epochs:
            ax2.plot(eval_epochs, maps_vals, color=color, label=labels_map.get(label, label),
                     linewidth=1.5, marker="o", markersize=4)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.set_title("Training Loss Curves")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Avg mAP (%)")
    ax2.set_title("Validation mAP Curves")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
