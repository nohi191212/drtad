"""Fig 7: Domain Confusion Matrix — domain classifier predictions on test set.

Uses the GDTAD model's domain_predictor head to classify domain labels
on test data, producing a confusion matrix that reveals domain leakage.
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
EXPS_DIR = ROOT / "exps" / "pgo"


def plot_domain_confusion(rows: list[dict], path: Path, max_samples: int = 500) -> None:
    """Generate domain confusion matrix from GDTAD's domain predictor."""
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    except ImportError:
        print("[plot_domain_confusion] scikit-learn not available, skipping")
        return

    gdtad_row = next((r for r in rows if r["label"] == "E05_GDTAD_src_b2"), None)
    if not gdtad_row or gdtad_row.get("status") != "ok":
        print("[plot_domain_confusion] GDTAD results not available, skipping")
        return

    work_dir = EXPS_DIR / gdtad_row["work_dir"]
    config_path = work_dir / "config.yaml"
    ckpt_dir = work_dir / "checkpoint"

    if not config_path.exists():
        print(f"[plot_domain_confusion] config not found")
        return

    ckpts = sorted(ckpt_dir.glob("epoch_*.pth")) if ckpt_dir.exists() else []
    if not ckpts:
        print(f"[plot_domain_confusion] no checkpoint found")
        return

    try:
        import yaml
        from tadlib.core.config import load_config
        from tadlib.models import build_model

        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        model = build_model(cfg["model"], cfg["dataset"])
        state = torch.load(str(ckpts[-1]), map_location="cpu", weights_only=False)
        if "state_dict_ema" in state:
            model.load_state_dict(state["state_dict_ema"], strict=False)
        elif "state_dict" in state:
            model.load_state_dict(state["state_dict"], strict=False)
        model.eval()
    except Exception as e:
        print(f"[plot_domain_confusion] failed to load model: {e}")
        return

    # Load test data
    anno_file = cfg["dataset"]["common"]["anno_file"]
    with open(ROOT / anno_file) as f:
        db = json.load(f)["database"]

    test_items = [(vid, info) for vid, info in db.items() if info.get("subset") == "testing"]
    domain_map = {}
    all_preds = []
    all_labels = []

    feat_dir = cfg["dataset"]["common"]["data_path"]
    model_device = next(model.parameters()).device

    with torch.no_grad():
        for vid, info in test_items[:max_samples]:
            feat_path = ROOT / feat_dir / f"{vid}.npy"
            if not feat_path.exists():
                continue
            feat = torch.from_numpy(np.load(feat_path)).float().unsqueeze(0).to(model_device)
            mask = torch.ones(1, feat.size(-1), device=model_device)

            dom = info.get("domain", "unknown")
            if dom not in domain_map:
                domain_map[dom] = len(domain_map)
            all_labels.append(domain_map[dom])

            # Forward through adapter to get domain logits
            if hasattr(model, 'domain_adapter'):
                x_pad, _ = model.pad_data([feat.squeeze(0)], [mask.squeeze(0)])
                x_pad = x_pad.unsqueeze(0)
                _, losses = model.domain_adapter(x_pad, mask)
                # Re-run the frequency path to get logits
                pooled = model.domain_adapter._masked_avg(x_pad, mask)
                freq = torch.fft.rfft(x_pad.float(), dim=-1).abs().mean(dim=-1).to(x_pad.dtype)
                freq = model.domain_adapter.freq_proj(freq)
                logits = model.domain_adapter.domain_predictor(freq)
                pred = logits.argmax(dim=-1).item()
            else:
                pred = 0
            all_preds.append(pred)

    if len(all_labels) < 5:
        print("[plot_domain_confusion] insufficient samples")
        return

    # Build confusion matrix
    dom_names = [k for k, v in sorted(domain_map.items(), key=lambda x: x[1])]
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(dom_names))))
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm_norm, display_labels=dom_names)
    disp.plot(cmap="Blues", ax=ax, values_format=".2f", colorbar=True)
    ax.set_title("Domain Classification Confusion Matrix\n(GDTAD on PGO source_b2 Test Set)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[plot_domain_confusion] saved to {path}")
