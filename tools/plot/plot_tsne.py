"""Fig 6: tSNE Feature Visualization — backbone features before/after DAD, colored by domain.

Loads a GDTAD checkpoint, runs a forward pass on test data, extracts features
with and without DAD, and plots tSNE side-by-side.
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
EXPS_DIR = ROOT / "exps" / "pgo"


def _build_model_from_config(config_path: Path, checkpoint_path: Path):
    """Instantiate GDTADActionFormer and load checkpoint."""
    import yaml
    from tadlib.core.config import load_config
    from tadlib.models import build_model

    cfg = load_config(str(config_path))
    model = build_model(cfg.model, cfg.dataset)
    state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if "state_dict_ema" in state:
        model.load_state_dict(state["state_dict_ema"], strict=False)
    elif "state_dict" in state:
        model.load_state_dict(state["state_dict"], strict=False)
    model.eval()
    return model


def _load_test_features(anno_file: str, feature_dir: str, max_samples: int = 500):
    """Load test-set features and domain labels."""
    import yaml

    with open(ROOT / anno_file) as f:
        db = json.load(f)["database"]

    test_items = [(vid, info) for vid, info in db.items() if info.get("subset") == "testing"]
    domain_map = {}
    features = []
    domain_labels = []

    for vid, info in test_items[:max_samples]:
        feat_path = ROOT / feature_dir / f"{vid}.npy"
        if not feat_path.exists():
            continue
        feat = np.load(feat_path)
        feat_t = torch.from_numpy(feat).float()
        features.append(feat_t)
        dom = info.get("domain", "unknown")
        if dom not in domain_map:
            domain_map[dom] = len(domain_map)
        domain_labels.append(domain_map[dom])

    return features, domain_labels, domain_map


def plot_tsne(rows: list[dict], path: Path, max_samples: int = 300) -> None:
    """Generate tSNE plot of features before and after DAD.

    Requires a trained GDTAD checkpoint (E05_GDTAD_src_b2).
    Falls back gracefully if checkpoint or sklearn is missing.
    """
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("[plot_tsne] scikit-learn not available, skipping tSNE plot")
        return

    import matplotlib.pyplot as plt

    gdtad_row = next((r for r in rows if r["label"] == "E05_GDTAD_src_b2"), None)
    if not gdtad_row or gdtad_row.get("status") != "ok":
        print("[plot_tsne] GDTAD results not available, skipping")
        return

    work_dir = EXPS_DIR / gdtad_row["work_dir"]
    config_path = work_dir / "config.yaml"
    ckpt_dir = work_dir / "checkpoint"

    if not config_path.exists():
        print(f"[plot_tsne] config not found: {config_path}")
        return

    # Find best checkpoint
    ckpts = sorted(ckpt_dir.glob("epoch_*.pth")) if ckpt_dir.exists() else []
    if not ckpts:
        print(f"[plot_tsne] no checkpoint found in {ckpt_dir}")
        return
    ckpt_path = ckpts[-1]  # use latest

    try:
        import yaml
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        anno_file = cfg["dataset"]["common"]["anno_file"]
        feat_dir = cfg["dataset"]["common"]["data_path"]
    except Exception:
        print("[plot_tsne] failed to read config")
        return

    # Load test features
    features, domain_labels, domain_map = _load_test_features(anno_file, feat_dir, max_samples)
    if len(features) < 10:
        print(f"[plot_tsne] insufficient features ({len(features)}), skipping")
        return

    # Build model
    try:
        model = _build_model_from_config(config_path, ckpt_path)
    except Exception as e:
        print(f"[plot_tsne] failed to load model: {e}")
        return

    # Extract features with and without DAD
    feats_before = []
    feats_after = []
    model_device = next(model.parameters()).device

    with torch.no_grad():
        for feat in features:
            feat = feat.unsqueeze(0).to(model_device)
            mask = torch.ones(1, feat.size(-1), device=model_device)

            # Before DAD: backbone features from padded input
            x_pad, _ = model.pad_data([feat.squeeze(0)], [mask.squeeze(0)])
            x_pad = x_pad.unsqueeze(0)

            # After DAD
            if hasattr(model, 'domain_adapter'):
                adapted, _ = model.domain_adapter(x_pad, mask)
                feats_after.append(adapted.squeeze(0).mean(dim=-1).cpu().numpy())
            feats_before.append(x_pad.squeeze(0).mean(dim=-1).cpu().numpy())

    if len(feats_before) < 10:
        print("[plot_tsne] not enough features extracted")
        return

    feats_before = np.stack(feats_before)
    domain_labels = np.array(domain_labels[:len(feats_before)])

    # tSNE
    tsne = TSNE(n_components=2, perplexity=min(30, len(feats_before) - 1), random_state=42)
    coords_before = tsne.fit_transform(feats_before)

    fig, axes = plt.subplots(1, 2 if len(feats_after) > 0 else 1, figsize=(12 if len(feats_after) > 0 else 6, 5))
    if len(feats_after) == 0:
        axes = [axes]

    cmap = plt.cm.tab10
    dom_names = {v: k for k, v in domain_map.items()}

    for ax, coords, title in [
        (axes[0], coords_before, "Before DAD (Backbone Features)"),
    ]:
        for dom_id in sorted(set(domain_labels)):
            mask = domain_labels == dom_id
            ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.6,
                       color=cmap(dom_id % 10), label=dom_names.get(dom_id, f"dom_{dom_id}"))
        ax.set_title(title)
        ax.legend(markerscale=3, fontsize=7, loc="upper right")

    if len(feats_after) > 0:
        coords_after = tsne.fit_transform(np.stack(feats_after))
        for dom_id in sorted(set(domain_labels)):
            mask = domain_labels == dom_id
            axes[1].scatter(coords_after[mask, 0], coords_after[mask, 1], s=8, alpha=0.6,
                           color=cmap(dom_id % 10), label=dom_names.get(dom_id, f"dom_{dom_id}"))
        axes[1].set_title("After DAD (Decoupled Features)")
        axes[1].legend(markerscale=3, fontsize=7, loc="upper right")

    fig.suptitle("tSNE Feature Visualization on PGO source_b2 Test Set")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[plot_tsne] saved to {path}")
