#!/usr/bin/env python3
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import csv
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "temp" / "pgo"
OUTPUT_DIR = CONFIG_DIR / "generated"

SAMPLES = ("10", "30")
SOURCE_DOMAINS = ("all_domains", "source_b2", "source_discarded", "source_filtered", "source_other")
DIFFICULTY_DOMAINS = ("difficulty_easy", "difficulty_medium", "difficulty_hard")
DURATION_DOMAINS = ("duration_short", "duration_medium", "duration_long")
EXPERIMENT_GROUPS = {
    "source": SOURCE_DOMAINS,
    "difficulty": DIFFICULTY_DOMAINS,
    "duration": DURATION_DOMAINS,
}
MODELS = {
    "actionformer": {
        "template": "actionformer_pgo_sample{sample}.yaml",
        "model_type": "ActionFormer",
        "groups": ("source", "difficulty", "duration"),
    },
    "cscan_transformer": {
        "template": "cscan_transformer_pgo_sample{sample}.yaml",
        "model_type": "CSCANTransformer",
        "groups": ("source",),
    },
    "cscan_mamba2": {
        "template": "cscan_mamba2_pgo_sample{sample}.yaml",
        "model_type": "ActionMamba",
        "groups": ("source",),
    },
    "gdtad_actionformer": {
        "template": "actionformer_pgo_sample{sample}.yaml",
        "model_type": "GDTADActionFormer",
        "groups": ("source", "difficulty", "duration"),
        "domain_adapter": {
            "num_domains": 4,
            "num_bases": 4,
            "dom_loss_weight": 0.5,
            "align_loss_weight": 0.2,
            "aug_loss_weight": 0.2,
            "basis_loss_weight": 0.05,
        },
    },
    "gdtad_actionformer_bases8": {
        "template": "actionformer_pgo_sample{sample}.yaml",
        "model_type": "GDTADActionFormer",
        "groups": ("source",),
        "domain_adapter": {
            "num_domains": 4,
            "num_bases": 8,
            "dom_loss_weight": 0.5,
            "align_loss_weight": 0.2,
            "aug_loss_weight": 0.2,
            "basis_loss_weight": 0.05,
        },
    },
    "gdtad_actionformer_domw1": {
        "template": "actionformer_pgo_sample{sample}.yaml",
        "model_type": "GDTADActionFormer",
        "groups": ("source",),
        "domain_adapter": {
            "num_domains": 4,
            "num_bases": 4,
            "dom_loss_weight": 1.0,
            "align_loss_weight": 0.2,
            "aug_loss_weight": 0.2,
            "basis_loss_weight": 0.05,
        },
    },
    "gdtad_actionformer_no_align": {
        "template": "actionformer_pgo_sample{sample}.yaml",
        "model_type": "GDTADActionFormer",
        "groups": ("source",),
        "domain_adapter": {
            "num_domains": 4,
            "num_bases": 4,
            "dom_loss_weight": 0.5,
            "align_loss_weight": 0.0,
            "aug_loss_weight": 0.2,
            "basis_loss_weight": 0.05,
        },
    },
    "gdtad_actionformer_no_aug": {
        "template": "actionformer_pgo_sample{sample}.yaml",
        "model_type": "GDTADActionFormer",
        "groups": ("source",),
        "domain_adapter": {
            "num_domains": 4,
            "num_bases": 4,
            "dom_loss_weight": 0.5,
            "align_loss_weight": 0.2,
            "aug_loss_weight": 0.0,
            "basis_loss_weight": 0.05,
        },
    },
    "gdtad_actionformer_no_basis_reg": {
        "template": "actionformer_pgo_sample{sample}.yaml",
        "model_type": "GDTADActionFormer",
        "groups": ("source",),
        "domain_adapter": {
            "num_domains": 4,
            "num_bases": 4,
            "dom_loss_weight": 0.5,
            "align_loss_weight": 0.2,
            "aug_loss_weight": 0.2,
            "basis_loss_weight": 0.0,
        },
    },
}


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(data, path: Path):
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=False)


def build_generated_config(model_name: str, sample: str, domain: str, group_name: str):
    model_cfg = MODELS[model_name]
    template_path = CONFIG_DIR / model_cfg["template"].format(sample=sample)
    cfg = deepcopy(load_yaml(template_path))
    num_domains = 4 if group_name == "source" else 3

    stem = f"{model_name}_pgo_sample{sample}_{domain}"
    cfg["work_dir"] = f"exps/pgo/{stem}"
    cfg["model"]["type"] = model_cfg["model_type"]

    if "domain_adapter" in model_cfg:
        cfg["model"]["domain_adapter"] = deepcopy(model_cfg["domain_adapter"])
        cfg["model"]["domain_adapter"]["num_domains"] = num_domains
    elif "domain_adapter" in cfg["model"]:
        cfg["model"].pop("domain_adapter")

    if domain == "all_domains":
        anno_file = f"data/pgo_sample{sample}/annotations/pgo_sample{sample}.json"
    else:
        anno_file = f"data/pgo_sample{sample}/annotations/pgo_sample{sample}_{domain}.json"
    cfg["dataset"]["common"]["anno_file"] = anno_file

    # Keep generated experiments aligned with the paper-wide training budget.
    for split in ("train", "val", "test"):
        cfg["loader"][split]["batch_size"] = 8
    cfg["train"]["scheduler"]["warmup_epoch"] = 1
    cfg["train"]["scheduler"]["max_epoch"] = 10
    cfg["train"]["workflow"]["eval_start_epoch"] = 5
    cfg["train"]["workflow"]["eval_interval"] = 5

    output_path = OUTPUT_DIR / f"{stem}.yaml"
    dump_yaml(cfg, output_path)
    return {
        "config": str(output_path.relative_to(ROOT)),
        "model": model_name,
        "sample": sample,
        "group": group_name,
        "domain": domain,
        "work_dir": cfg["work_dir"],
        "anno_file": anno_file,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for sample in SAMPLES:
        for model_name in MODELS:
            for group_name in MODELS[model_name]["groups"]:
                for domain in EXPERIMENT_GROUPS[group_name]:
                    manifest_rows.append(build_generated_config(model_name, sample, domain, group_name))

    manifest_path = OUTPUT_DIR / "manifest.tsv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["config", "model", "sample", "group", "domain", "work_dir", "anno_file"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Generated {len(manifest_rows)} configs under {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
