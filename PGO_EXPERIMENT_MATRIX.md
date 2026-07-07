# PGO Experiment Matrix

This note summarizes the runnable experiment groups generated for the PGO DG-TAD study.

## Current Defaults

- `epoch=10`
- `batch_size=8`
- one GPU runs one experiment
- multiple experiments can run in parallel through `run/train_pgo_matrix.sh`

## Generated Assets

- split manifest: `data/pgo_split_manifest.tsv`
- config manifest: `configs/temp/pgo/generated/manifest.tsv`
- result summary: `logs/pgo_matrix/pgo_results_summary.{csv,md,json}`

## Core Paper Tables

### 1. Source-domain leave-one-domain-out

Main benchmark table for the paper.

- `EXPERIMENT_SET=sample30_source_lodo`
- models:
  - `ActionFormer`
  - `CSCANTransformer`
  - `ActionMamba` (`cscan_mamba2` configs)
  - `GDTADActionFormer`

Run:

```bash
GPU_IDS=0,1,2,3 EXPERIMENT_SET=sample30_source_lodo bash run/train_pgo_matrix.sh
GPU_IDS=0,1,2,3 EXPERIMENT_SET=sample30_source_lodo bash run/test_pgo_matrix.sh
```

### 2. Difficulty-domain generalization

Supplementary table showing robustness to boundary quality.

- `EXPERIMENT_SET=sample30_difficulty_lodo`
- models:
  - `ActionFormer`
  - `GDTADActionFormer`

Run:

```bash
GPU_IDS=0,1 EXPERIMENT_SET=sample30_difficulty_lodo bash run/train_pgo_matrix.sh
```

### 3. Duration-domain generalization

Supplementary table showing robustness to temporal scale shift.

- `EXPERIMENT_SET=sample30_duration_lodo`
- models:
  - `ActionFormer`
  - `GDTADActionFormer`

Run:

```bash
GPU_IDS=0,1 EXPERIMENT_SET=sample30_duration_lodo bash run/train_pgo_matrix.sh
```

## Ablations

### 4. GDTAD ablations on source-domain LODO

Recommended for the ablation section.

- `EXPERIMENT_SET=sample30_gdtad_ablation`
- variants:
  - `gdtad_actionformer`
  - `gdtad_actionformer_bases8`
  - `gdtad_actionformer_domw1`
  - `gdtad_actionformer_no_align`
  - `gdtad_actionformer_no_aug`
  - `gdtad_actionformer_no_basis_reg`

Run:

```bash
GPU_IDS=0,1,2,3 EXPERIMENT_SET=sample30_gdtad_ablation bash run/train_pgo_matrix.sh
```

## Smaller-Scale Validation

Use `sample10` groups for rapid iteration or sanity checks before spending full compute on `sample30`.

- `sample10_source_lodo`
- `sample10_difficulty_lodo`
- `sample10_duration_lodo`
- `sample10_gdtad_ablation`

## Dry Run

Print scheduling decisions without starting training:

```bash
DRY_RUN=1 GPU_IDS=0,1 EXPERIMENT_SET=sample30_source_lodo bash run/train_pgo_matrix.sh
```

## Suggested Execution Order

1. `sample30_source_lodo`
2. `sample30_gdtad_ablation`
3. `sample30_difficulty_lodo`
4. `sample30_duration_lodo`
5. `sample10_*` groups only when quick regression checks are needed

## After Training

Refresh the summary files:

```bash
python tools/summarize_pgo_results.py
```
