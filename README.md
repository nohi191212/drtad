# TADLib

TADLib is a PyTorch-based project for Temporal Action Detection (TAD). This repository includes model configurations for ActionFormer, ActionMamba, CSCAN Transformer, and CSCAN Mamba, together with training, testing, and feature extraction workflows for CSG power operation videos.

## Project Structure

```text
TADLib/
├── configs/                 # Model, dataset, and inference configs
│   ├── base/                # Base model and dataset configs
│   ├── temp/                # Experiment-specific configs
│   └── stream_infer/        # Streaming inference configs
├── feature/                 # VideoMAE feature extraction code
├── packages/                # Local dependencies: mamba, causal-conv1d, nms, timm
├── run/                     # Example scripts for training, testing, and preprocessing
├── tadlib/                  # Core training, testing, model, dataset, and evaluation code
├── tools/                   # Model conversion and ACL inference tools
├── installation.sh          # Linux/CUDA installation script
└── requirements.txt         # Python dependency version record
```

## Environment Setup

Linux + CUDA is recommended. The training and testing entry points initialize distributed training with `torchrun` and `nccl`, so even single-GPU testing should be launched with `torchrun`.

Quick installation:

```bash
conda create -n tadlib python=3.9.21 -y
conda activate tadlib

bash installation.sh
```

`installation.sh` installs PyTorch 2.0.1 with CUDA 11.8 and builds the local dependencies under `packages/`. For manual installation, follow the same order:

```bash
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

cd packages/causal-conv1d && python setup.py install && cd ../..
cd packages/mamba && python setup.py install && cd ../..
cd packages/nms_1d_cpu && python setup.py install && cd ../..
cd packages/timm && pip install -e . && cd ../..
```

## Pretrained Weights

The pretrained CSCAN Mamba weights are available on ModelScope:

<https://www.modelscope.cn/models/nohi191212/CSCAN_Mamba/files>

After downloading, place the checkpoint files under `weights/` in the project root:

```text
TADLib/
└── weights/
    └── cscan_mamba2_4019_0.6353.pth
```

Recommended test config:

```text
configs/temp/cscan/cscan_mamba2_4019.yaml
```

Corresponding checkpoint:

```text
weights/cscan_mamba2_4019_0.6353.pth
```

Note: `tadlib/test.py` loads `state_dict_ema` from the checkpoint by default. If you use a self-trained or converted checkpoint, make sure it contains this field, or update the checkpoint loading logic accordingly.

## Data Preparation

The dataset and feature files are not included in this repository. Prepare the `data/` directory manually. The current configs mainly read `.npy` features, and each feature filename must match the `video_id` in the annotation JSON.

Recommended layout:

```text
TADLib/
└── data/
    └── csg/
        ├── annotations/
        │   ├── csg_4019.json
        │   └── category_idx.txt
        └── mae_features_4x_bottom_yolo11/
            ├── video_001.npy
            └── video_002.npy
```

The annotation file should contain a `database` field. A THUMOS-style example:

```json
{
  "database": {
    "video_001": {
      "subset": "training",
      "duration": 120.0,
      "frame": 3000,
      "annotations": [
        {
          "segment": [10.0, 20.0],
          "label": "action_name"
        }
      ]
    }
  }
}
```

Before running, check the dataset paths in the config file, especially:

```yaml
dataset:
  common:
    anno_file: "data/csg/annotations/csg_4019.json"
    data_path: "data/csg/mae_features_4x_bottom_yolo11"
```

Some configs still contain absolute paths from the original development machine, such as `/home1/...` or `/home3/...`. Replace them with your local paths before running.

## Testing

Single-GPU testing for CSCAN Mamba:

```bash
CUDA_VISIBLE_DEVICES=0 torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    tadlib/test.py \
    --config configs/temp/cscan/cscan_mamba2_4019.yaml \
    --ckpt weights/cscan_mamba2_4019_0.6353.pth
```

Test outputs are written to the `work_dir` defined in the config:

```text
exps/cscan_mamba2_4019/
├── config.yaml
├── checkpoint/
└── outputs/
    ├── log.json
    └── result_detection.json
```

## Training

Single-GPU training example:

```bash
CUDA_VISIBLE_DEVICES=0 torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --master_addr=127.0.0.1 \
    --master_port=45671 \
    tadlib/train.py \
    --config configs/temp/cscan/cscan_mamba2_4019.yaml
```

For multi-GPU training, set `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` to the number of GPUs. Example for 4 GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
    --nnodes=1 \
    --nproc_per_node=4 \
    --master_addr=127.0.0.1 \
    --master_port=45671 \
    tadlib/train.py \
    --config configs/temp/cscan/cscan_mamba2_4019.yaml
```

Training checkpoints are saved to:

```text
<work_dir>/checkpoint/epoch_<epoch>_<mAP>.pth
```

`work_dir` is configured in the YAML file. For example:

```yaml
work_dir: "exps/cscan_mamba2_4019"
```

## Configuration

Common experiment configs are under `configs/temp/`:

```text
configs/temp/actionformer/       # ActionFormer configs
configs/temp/actionmamba/        # ActionMamba configs
configs/temp/cscan/              # CSCAN Transformer / CSCAN Mamba configs
configs/temp/risk_estimator/     # Risk estimator configs
```

Base model configs are under `configs/base/detectors/`:

```text
actionformer.yaml
actionmamba.yaml
cscan_transformer.yaml
cscan_mamba2.yaml
risk_estimator.yaml
```

Common fields to update:

```yaml
model:
  backbone:
    in_channels: 1536

dataset:
  common:
    anno_file: "data/csg/annotations/csg_4019.json"
    data_path: "data/csg/mae_features_4x_bottom_yolo11"

work_dir: "exps/cscan_mamba2_4019"
```

If you change the feature dimension, update `model.backbone.in_channels` accordingly.

## Feature Extraction

Feature extraction entry point:

```bash
torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    feature/extract_mae_feature.py \
    --config configs/YOUR_EXTRACT_CONFIG.yaml
```

The feature extraction config must contain `extract_cfg`. Example:

```yaml
extract_cfg:
  video_input: "data/csg/videos"
  feat_dir: "data/csg/mae_features_4x_bottom_yolo11"
  mae_type: "vit_base_patch16_224"
  mae_ckpt: "weights/vit_b_k710_dl_from_giant.pth"
  yolo_model: "weights/yolo11m_finetune.pt"
  feat_stride: 4
  num_frames: 16
  downsample_rate: 4
  n_process_per_gpu: 2
```

`video_input` can be a video directory or a `.txt` file. If a `.txt` file is used, each line should contain one video path.

## Useful Scripts

The `run/` directory contains historical script examples:

```text
run/train.sh                 # Training example
run/test.sh                  # Testing example
run/process_anno.sh          # Annotation preprocessing example
run/extract_mae_features.sh  # Old feature extraction example
run/stream.sh                # Old streaming inference example
```

Some scripts keep old paths or old entry points. Prefer the commands in this README, and check that paths, configs, and checkpoints match before running a script.

## Notes

- `data/`, `weights/`, and `exps/` are usually not committed with the codebase. Create or download them manually.
- `tadlib/train.py` and `tadlib/test.py` initialize DDP, so launch them with `torchrun`.
- Testing currently uses the EMA checkpoint field `state_dict_ema`.
- After changing dataset paths, check `dataset.common.anno_file`, `dataset.common.data_path`, and `work_dir` first.
- If you see `Missing data: xxx.npy`, the video ID in the annotation file does not match the `.npy` filename, or `data_path` is incorrect.
