# torchrun \
#     --nnodes=1 \
#     --nproc_per_node=1 \
#     --rdzv_backend=c10d \
#     --rdzv_endpoint=localhost:0 \
#     tadlib/test.py \
#     --config configs/temp/cscan/cscan_transformer_4720.yaml \
#     --ckpt weights/cscan_transformer_4720_0.5988.pth

torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    tadlib/test.py \
    --config configs/temp/cscan/cscan_transformer_4.yaml \
    --ckpt weights/cscan_mamba2_4019_0.6353.pth