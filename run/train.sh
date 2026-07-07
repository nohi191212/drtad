# CUDA_VISIBLE_DEVICES=1
# torchrun \
#     --nnodes=1 \
#     --nproc_per_node=1 \
#     --master_addr=127.0.0.1 \
#     --master_port=45671 \
#     tadlib/train.py \
#     --config configs/temp/cscan/cscan_transformer_4.yaml

CUDA_VISIBLE_DEVICES=1
torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --master_addr=127.0.0.1 \
    --master_port=45671 \
    tadlib/train.py \
    --config configs/temp/risk_estimator/risk_estimator_4019.yaml