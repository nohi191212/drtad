CUDA_VISIBLE_DEVICES=0 \
torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --master_addr=127.0.0.1 \
    --master_port=45672 \
    tadlib/test_project.py \
    --config configs/temp/cscan/cscan_mamba2_4019.yaml \
    --ckpt /home3/caisihang/models/tad/cscan_mamba2_4019_0.6353.pth

# CUDA_VISIBLE_DEVICES=0 \
# torchrun \
#     --nnodes=1 \
#     --nproc_per_node=1 \
#     --master_addr=127.0.0.1 \
#     --master_port=45672 \
#     tadlib/test_project2.py \
#     --config configs/temp/risk_estimator/risk_estimator_4019.yaml \
#     --ckpt exps/risk_estimator_4019/checkpoint/epoch_34_0.4377.pth

# CUDA_VISIBLE_DEVICES=0 \
# torchrun \
#     --nnodes=1 \
#     --nproc_per_node=1 \
#     --master_addr=127.0.0.1 \
#     --master_port=45672 \
#     tadlib/test_project2.py \
#     --config configs/temp/risk_estimator/risk_estimator_4019.yaml \
#     --ckpt exps/risk_estimator_4019/checkpoint/epoch_34_0.4377.pth