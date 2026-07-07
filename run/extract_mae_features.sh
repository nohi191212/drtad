CUDA_VISIBLE_DEVICES=1 \
python extract_mae_feature.py \
    --video_input /home3/caisihang/TADLib/test_videos/video_input \
    --mae_type vit_base_patch16_224 \
    --mae_ckpt /home3/caisihang/TADLib/weights/vit_b_k710_dl_from_giant.pth \
    --feat_dir /home3/caisihang/TADLib/data/csg/mae_feature_4x_negative_4

