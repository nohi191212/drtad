# # 第一步，转换标注格式
# python data/csg/annotations/1_xlsx_transfer.py \
#     --excel_file data/csg/annotations/2025-03-05122833.xlsx \
#     --output_file data/csg/annotations/csg_2025-03-05122833_origin.json

# # 第二步，根据json产生video_list.txt
# python data/csg/annotations/2_gen_videolist.py \
#     --json_file data/csg/annotations/csg_2025-03-05122833_origin.json \
#     --output_file data/csg/annotations/csg_2025-03-05122833_videolist.txt

# # 第三步，抽取特征
# python extract_mae_feature.py \
#     --video_input data/csg/annotations/csg_2025-03-05122833_videolist.txt \
#     --mae_type vit_base_patch16_224 --mae_ckpt weights/vit_b_k710_dl_from_giant.pth \
#     --feat_dir data/csg/mae_features_4x_bottom_yolo11 \
#     --yolo_model weights/yolo11m_finetune.pt \
#     --n_process_per_gpu 2 --feat_stride 4 --num_frames 16 --downsample_rate 4

# 第四步，加入训练需要的关键信息
# python data/csg/annotations/4_add_key_info.py \
#     --json_file data/csg/annotations/csg_2025-03-05122833_origin.json \
#     --output_file data/csg/annotations/csg_2025-03-05122833.json \
#     --feat_dir data/csg/mae_features_4x_bottom_yolo11 \
#     --downsample_rate 4 

# 第五步，合并原来的数据集json文件
# python data/csg/annotations/5_merge_json.py \
#     --json_file_1 data/csg/annotations/csg_4019.json \
#     --json_file_2 data/csg/annotations/csg_2025-03-05122833.json \
#     --output_file data/csg/annotations/csg_4019_test.json

# 第六步，统计相关信息
# python data/csg/annotations/6_statistics.py \
#     --json_file data/csg/annotations/csg_4716_merge.json \
#     --output_file data/csg/annotations/csg_4716_merge.json



