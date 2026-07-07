# python tools/model_format_convert/yolo2onnx.py \
#     --model weights/yolo11m_6cls.pt \
#     --output weights/yolo11m_6cls.onnx

atc --model=weights/yolo11m_6cls.onnx \
    --framework=5 \
    --output=weights/yolo11m_6cls.om \
    --input_format=NCHW \
    --input_shape="images:1,3,640,640" \
    --soc_version=Ascend310P3 \
    --enable_scope_fusion_pass \
    --enable_single_stream \
    --precision_mode=force_fp16

atc --model=weights/yolo11m_obb_line.onnx \
    --framework=5 \
    --output=weights/yolo11m_obb_line.om \
    --input_format=NCHW \
    --input_shape="images:1,3,640,640" \
    --soc_version=Ascend310P3 \
    --enable_scope_fusion_pass \
    --enable_single_stream \
    --precision_mode=force_fp16