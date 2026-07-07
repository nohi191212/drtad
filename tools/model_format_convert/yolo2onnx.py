import argparse
from ultralytics import YOLO
import shutil

def parse_args():
    parser = argparse.ArgumentParser(description='Convert YOLOv5 models to ONNX format')
    parser.add_argument('--model', type=str, default='yolov5s.pt', help='path to YOLOv5 model')
    parser.add_argument('--output', type=str, default='yolov5s.onnx', help='path to output ONNX model')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()
    model = YOLO(args.model)
    out_model = model.export(format="onnx", dynamic=True, device='cpu')
    shutil.move(out_model, args.output)
    print(f"Converted model saved to {args.output}")