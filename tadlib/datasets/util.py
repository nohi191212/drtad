import numpy as np
import json
from .register import build_pipeline

class Compose:
    def __init__(self, pipeline: list) -> None:
        self._init_pipeline(pipeline)
        
    def _init_pipeline(self, pipeline):
        self.pipeline = [build_pipeline(cfg) for cfg in pipeline]

    def __call__(self, data):
        for transform in self.pipeline:
            data = transform(data)
        return data
    

def get_class_index(gt_json_path, class_map_path):
    with open(gt_json_path, "r") as f:
        anno = json.load(f)

    anno = anno["database"]
    class_map = []
    for video_name in anno.keys():
        if "annotations" in anno[video_name]:
            for tmpp_data in anno[video_name]["annotations"]:
                if tmpp_data["label"] not in class_map:
                    class_map.append(tmpp_data["label"])

    class_map.sort()
    f2 = open(class_map_path, "w")
    for name in class_map:
        f2.write(name + "\n")
    f2.close()
    return class_map



def filter_same_annotation(annotation):
    gt_segments = []
    gt_labels = []
    for gt_segment, gt_label in zip(annotation["gt_segments"].tolist(), annotation["gt_labels"].tolist()):
        if (gt_segment not in gt_segments) or (gt_label not in gt_labels):
            gt_segments.append(gt_segment)
            gt_labels.append(gt_label)
        else:
            if gt_labels[gt_segments.index(gt_segment)] != gt_label:
                gt_segments.append(gt_segment)
                gt_labels.append(gt_label)
            else:
                continue

    annotation = dict(
        gt_segments=np.array(gt_segments, dtype=np.float32),
        gt_labels=np.array(gt_labels, dtype=np.int32),
    )
    return annotation


if __name__ == "__main__":
    anno1 = dict(gt_segments=np.array([[3, 5], [3, 6], [3, 5]]), gt_labels=np.array([0, 1, 0]))
    print(filter_same_annotation(anno1))
    # output should be:
    # 'gt_segments': array([[3., 5.], [3., 6.]], dtype=float32),
    # 'gt_labels': array([0, 1], dtype=int32)}

    anno2 = dict(gt_segments=np.array([[3, 5], [3, 6], [3, 5]]), gt_labels=np.array([0, 1, 2]))
    print(filter_same_annotation(anno2))
    # output should be:
    # 'gt_segments': array([[3., 5.], [3., 6.], [3., 5.]], dtype=float32),
    # 'gt_labels': array([0, 1, 2], dtype=int32)}
