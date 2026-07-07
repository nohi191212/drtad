import numpy as np
from .padding_dataset import PaddingDataset
from .util import filter_same_annotation
from .register import register_dataset


@register_dataset("PowerGridPaddingDataset")
class PowerGridPaddingDataset(PaddingDataset):
    def get_gt(self, video_info, thresh=0.0):
        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            if anno["label"] == "Ambiguous":
                continue
            gt_start = float(anno["segment"][0])
            gt_end = float(anno["segment"][1])

            if (not self.filter_gt) or (gt_end - gt_start > thresh):
                gt_segment.append([gt_start, gt_end])
                gt_label.append(self.class_map.index(anno["label"]))

        if len(gt_segment) == 0:  # have no valid gt
            return None
        else:
            annotation = dict(
                gt_segments=np.array(gt_segment, dtype=np.float32),
                gt_labels=np.array(gt_label, dtype=np.int32),
            )
            return filter_same_annotation(annotation)

    def __getitem__(self, index):
        video_name, video_info, video_anno = self.data_list[index]

        domain = video_info.get("domain", "unknown")
        domain_label = self.domain_map.get(domain, self.domain_map.get("unknown", 0))

        downsample_rate = 4
        feat_stride = self.snippet_stride * downsample_rate
        feat_offset = self.offset_frames / feat_stride
        if video_anno != {}:
            
            video_anno["gt_segments"] = video_anno["gt_segments"] * video_info["fps"] / feat_stride - feat_offset

        results = self.pipeline(
            dict(
                video_name=video_name,
                data_path=self.data_path,
                sample_stride=self.sample_stride,
                snippet_stride=feat_stride,
                fps=video_info["fps"],
                duration=video_info["duration"],
                domain=domain,
                domain_label=domain_label,
                domain_map=self.domain_map,
                offset_frames=self.offset_frames,
                **video_anno,
            )
        )
        return results
