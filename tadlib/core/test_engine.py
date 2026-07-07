import os
import copy
import json
import tqdm
import torch
import torch.distributed as dist

from .register import build_classifier
from .experiment import ExperimentManager
from ..models.utils import batched_nms
from ..evaluations import build_evaluator


def _to_device(data_dict, device):
    """Move tensor values (including nested lists of tensors) to *device* in-place."""
    for key, value in data_dict.items():
        if isinstance(value, torch.Tensor):
            data_dict[key] = value.to(device, non_blocking=True)
        elif isinstance(value, (list, tuple)):
            data_dict[key] = [
                v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for v in value
            ]
    return data_dict


def eval_one_epoch(
    test_loader,
    model,
    cfg,
    exp_manager: ExperimentManager,
    model_ema=None,
):
    """Inference and Evaluation the model"""
    
    # get environmental variables
    world_size = exp_manager.world_size
    local_rank = exp_manager.local_rank

    # load the ema dict for evaluation
    if model_ema != None:
        current_dict = copy.deepcopy(model.state_dict())
        model.load_state_dict(model_ema.module.state_dict())

    # external classifier
    if "external_cls" in cfg["post_processing"]:
        if cfg["test"]["external_cls"] != None:
            external_cls = build_classifier(cfg["post_processing"]["external_cls"])
    else:
        external_cls = test_loader.dataset.class_map
        
    # whether the testing dataset is sliding window
    # cfg['test']['sliding_window'] = isinstance(test_loader.dataset, SlidingWindowDataset)
    cfg['post_processing']['sliding_window'] = False

    # model forward
    model.eval()
    device = next(model.parameters()).device
    result_dict = {}
    for data_dict in tqdm.tqdm(test_loader, disable=(local_rank != 0)):
        data_dict = _to_device(data_dict, device)
        with torch.no_grad():
            results = model(
                **data_dict,
                return_loss=False,
                infer_cfg=cfg["inference"],
                post_cfg=cfg["post_processing"],
                ext_cls=external_cls,
            )
            # print(result_dict)
        # update the result dict
        for k, v in results.items():
            if k in result_dict.keys():
                result_dict[k].extend(v)
            else:
                result_dict[k] = v

    # result_dict = gather_ddp_results(world_size, result_dict, cfg["post_processing"])

    # load back the normal model dict
    if model_ema != None:
        model.load_state_dict(current_dict)

    if local_rank == 0:
        result_eval = dict(results=result_dict)
        if cfg["post_processing"]["save_predictions"]:
            result_path = os.path.join(exp_manager.output_dir, "result_detection.json")
            try:
                with open(result_path, "w") as out:
                    json.dump(result_eval, out)
            except:
                print(result_eval)
                
        # build evaluator
        evaluator = build_evaluator(dict(prediction_filename=result_eval, **cfg["dataset"]["evaluation"]))
        # evaluate and output
        exp_manager.info("Evaluation starts...")
        metrics_dict = evaluator.evaluate()
        evaluator.logging(exp_manager)
        if cfg["post_processing"]["save_predictions"]:
            result_eval["mAP"] = {
                str(tiou): float(metrics_dict[f"mAP@{tiou}"])
                for tiou in cfg["dataset"]["evaluation"]["tiou_thresholds"]
                if f"mAP@{tiou}" in metrics_dict
            }
            result_eval["mAP"]["average"] = float(metrics_dict["average_mAP"])
            result_eval["mAP"]["Avg_mAP"] = float(metrics_dict["average_mAP"])
            with open(result_path, "w") as out:
                json.dump(result_eval, out)
        return metrics_dict['average_mAP']



def gather_ddp_results(world_size, result_dict, post_cfg):
    gather_dict_list = [None for _ in range(world_size)]
    dist.all_gather_object(gather_dict_list, result_dict)
    result_dict = {}
    for i in range(world_size):  # update the result dict
        for k, v in gather_dict_list[i].items():
            if k in result_dict.keys():
                result_dict[k].extend(v)
            else:
                result_dict[k] = v

    # do nms for sliding window, if needed
    if post_cfg["sliding_window"] == True and post_cfg["nms"] is not None:
        # assert sliding_window=True
        tmp_result_dict = {}
        for k, v in result_dict.items():
            segments = torch.Tensor([data["segment"] for data in v])
            scores = torch.Tensor([data["score"] for data in v])
            labels = []
            class_idx = []
            for data in v:
                if data["label"] not in class_idx:
                    class_idx.append(data["label"])
                labels.append(class_idx.index(data["label"]))
            labels = torch.Tensor(labels)

            segments, scores, labels = batched_nms(segments, scores, labels, **post_cfg["nms"])

            results_per_video = []
            for segment, label, score in zip(segments, labels, scores):
                # convert to python scalars
                results_per_video.append(
                    dict(
                        segment=[round(seg.item(), 2) for seg in segment],
                        label=class_idx[int(label.item())],
                        score=round(score.item(), 4),
                    )
                )
            tmp_result_dict[k] = results_per_video
        result_dict = tmp_result_dict
    return result_dict
