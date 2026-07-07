import pandas as pd
import numpy as np
import json
import yaml
import torch

def calc_iou(p_t0, p_t1, g_t0, g_t1):
    # 完整区间
    max_t = max(p_t1, g_t1)
    min_t = min(p_t0, g_t0)
    # 重叠部分
    max_ti = min(p_t1, g_t1)
    min_ti = max(p_t0, g_t0)
    
    union = max_t - min_t
    intersection = max(0, max_ti - min_ti)
    
    iou = intersection / union
    return iou

def get_gt(pred_t, db, iou_thresh=0.01):
    # pred_t = np.array([category_id, begin_time, end_time])
    pred_class = pred_t[0]
    pred_begin = pred_t[1]
    pred_end = pred_t[2]
    
    n_gt = len(db["annotations"])
    
    """
    {"subset": "Validation", "video_path": "/home1/share/filtered/data_part1/", "duration": 901.0749999999999, "fps": 23.240018866354077, 
        "annotations": [{"segment": [596.0, 698.0], "label_id": 0, "label": "up"}]}
    """
    best_iou = iou_thresh
    best_gt_idx = None
    best_gt = None
    #print(best_iou)
    for gt_idx in range(n_gt):
        gt_class = db["annotations"][gt_idx]["label_id"]
        gt_begin = db["annotations"][gt_idx]["segment"][0]
        gt_end = db["annotations"][gt_idx]["segment"][1]
        if gt_class == pred_class:
            iou = calc_iou(pred_begin, pred_end, gt_begin, gt_end)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
                best_gt = [gt_class, gt_begin, gt_end]
    return best_gt, best_gt_idx

def adaptive_score_thresh(result_dict, score_thresh=(0.2, 0.2, 0.2)):
    vid = result_dict["video_id"]
    new_segments = []
    new_scores = []
    new_labels = []
    for i in range(len(result_dict["scores"])):
        seg = result_dict["segments"][i]
        score = result_dict["scores"][i]
        label = result_dict["labels"][i]
        if (int(label) == 0 and score > score_thresh[0]) or \
            (int(label) == 1 and score > score_thresh[1]) or \
            ((int(label) == 2 and score > score_thresh[2])):
            new_segments.append(seg.cpu().numpy())
            new_scores.append(score.cpu().numpy())
            new_labels.append(label.cpu().numpy())

    segments = torch.Tensor(np.array(new_segments))
    scores = torch.Tensor(np.array(new_scores))
    labels = torch.Tensor(np.array(new_labels))

    result_dict["segments"] = segments
    result_dict["scores"] = scores
    result_dict["labels"] = labels

    return result_dict

def calc_detect_result(cfg, result_file, min_iou=0.01):
    json_file = cfg["dataset"]["common"]["anno_file"]
    with open(json_file, "r") as f:
        gt_db = json.load(f)
        gt_db = gt_db["database"]
    df = pd.read_csv(result_file)
    
    # 每个动作类别分别统计pred和gt， 统计fp和tp
    gt_is_right = {}
    n_gt_all = np.zeros(6)
    n_video = 0
    for vid, vinfo in gt_db.items():
        gts = []
        if vinfo["subset"] != cfg["dataset"]["test"]["subset_name"]:
            continue
        n_video += 1
        for anno in vinfo["annotations"]:
            gt_class = anno["label_id"]
            gt_begin = anno["segment"][0]
            gt_end = anno["segment"][1]
            gts.append([gt_class, gt_begin, gt_end, 0])
            n_gt_all[gt_class] += 1
        gts = np.stack(gts, axis=0)
        gt_is_right[vid] = gts
    
    
    pred_is_right = {}    
    for row in df.iterrows():
        row = row[1] # dict
        vid = row["video_id"]
        begin_time = row["begin_time(s)"]
        end_time = row["end_time(s)"]
        category_id = row["category_id"]
        label = row["label"]
        db = gt_db[vid]
        
        if vid not in pred_is_right.keys():
            pred_is_right[vid] = {cid:[0,0] for cid in range(6)} # 第一位是tp, 第二位是fp
        
        pred_t = np.array([category_id, begin_time, end_time])
        gt_t, gt_idx = get_gt(pred_t, db, min_iou) # 一个预测，找到最接近的gt，iou必须大于min_iou，如果没找到返回none
        if gt_t is not None:
            gt_is_right[vid][gt_idx][-1] = 1 # gt正确计数
            pred_is_right[vid][category_id][0] += 1 # tp
        else:
            pred_is_right[vid][category_id][1] += 1 # fp
    
    # 统计gt一共多少正确的
    gt_right_each_cid = np.zeros(6)
    for v_is_right in gt_is_right.values():
        # v_is_right是一个nx4的nparray # [gt_class, gt_begin, gt_end, 0/1]  0代表没被检测出 1代表被检测出
        for cid in range(6):
            sub_results = v_is_right[v_is_right[:,0] == cid]
            if len(sub_results) > 0:
                gt_right_each_cid[cid] += sub_results[:,-1].sum()
    
    # 统计pred的tp和fp
    pred_right_each_cid = np.zeros(6)
    pred_false_each_cid = np.zeros(6)
    for v_is_right in pred_is_right.values():
        for cid in range(6):
            pred_right_each_cid[cid] += v_is_right[cid][0]
            pred_false_each_cid[cid] += v_is_right[cid][1]
    
    #print(n_gt_all, gt_right_each_cid, pred_right_each_cid, pred_false_each_cid)
    id_to_label = {
        0: "登高",
        1: "验电",
        2: "挂接地线",
        3: "下杆",
        4: "取接地线"
    }
    acc_0 = 100*gt_right_each_cid[0]/n_gt_all[0]
    acc_1 = 100*gt_right_each_cid[1]/n_gt_all[1]
    acc_2 = 100*gt_right_each_cid[2]/n_gt_all[2]
    acc_3 = 100*gt_right_each_cid[3]/n_gt_all[3]
    acc_4 = 100*gt_right_each_cid[4]/n_gt_all[4]
    n_act_right = gt_right_each_cid[0] + gt_right_each_cid[1] + gt_right_each_cid[2] + gt_right_each_cid[3] + gt_right_each_cid[4]
    n_act = n_gt_all[0] + n_gt_all[1] + n_gt_all[2] + n_gt_all[3] + n_gt_all[4]
    mr_0 =  pred_false_each_cid[0] / n_gt_all[0]
    mr_1 =  pred_false_each_cid[1] / n_gt_all[1]
    mr_2 =  pred_false_each_cid[2] / n_gt_all[2]
    mr_3 =  pred_false_each_cid[3] / n_gt_all[3]
    mr_4 =  pred_false_each_cid[4] / n_gt_all[4]
    all_mr = (pred_false_each_cid[0] + pred_false_each_cid[1] + pred_false_each_cid[2] + pred_false_each_cid[3] + pred_false_each_cid[4]) / n_act
    
    s0 = f"""检测视频共 {n_video} 条, 包含目标动作实例共 {int(n_act)} 个, 其中:
    
        登高    \t{int(n_gt_all[0])} 个,    \t正确识别率 {acc_0:.02f}%， 误检比 {mr_0:.02f};
        验电    \t{int(n_gt_all[1])} 个，   \t正确识别率 {acc_1:.02f}%， 误检比 {mr_1:.02f};
        挂接地线 \t{int(n_gt_all[2])} 个,    \t正确识别率 {acc_2:.02f}%， 误检比 {mr_2:.02f};
        下杆    \t{int(n_gt_all[3])} 个,    \t正确识别率 {acc_3:.02f}%， 误检比 {mr_3:.02f};
        取接地线 \t{int(n_gt_all[4])} 个,    \t正确识别率 {acc_4:.02f}%， 误检比 {mr_4:.02f};
        
        实例平均正确识别率 {100*n_act_right/n_act:.02f}%, 平均误检比 {all_mr:.02f}。
        """
    # 验电    \t{int(n_gt_all[1])} 个,    \t正确识别率 {acc_1:.02f}%;
    print(s0)
        

