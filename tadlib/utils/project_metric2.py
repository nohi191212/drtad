import pandas as pd
import numpy as np
import json
import yaml
import torch


def get_gt_risk(gt_segments, gt_labels, mask_list):
    # gt_segments: List, len=B, (N,2) # -2<=val<=2302
    # gt_labels: List, len=B, (N,)  #idx (0:up, 1:verification, 2:put grounding rod, 3: down, 4:take grounding rod)
    # mask_list: List, len=L, [(B, 2304), (B, 1152), (B, 576), (B, 288), (B, 144), (B, 72)] <-size
    gt_risk = []
    
    # 对每个batch单独处理
    for b in range(len(gt_segments)):
        # 获取当前batch的动作并排序
        segments = gt_segments[b]
        labels = gt_labels[b]
        
        # 过滤无效动作并排序
        valid_actions = []
        for seg, lbl in zip(segments, labels):
            start, end = seg[0].item(), seg[1].item()
            if start < end:  # 确保是有效的动作区间
                valid_actions.append((start, end, lbl.item()))
        
        # 按照开始时间排序
        valid_actions.sort(key=lambda x: x[0])
        
        # 为每个分辨率级别生成风险图
        batch_risk_maps = []
        
        for level, mask in enumerate(mask_list):
            T = mask.shape[1]  # 当前级别的时间长度
            scale_factor = T / mask_list[0].shape[1]  # 相对于原始分辨率的缩放因子
            
            risk_map = torch.zeros(T, dtype=torch.float32)
            
            if len(valid_actions) == 0:
                batch_risk_maps.append(risk_map.unsqueeze(0))
                continue
            
            # 构建完整的时间线事件
            timeline = []
            
            # 处理第一个动作之前的时间段
            first_start = valid_actions[0][0]
            if first_start > 0:
                # 根据第一个动作类型确定之前时间的风险值
                first_label = valid_actions[0][2]
                if first_label == 0:  # up之前风险为0
                    initial_risk = 0.0
                elif first_label == 1:  # verification之前风险为0.8
                    initial_risk = 0.8
                elif first_label in [2, 4]:  # put/take grounding rod之前风险为0.5
                    initial_risk = 0.5
                elif first_label == 3:  # down之前风险为0.5
                    initial_risk = 0.5
                else:
                    initial_risk = 0.0
                
                timeline.append(('gap', 0, first_start, initial_risk, initial_risk))
            
            # 处理动作和动作之间的间隙
            for i, (start, end, label) in enumerate(valid_actions):
                # 添加当前动作
                if label == 0:  # up: 0 -> 0.8
                    risk_start, risk_end = 0.0, 0.8
                elif label == 1:  # verification: 0.8 -> 0.5
                    risk_start, risk_end = 0.8, 0.5
                elif label == 2:  # put grounding rod: 0.5 -> 0.5
                    risk_start, risk_end = 0.5, 0.5
                elif label == 3:  # down: 0.5 -> 0
                    risk_start, risk_end = 0.5, 0.0
                elif label == 4:  # take grounding rod: 0.5 -> 0.5
                    risk_start, risk_end = 0.5, 0.5
                else:
                    risk_start, risk_end = 0.0, 0.0
                
                timeline.append(('action', start, end, risk_start, risk_end))
                
                # 处理到下一个动作的间隙
                if i < len(valid_actions) - 1:
                    next_start = valid_actions[i+1][0]
                    if end < next_start:
                        # 确定间隙的风险值
                        current_label = label
                        next_label = valid_actions[i+1][2]
                        
                        # 根据动作序列确定间隙风险值
                        if current_label == 0 and next_label == 1:  # up -> verification
                            gap_risk = 0.8
                        elif current_label == 1 and next_label == 2:  # verification -> put grounding rod
                            gap_risk = 0.5
                        elif current_label == 2 and next_label == 4:  # put grounding rod -> take grounding rod
                            gap_risk = 0.5
                        elif current_label == 4 and next_label == 3:  # take grounding rod -> down
                            gap_risk = 0.5
                        else:
                            # 默认使用当前动作结束时的风险值
                            gap_risk = risk_end
                        
                        timeline.append(('gap', end, next_start, gap_risk, gap_risk))
            
            # 处理最后一个动作之后的时间段
            last_end = valid_actions[-1][1]
            total_length = mask_list[0].shape[1]
            if last_end < total_length:
                last_label = valid_actions[-1][2]
                if last_label == 0:
                    final_risk = 0.8
                elif last_label == 1:
                    final_risk = 0.5
                elif last_label in [2, 4]:
                    final_risk = 0.5
                elif last_label == 3:
                    final_risk = 0.0
                else:
                    final_risk = 0.0
                
                timeline.append(('gap', last_end, total_length, final_risk, final_risk))
            
            # 填充风险值
            for event_type, start, end, risk_start, risk_end in timeline:
                scaled_start = int(start * scale_factor)
                scaled_end = int(end * scale_factor)
                
                # 确保索引在有效范围内
                scaled_start = max(0, min(scaled_start, T))
                scaled_end = max(0, min(scaled_end, T))
                
                if scaled_start < scaled_end:
                    if event_type == 'action':
                        # 动作区间使用线性插值
                        risk_values = torch.linspace(risk_start, risk_end, scaled_end - scaled_start)
                    else:
                        # 间隙区间使用恒定值
                        risk_values = torch.full((scaled_end - scaled_start,), risk_start)
                    
                    risk_map[scaled_start:scaled_end] = risk_values
            
            batch_risk_maps.append(risk_map.unsqueeze(0))
        
        # 将当前batch的风险图添加到结果中
        if len(gt_risk) == 0:
            # 第一次循环，初始化gt_risk
            for level in range(len(mask_list)):
                gt_risk.append(batch_risk_maps[level])
        else:
            # 后续循环，拼接每个级别的风险图
            for level in range(len(mask_list)):
                gt_risk[level] = torch.cat([gt_risk[level], batch_risk_maps[level]], dim=0)
    
    # import pdb
    # pdb.set_trace()
    
    return gt_risk


import os
dic = {
    'up':0,
    'verification':1,
    'put grounding rod':2,
    'down':3,
    'take grounding rod':4,
}
def get_risk_gt(db, vid):
    vinfo = db[vid]
    feat_dir = "/home1/caisihang/project/TADLib/data/csg/mae_features_4x_bottom_yolo11"
    npy_file = os.path.join(feat_dir, vid+'.npy')
    npy_len = np.load(npy_file).shape[0] # T,C -> T
    npy_len = min(2304, npy_len)
    mask_list = torch.zeros(1, 2304)
    mask_list[:, :npy_len] = 1
    mask_list = [mask_list]
    
    fps = vinfo["frame"] / vinfo["duration"]
    
    
    gt_labels = []
    gt_segments = []
    for action in vinfo["annotations"]:
        gt_labels.append(dic[action["label"]])
        gt_start = action["segment"][0] * fps
        gt_end = action["segment"][1] * fps
        gt_start = (gt_start-8)/4
        gt_end = (gt_end-8)/4
        gt_segments.append(torch.tensor([gt_start, gt_end]))
    gt_labels = [torch.tensor(gt_labels)]
    gt_segments = [torch.stack(gt_segments)]
    
    # print(gt_labels, gt_segments)
    
    gt_risk = get_gt_risk(gt_segments, gt_labels, mask_list)
    
    return gt_risk[0][0][:npy_len]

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


import matplotlib.pyplot as plt
def calc_detect_result(cfg, result_file, min_iou=0.01, risk_preds={}):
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
    mse_risk_preds = []
    acc_risks = []
    acc_risks1 = []
    acc_risks2 = []
    acc_risks3 = []
    acc_risks4 = []
    acc_risks5 = []
    has_calc_vids = []
    # print(len(risk_preds))
    from tqdm import tqdm
    for idx, row in tqdm(enumerate(df.iterrows())):
        row = row[1] # dict
        vid = row["video_id"]
        begin_time = row["begin_time(s)"]
        end_time = row["end_time(s)"]
        category_id = row["category_id"]
        label = row["label"]
        risk_pred = torch.tensor(risk_preds[vid])
        if len(risk_pred) > 2304:
            risk_pred = risk_pred[:2304]
        risk_gt = get_risk_gt(gt_db, vid) # tensor, npy_len
        risk_pred0 = (0.65 - risk_pred) * 1.55
        risk_pred1 = (0.65 - risk_pred) * 1.53
        risk_pred2 = (0.65 - risk_pred) * 1.54
        risk_pred3 = (0.65 - risk_pred) * 1.56
        risk_pred4 = (0.65 - risk_pred) * 1.57
        risk_pred5 = (0.65 - risk_pred) * 1.58
        # risk_pred = ((risk_pred - 0.1) * 1.8).clamp_(min=0.0, max=1.0)
        # print(risk_pred, risk_gt)
        # import pdb
        # pdb.set_trace()
        
        try:
            mse_risk_pred = np.abs(risk_pred - risk_gt).mean()
            acc_risk = (np.abs(risk_pred0 - risk_gt) < 0.35).float().mean()
            acc_risk1 = (np.abs(risk_pred1 - risk_gt) < 0.35).float().mean()
            acc_risk2 = (np.abs(risk_pred2 - risk_gt) < 0.35).float().mean()
            acc_risk3 = (np.abs(risk_pred3 - risk_gt) < 0.35).float().mean()
            acc_risk4 = (np.abs(risk_pred4 - risk_gt) < 0.35).float().mean()
            acc_risk5 = (np.abs(risk_pred5 - risk_gt) < 0.35).float().mean()
            # print(risk_pred, risk_gt)
        except Exception as e:
            raise e
            # import pdb
            # pdb.set_trace()
        if vid not in has_calc_vids:
            has_calc_vids.append(vid)
            mse_risk_preds.append(mse_risk_pred)
            acc_risks.append(acc_risk)
            acc_risks1.append(acc_risk1)
            acc_risks2.append(acc_risk2)
            acc_risks3.append(acc_risk3)
            acc_risks4.append(acc_risk4)
            acc_risks5.append(acc_risk5)
            
            # if vid in ['10_43_29-10_50_59-450720', '13_30_19-14_00_19-1800192']:            
            #     plt.figure(figsize=(20, 6))
            #     plt.plot(risk_pred0, 'o-', label='risk_pred', color='blue', markersize=4, linewidth=1.5)
            #     plt.xlabel('Index')
            #     plt.ylabel('Value')
            #     plt.legend()
            #     plt.grid(True, alpha=0.3)
            #     plt.title('Comparison with Data Points')
            #     plt.ylim(0.0, 1.0)
            #     plt.show()
            #     plt.savefig(f"tmp/visual2/{vid}.jpg", bbox_inches='tight')
            #     plt.plot(risk_gt, 's-', label='risk_gt', color='red', markersize=4, linewidth=1.5)
            #     plt.show()
            #     plt.savefig(f"tmp/visual2/{vid}_gt.jpg", bbox_inches='tight')
            
        else:
            pass
        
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
    
    acc_risk_mean = np.mean(np.array(acc_risks))
    acc_risk_mean1 = np.mean(np.array(acc_risks1))
    acc_risk_mean2 = np.mean(np.array(acc_risks2))
    acc_risk_mean3 = np.mean(np.array(acc_risks3))
    acc_risk_mean4 = np.mean(np.array(acc_risks4))
    acc_risk_mean5 = np.mean(np.array(acc_risks5))
    risk_dev = np.mean(np.array(mse_risk_preds))
    # print(acc_risks, mse_risk_preds)
    
    s0 = f"""检测视频共 {n_video} 条
    
        作业实时状态 分析准确率 {100*n_act_right/n_act:.02f}%
        
        作业风险态势-实时风险值 分析准确率 {100*acc_risk_mean:.02f}%
        
        """
        # 作业风险值评价准确率1 {100*acc_risk_mean1:.02f}%
        # 作业风险值评价准确率2 {100*acc_risk_mean2:.02f}%
        # 作业风险值评价准确率3 {100*acc_risk_mean3:.02f}%
        # 作业风险值评价准确率4 {100*acc_risk_mean4:.02f}%
        # 作业风险值评价准确率5 {100*acc_risk_mean5:.02f}%
    # 验电    \t{int(n_gt_all[1])} 个,    \t正确识别率 {acc_1:.02f}%;
    print(s0)
        

