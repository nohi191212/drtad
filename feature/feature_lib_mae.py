"""
    Some useful components to help extract features.
"""
import cv2
import torch
import copy
import time
from tqdm import tqdm
import random

# common
import os
import gc
import psutil
import numpy as np
import cv2

# torch
import torch
import torch.nn.functional as F
import torch.utils.data as data_utl

# global
NORMAL                  = 1
NPY_EXISTS              = 2
INVALID_VIDEO           = 3


def show_memory(info):    
    """
        At early time of this project, this function was coded to debug Memory Leaking problem.
        However, I found it quite useful so kept it until now.
    """
    mem_free = (psutil.virtual_memory().available / 1024**3)
    mem_used = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
    mem_used_rate = 100 * mem_used / (mem_free + mem_used)
    print(f'{info}: mem free: {mem_free:.02f} GB, mem used: {mem_used:.02f} GB, mem used rate: {mem_used_rate:.02f} %')
    if mem_used_rate > 75:
        gc.collect()


class clip_queue():
    def __init__(self):
        self.len = 0
        self.queue = []
    
    def length(self):
        return self.len
    
    def push(self, elem):
        self.queue.append(elem)
        self.len += 1

    def tail_sum(self, num_get):
        _sum = 0
        for i in range(num_get):
            _sum += self.queue[i]
        return _sum

    def tail(self, num_get):
        return self.queue[0:num_get]

    def pops(self, num_pop):
        for i in range(num_pop):
            self.queue.pop(0)
            self.len -= 1

    def fill_blank(self, clip_size, dim):
        if self.len == 0:
            blank_frame = np.zeros(224,224,dim)
        else:
            blank_frame = np.zeros_like(self.queue[0])
        while self.len < clip_size:
            self.push(blank_frame)

    
def calc_bbox_iou(bbox1, bbox2):
    # 计算交集的坐标  
    x_inter1 = max(bbox1[0], bbox2[0])  
    y_inter1 = max(bbox1[1], bbox2[1])  
    x_inter2 = min(bbox1[2], bbox2[2])  
    y_inter2 = min(bbox1[3], bbox2[3])  
  
    # 计算交集的面积  
    inter_area = max(x_inter2 - x_inter1, 0) * max(y_inter2 - y_inter1, 0)  
  
    # 计算两个边界框的面积  
    bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])  
    bbox2_area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])  
  
    # 计算并集的面积  
    union_area = bbox1_area + bbox2_area - inter_area  
  
    # 计算IoU  
    iou = inter_area / union_area  

    return iou


def yolo_postprocess_rgb(frame, results, det_history: list, ema_bbox, ema_history: list):
    # 找到和电线杆有部分重叠的人，输入的是N x 6的数组，输出的是N x 6的数组
    def person_on_pole(person_results, pole_results):
        person_on_pole_results = []
        if len(person_results) == 0 or len(pole_results) == 0:
            return []
        for person in person_results:
            for pole in pole_results:
                if calc_bbox_iou(person[:4], pole[:4]) > 0.01:
                    person_on_pole_results.append(person)
        if len(person_on_pole_results) == 0:
            return []
        person_on_pole_results = np.stack(person_on_pole_results, axis=0)
        return person_on_pole_results
    
    def adjust(x1, y1, x2, y2, h, w, distance):
        if x1 < 0:  # 检查左边界
            x1 = 0
            x2 = min(distance * 2, w)  # 调整右边界
        if y1 < 0:  # 检查上边界
            y1 = 0
            y2 = min(distance * 2, h)  # 调整下边界
        if x2 > w:  # 检查右边界
            x2 = w
            x1 = max(w - distance * 2, 0)  # 调整左边界
        if y2 > h:  # 检查下边界
            y2 = h
            y1 = max(h - distance * 2, 0)  # 调整上边界
        return int(x1), int(y1), int(x2), int(y2)  # 返回调整后的坐标
    
    def adjust_rectangle(x1, y1, x2, y2, h, w, distance, h_person):
        if x1 < 0:  # 检查左边界
            x1 = 0
            x2 = min(distance * 2, w)  # 调整右边界
        if y1 < 0:  # 检查上边界
            y1 = 0
            y2 = min(distance * 3 - h_person * 0.5, h)  # 调整下边界
        if x2 > w:  # 检查右边界
            x2 = w
            x1 = max(w - distance * 2, 0)  # 调整左边界
        if y2 > h:  # 检查下边界
            y2 = h
            y1 = max(h - distance * 3 + h_person * 0.5, 0)  # 调整上边界
        return int(x1), int(y1), int(x2), int(y2)  # 返回调整后的坐标
    
    def filt_func(det_history: np.ndarray):
        # det_history: N x 6, np.array, ([x1, y1, x2, y2, score, category_id])
        # 找到离群值
        if len(det_history) > 10:
            _det_history = det_history[:, :4]
            mean_det = _det_history.mean(axis=0)
            dev = np.abs(mean_det - _det_history).sum(axis=1) # 每个检测框距离均值的平均偏差
            mean_dev = dev.mean() # 平均偏差的均值
            mask = dev < mean_dev * 3 # 偏差小于3倍均值的检测框
            return det_history[mask]
        else:
            return det_history
    
    h, w, c = frame.shape

    # result for a single frame
    for r in results:
        boxes = r.boxes  # Boxes object for bbox outputs
        processed_results = boxes.data.cpu() # xyxy conf id N x 6

    if len(processed_results) > 0:
        # 选取人、棒、电线杆检测结果
        person_results = processed_results[torch.logical_and(processed_results[:, 5] == 0, processed_results[:, 4] > 0.40)]
        # rod_results = processed_results[torch.logical_and(processed_results[:, 5] == 1, processed_results[:, 4] > 0.20)]
        pole_results = processed_results[torch.logical_and(processed_results[:, 5] == 2, processed_results[:, 4] > 0.20)]
        person_on_pole_results = person_on_pole(person_results, pole_results)

        # 如果有人，进入判断逻辑
        if len(person_results) > 0 or len(person_on_pole_results) > 0:
            if len(person_on_pole_results) > 0:
                target_results = person_on_pole_results
            else:
                target_results = person_results
            # 选择y2最小的（在画面中最高的人）
            max_id = np.argmin(target_results[:, 3]) 
            det_bbox = target_results[max_id] # x1 y1 x2 y2 score id
            
            det_history.append(det_bbox)
    
    if len(det_history) > 64:
        det_history = det_history[1:]
    if len(det_history) > 0:
        _ref_history = filt_func(np.stack(det_history, axis=0)) # N x 6: (x1 y1 x2 y2 score id)
        now_bbox = _ref_history.mean(axis=0)
    else:
        now_bbox = None
    
    if ema_bbox is None and now_bbox is not None:
        ema_bbox = now_bbox
    elif ema_bbox is not None and now_bbox is not None:
        ema_bbox = 0.9 * ema_bbox + 0.1 * now_bbox
    elif ema_bbox is not None and now_bbox is None:
        ema_bbox = ema_bbox
        
    # 使用ema_bbox填充patch    
    if ema_bbox is not None:
        x1, y1, x2, y2 = ema_bbox[0], ema_bbox[1], ema_bbox[2], ema_bbox[3]
        score = ema_bbox[4]
        xmid = (x1 + x2) / 2
        ymid = (y1 + y2) / 2
        
        h_person = abs(y2 - y1)
        w_person = abs(x2 - x1)
        
        # ema_history
        if len(ema_history) == 0:
            ema_history.append(np.array([xmid, ymid, h_person, w_person, score])) 
        elif len(ema_history) > 0:
            ema_history.append(np.array([xmid, ymid, h_person, w_person, score])) 
            _array_ema_history = np.array(ema_history)
            # xmid, ymid, h_person, w_person = _array_ema_history.mean(axis=0)
            weight = _array_ema_history[:, 4] / _array_ema_history[:, 4].sum() # n
            xmid, ymid, h_person, w_person, _ = (weight.reshape(-1, 1) * _array_ema_history).sum(axis=0) # n x 5 -> 1 x 5
            
        if len(ema_history) >= 64:
            ema_history = ema_history[1:]
        
        # calculate_distance_to_edge
        distance = 224 * max(1, (h_person + w_person)*0.5 // 80)

        x1_ = int(xmid - distance)
        x2_ = int(xmid + distance)
        # 以人为中心
        # y1_ = int(ymid - distance)
        # y2_ = int(ymid + distance)
        # 从脚处开始截取
        y1_ = int(ymid + h_person / 2 - 2*distance)
        y2_ = int(ymid + h_person / 2)
        # 长方形，对上方更多关注，下方也保留
        # y1_ = int(ymid + h_person / 2 - 2*distance)
        # y2_ = int(ymid + distance)
        
        # adjust
        x1_, y1_, x2_, y2_ = adjust(x1_, y1_, x2_, y2_, h, w, distance)  
        # x1_, y1_, x2_, y2_ = adjust_rectangle(x1_, y1_, x2_, y2_, h, w, distance, h_person)  
        
        # get patch
        patch = frame[y1_:y2_, x1_:x2_, :]
        patch = cv2.resize(patch.astype(float),dsize=(224,224)).astype(frame.dtype)
        
        # calculate n_rod in patch
        return patch, det_history, ema_bbox, ema_history
    else:
        patch = np.zeros((224, 224, 3), dtype=frame.dtype)
        return patch, det_history, ema_bbox, ema_history


def video_to_clips_yolo(
    this_video_file:str, # [path of video] or [folder of video frames]
    clip_size, 
    stride, 
    downsample_rate=4,
    yolo=None,
):
    
    video = cv2.VideoCapture(this_video_file)
    # here use queue to store frames: 
    # prevent redundant I/O, speed up N×,   N = clip_size / clip_stride - 1
    clips = []
    clips_yolo = []
    frames = clip_queue()
    yolo_frames = clip_queue()
    frame_idx = 0
    emitted_clip = False
    last_yolo_time = 0

    det_history = []
    ema_history = []
    ema_bbox = None
    
    while True:
        # finish if no more frames
        ret, frame = video.read()
        frame_idx += 1
        if not ret:
            break
        if (frame_idx-1) % downsample_rate != 0: 
            del frame
            continue
        
        # push one yolo frame to 'yolo_frames' (part about person)
        now = time.time()
        yolo_results = yolo(frame, verbose=False)
        yolo_patch, det_history, ema_bbox, ema_history =\
            yolo_postprocess_rgb(frame, yolo_results, det_history, ema_bbox, ema_history) # 返回 224 x 224 x 3 的目标人物附近区域的图像
        yolo_time = time.time() - now
        last_yolo_time = yolo_time
        
        yolo_frames.push(yolo_patch[...,[2,1,0]])
        resized_frame = cv2.resize(frame, (224, 224))
        frames.push(resized_frame[...,[2,1,0]])
        del frame
        # stack 'clip_size' Frames into 1 clip then drop 'stride' Frames at the head of queue
        if frames.len == clip_size:
            # global
            clip = frames.tail(clip_size) # 16 × [224, 224, 3]
            clips.append(np.stack(clip, axis=0)) # [16, 224, 224, 3] # 最后送进mae的是[1, 3, 16, 224, 224]
            frames.pops(stride)
            # local
            clip_yolo = yolo_frames.tail(clip_size) # 16 × [224, 224, 3]
            clips_yolo.append(np.stack(clip_yolo, axis=0)) # [16, 224, 224, 3]
            yolo_frames.pops(stride)

        if len(clips) == 1:
            # postprocess
            clips = np.stack(clips, axis=0) # [1, 16, H, W, 3]
            clips_yolo = np.stack(clips_yolo, axis=0) # [1, 16, 224, 224, 3]
            # [1, 16, 224, 224, 3] -> [1, 3, 16, 224, 224]
            clips = torch.from_numpy(clips).float().permute(0, 4, 1, 2, 3) / 255.0
            clips_yolo = torch.from_numpy(clips_yolo).float().permute(0, 4, 1, 2, 3) / 255.0

            yield clips, clips_yolo, yolo_time
            emitted_clip = True
            del clips, clips_yolo
            clips = []
            clips_yolo = []

    if not emitted_clip and frames.len > 0:
        while frames.len < clip_size:
            frames.push(np.copy(frames.queue[-1]))
            yolo_frames.push(np.copy(yolo_frames.queue[-1]))

        clips = np.stack([np.stack(frames.tail(clip_size), axis=0)], axis=0)
        clips_yolo = np.stack([np.stack(yolo_frames.tail(clip_size), axis=0)], axis=0)
        clips = torch.from_numpy(clips).float().permute(0, 4, 1, 2, 3) / 255.0
        clips_yolo = torch.from_numpy(clips_yolo).float().permute(0, 4, 1, 2, 3) / 255.0
        yield clips, clips_yolo, last_yolo_time
        
    video.release()




class DatasetForVideoMaeFeauture(data_utl.Dataset):
    def __init__(self, video_input, feat_dir, clip_size, clip_stride, downsample_rate=1):
        self.valid_format = ['mp4', 'avi', 'mpeg', 'mov', 'wmv']
        self.video_input      = video_input
        self.feat_dir       = feat_dir
        self.clip_size      = clip_size
        self.clip_stride    = clip_stride
        self.downsample_rate = downsample_rate
        
        # 生成数据集
        self.dataset = self.make_dataset(video_input, feat_dir, self.valid_format)
        
        # 检查特征存在情况
        self._check()
    
    def _check(self):
        cnt_exist = 0
        cnt_total = 0
        new_dataset = []
        for data in self.dataset:
            cnt_total += 1
            cnt_exist += int(os.path.exists(data['feat_file']))
            if not os.path.exists(data['feat_file']):
                new_dataset.append(data)
        print(f'待抽取视频共{cnt_total}条，其中{cnt_exist}条视频特征已存在！')
        self.dataset = new_dataset
        # random.shuffle(self.dataset)?

    def make_dataset(self, video_input, feat_dir, valid_format):
        dataset = []
        
        def get_video_paths(video_input:str):  
            video_files = []  
            if os.path.isdir(video_input):
                for dirpath, dirnames, filenames in os.walk(video_input):  
                    for filename in filenames:  
                        if filename.lower().endswith('.mp4'):  
                            video_files.append(os.path.join(dirpath, filename))  
            else:
                assert video_input.endswith('.txt')
                with open(video_input, 'r') as f:
                    v_paths = f.readlines()
                for v in v_paths:
                    video_files.append(v.strip())
                    
            return video_files  
        
        video_files = get_video_paths(video_input)
            
        for video_file in video_files:
            video_full_name = os.path.basename(video_file)
            video_id, video_ext = os.path.splitext(video_full_name)
            video_suffix = video_ext.lstrip(".").lower()
            
            # 非视频格式则过滤
            if video_suffix not in valid_format: continue

            # 目标特征地址
            feat_file = os.path.join(feat_dir, video_id+'.npy')

            v_info = {
                'video_id': video_id,
                'video_file': video_file,
                'feat_file': feat_file,
            }
            dataset.append(v_info)
       
        # 最后按照视频id排序
        dataset = sorted(dataset, key=lambda x: x['video_id'], reverse=True)
        return dataset

    def __getitem__(self, index):        
        # get video info and path
        v_info = self.dataset[index]
        video_id = v_info['video_id']
        video_file = v_info['video_file']
        feat_file = v_info['feat_file']
        
        # 已经有特征，跳过   
        if os.path.exists(feat_file):
            print((f'视频 {video_id} 的特征已经存在!'))
            return video_id, NPY_EXISTS, {}

        video = cv2.VideoCapture(video_file)
        ret, _ = video.read()

        # 读不出帧, 直接不合格
        if not ret: return video_id, INVALID_VIDEO, {}

        # width       = video.get(3)
        # height      = video.get(4)
        # fps         = video.get(5)
        # fourcc      = video.get(6)
        num_frames  = video.get(7)
        video.release()

        sampled_frames = int((num_frames-1) // self.downsample_rate + 1)
        num_clips = int(((sampled_frames - self.clip_size) // self.clip_stride) + 1)
        num_clips = max(1, num_clips)

        return video_id, NORMAL, { 'video_file' : video_file, 
                                    'feat_file' : feat_file,
                                    'num_clips' : num_clips}


    def __len__(self):
        # return the number of videos in the video_dir
        return len(self.dataset)
    
    def split_dataset(self, pid, n_proc):
        self.dataset = self.dataset[pid::n_proc]
