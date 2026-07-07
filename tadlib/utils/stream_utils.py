import torch
import numpy as np
import math
import cv2
import time
import json
import datetime
import os
from moviepy import VideoFileClip, ImageSequenceClip
import threading
import queue
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from .logger import setup_logger
import torch.multiprocessing as mp

import faulthandler, sys
faulthandler.enable(file=sys.stderr, all_threads=True)

if not os.path.exists("logs/tasks"): os.makedirs("logs/tasks")
if not os.path.exists("logs/executor"): os.makedirs("logs/executor")

import os
SERVICE_ID = os.environ.get("SERVICE_ID", "MAIN")
if SERVICE_ID == "MAIN":
    LOG = None
else:
    LOG = setup_logger(name=f"处理进程运行日志{SERVICE_ID}",
                             save_dir="logs/executor",
                             filename=f"{datetime.datetime.now().strftime('%Y%m%d_%H%M')}_D{SERVICE_ID}.log")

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

def visualize_results(frame, yolo_results, class_names, color_palette):    
    def draw_detections(img, box, score, class_id):
        if class_id in [2,3,4,5,6]: # 不画人+验电棒
            return
        x1, y1, x2, y2 = box
        img_height = img.shape[0]
        img_width = img.shape[1]
        color = color_palette[class_id]
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = f"{class_names[class_id]}: {score:.2f}"
        (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_x = x1
        label_y = y2 + 10 if y2 + 10 < img_height else y2 - label_height
        label_x = int(label_x)
        label_y = int(label_y)
        cv2.rectangle(img, (label_x, label_y - label_height), (label_x + label_width, label_y + label_height), color, cv2.FILLED)
        cv2.putText(img, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    
    boxes = yolo_results
    for box in boxes:
        x1, y1, x2, y2, score, class_id = box
        draw_detections(frame, box[:4], score, int(class_id))
    
    return frame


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

    def aug_bbox(bbox, r=0.5):
        x1, y1, x2, y2, score, class_id = bbox
        w = x2 - x1
        h = y2 - y1
        return np.array([x1-w*r, y1-h*r, x2+w*r, y2+h*r, score, class_id])
    
    def intersect_bbox(bbox1, bbox2):
        x1, y1, x2, y2, score, class_id = bbox1
        x1_, y1_, x2_, y2_, score_, class_id_ = bbox2
        x1_ = max(x1, x1_)
        y1_ = max(y1, y1_)
        x2_ = min(x2, x2_)
        y2_ = min(y2, y2_)
        if x1_ >= x2_ or y1_ >= y2_:
            return None
        return np.array([x1_, y1_, x2_, y2_, score*score_, 6]) # class_id=6表示交集区域

    def get_verifying_regions(veri_rod_results, line_verified_results):
        verifying_regions = []
        for line in line_verified_results:
            box_line = aug_bbox(line)
            for rod in veri_rod_results:
                box_rod = aug_bbox(rod)
                if calc_bbox_iou(box_line, box_rod) > 0.01:
                    verifying_region = intersect_bbox(box_line, box_rod)
                    if verifying_region is not None:
                        verifying_regions.append(verifying_region)
                        break
        return verifying_regions
    
    def get_veri_d_pole_results(verifying_results, pole_results):
        veri_d_pole_results = []
        for veri_region in verifying_results: # x1 y1 x2 y2 conf cls
            min_distance = 999999
            nearest_pole = None
            for pole in pole_results:
                veri_mid = [(veri_region[0] + veri_region[2])*0.5, (veri_region[1] + veri_region[3])*0.5]
                distance = abs(pole[0] - veri_mid[0]) + abs(pole[1] - veri_region[1])
                if distance < min_distance:
                    min_distance = distance
                    nearest_pole = pole
            if nearest_pole is not None:
                veri_d_pole_results.append(np.array([veri_region[0]-nearest_pole[0], 
                                                     veri_region[1]-nearest_pole[1], 
                                                     veri_region[2]-nearest_pole[0],
                                                     veri_region[3]-nearest_pole[1] , 0.868, 7]))
        return veri_d_pole_results
    
    def get_nearest_pole(ema_bbox, pole_results):
        min_distance = 999999
        nearest_pole = None
        if ema_bbox is None:
            return None
        for pole in pole_results:
            ema_mid = [(ema_bbox[0] + ema_bbox[2])*0.5, (ema_bbox[1] + ema_bbox[3])*0.5]
            distance = abs(pole[0] - ema_mid[0]) + abs(pole[1] - ema_mid[1])
            if distance < min_distance:
                min_distance = distance
                nearest_pole = pole
        return nearest_pole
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

    
    def filt_func(det_history: np.ndarray):
        # det_history: N x 6, np.array, ([x1, y1, x2, y2, score, category_id])
        # 找到离群值
        if len(det_history) > 6:
            _det_history = det_history[:, :4]
            mean_det = _det_history.mean(axis=0)
            dev = np.abs(mean_det - _det_history).sum(axis=1) # 每个检测框距离均值的平均偏差
            mean_dev = dev.mean() # 平均偏差的均值
            mask = dev < mean_dev * 3 # 偏差小于3倍均值的检测框
            return det_history[mask]
        else:
            return det_history
    
    h, w, c = frame.shape

    processed_results = results
    nearest_pole = None
    signals = [False, 0, 0, 0, 0, 0, 0, [], []]
    if len(processed_results) > 0:
        # 选取人、棒、电线杆检测结果
        person_results = processed_results[np.logical_and(processed_results[:, 5] == 0, processed_results[:, 4] > 0.40)]
        pole_results = processed_results[np.logical_and(processed_results[:, 5] == 1, processed_results[:, 4] > 0.20)]
        person_veri_results = processed_results[np.logical_and(processed_results[:, 5] == 2, processed_results[:, 4] > 0.20)]
        veri_rod_results = processed_results[np.logical_and(processed_results[:, 5] == 3, processed_results[:, 4] > 0.20)]
        grounding_rod_results = processed_results[np.logical_and(processed_results[:, 5] == 4, processed_results[:, 4] > 0.20)]
        line_verified_results = processed_results[np.logical_and(processed_results[:, 5] == 5, processed_results[:, 4] > 0.20)]
        person_on_pole_results = person_on_pole(person_results, pole_results)
        verifying_results = get_verifying_regions(veri_rod_results, line_verified_results)
        verifying_d_pole_results = get_veri_d_pole_results(verifying_results, pole_results)
        nearest_pole = get_nearest_pole(ema_bbox, pole_results)
        
        signals = [len(person_on_pole_results) > 0, len(pole_results), len(person_veri_results), 
                   len(veri_rod_results), len(grounding_rod_results), len(line_verified_results), 
                   len(verifying_results), verifying_results, verifying_d_pole_results]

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
    
    if len(det_history) > 8:
        det_history = det_history[1:]
    if len(det_history) > 0:
        _ref_history = filt_func(np.stack(det_history, axis=0)) # N x 6: (x1 y1 x2 y2 score id)
        now_bbox = _ref_history.mean(axis=0)
    else:
        now_bbox = None
    
    if ema_bbox is None and now_bbox is not None:
        ema_bbox = now_bbox
    elif ema_bbox is not None and now_bbox is not None:
        ema_bbox = 0.67 * ema_bbox + 0.33 * now_bbox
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
            
        if len(ema_history) >= 8:
            ema_history = ema_history[1:]
        
        # calculate_distance_to_edge
        distance = 224 * max(1, (h_person + w_person)*0.5 / 160)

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
        return patch, det_history, ema_bbox, ema_history, signals, (x1_, y1_, x2_, y2_), nearest_pole
    else:
        patch = np.zeros((224, 224, 3), dtype=frame.dtype)
        return patch, det_history, ema_bbox, ema_history, signals, None, None


def _frame_reader_worker(video_capture, raw_frame_queue, downsample_rate, task_stop, num_workers,
                         device_id):
    """
    Stage 1: 帧读取线程函数
    职责：从视频源读取帧，下采样，然后放入队列。
    """
    # print("_frame_reader_worker 线程启动")
    SAVE_RAW_FRAMES = False
    if SAVE_RAW_FRAMES:
        output_dir = f'logs/raw_frames/{datetime.datetime.now().strftime("%Y%m%d_%H%M")}'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        io_executor = ThreadPoolExecutor(max_workers=8)
    def save_image_async(executor:ThreadPoolExecutor, path: str, image: np.ndarray):
        """将 cv2.imwrite 提交给 I/O 线程池执行"""
        try:
            executor.submit(cv2.imwrite, path, image)
        except Exception as e:
            # 在这里记录一下错误会很有帮助
            LOG.error(f"向io_executor提交任务失败: {e}")

    frame_idx = 0
    try:
        while not task_stop.is_set():
            ret, frame = video_capture.read()
            if not ret:
                break
            
            if SAVE_RAW_FRAMES:
                save_image_async(io_executor, os.path.join(output_dir, f"{frame_idx}.jpg"), frame)

            if frame_idx % downsample_rate == 0:
                # 阻塞式放入，如果队列满了，会等待，起到反压作用，防止内存爆炸
                raw_frame_queue.put((frame_idx, frame))
            
            frame_idx += 1
    finally:
        # 为每个yolo线程放置一个“哨兵”值，通知消费者没有更多帧了
        if task_stop.is_set():
            LOG.info(f"主线程 [{device_id}] > 帧读取线程由于客户端主动中断结束")
        for _ in range(num_workers*2):
            raw_frame_queue.put_nowait(None)
        if video_capture.isOpened():
            video_capture.release()
        LOG.info(f"主线程 [{device_id}] > [1/6] 帧读取子线程已退出。")
        
        
def _frame_processor_worker(raw_frame_queue, processed_results_queue, yolo, wk_id, 
                            create_yolo_fn, chip_type, task_stop, task_models):
    """
    Stage 2: 帧处理线程函数
    职责：从队列获取原始帧，执行所有重度计算，然后将结果放入下一个队列。
    """
    device_id = yolo.yolo_param['device_id']
    class_names = ["person", "pole", "person_veri", "veri_rod", "grounding_rod", "line_verified", "veri_region"]
    color_palette = np.random.uniform(0, 255, size=(len(class_names), 3))
    color_palette = np.array([[154, 157, 252], [173, 205, 249], [155, 175, 131], 
                              [70, 90, 160], [255, 130, 100], [160, 170, 180],
                              [220, 30, 30]], 
                    dtype=color_palette.dtype)
    if chip_type == 'GPU':
        # print(f"chip_type: {chip_type}, 加载yolo模型")
        yolo = create_yolo_fn(yolo, task_models, wk_id, chip_type, logger=LOG)
    elif chip_type == 'NPU':
        import acl
        yolo, context = create_yolo_fn(yolo, task_models, wk_id, chip_type, logger=LOG)

    try:
        last_rec_box = None
        det_history, ema_bbox, ema_history = [], None, []
        
        while not task_stop.is_set():
            try:
                # 改动：使用带超时的 get
                # 这可以防止在读取线程意外卡死且没能放入哨兵值时，此线程被永久阻塞
                item = raw_frame_queue.get(timeout=1.0)
            except queue.Empty:
                # 如果一秒钟没取到数据，就再次检查 stop_event
                # 如果主线程已经要求停止，就退出循环
                continue

            if item is None:
                # 收到哨兵值，正常退出
                processed_results_queue.put(None)
                break
            
            frame_idx, frame = item 

            # --- 这里是你的所有高耗时操作 ---
            if chip_type == 'GPU':
                yolo_results = yolo(frame, verbose=False)
                yolo_results = yolo_results[0].boxes.data.cpu().numpy() # xyxy conf cls N x 6

                yolo_patch, det_history, ema_bbox, ema_history, signal, rec_bbox, pole_bbox = \
                    yolo_postprocess_rgb(frame, yolo_results, det_history, ema_bbox, ema_history)
                if signal[-2]:
                    yolo_results = np.concatenate([yolo_results, np.array(signal[-2])], axis=0)
                _img = visualize_results(frame, yolo_results, class_names, color_palette)
            elif chip_type == 'NPU':
                yolo_results, _img = yolo(frame, return_img=True)
                yolo_patch, det_history, ema_bbox, ema_history, signal, rec_bbox, pole_bbox = \
                    yolo_postprocess_rgb(frame, yolo_results, det_history, ema_bbox, ema_history)
            
            
            
            mid_y = None
            if _img is not None and rec_bbox is not None:
                x1, y1, x2, y2 = rec_bbox
                cv2.rectangle(_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                if pole_bbox is not None:
                    y1_ = pole_bbox[1]
                    mid_y = (y1 + y2) / 2 - y1_ # 只记录和电线杆的相对y坐标
                
            resized_frame = cv2.resize(frame, (224, 224))

            # 将所有处理结果打包
            result_package = {
                'frame_idx': frame_idx,
                'annotated_img': _img,
                'global_patch': resized_frame[..., [2, 1, 0]],
                'local_patch': yolo_patch[..., [2, 1, 0]],
                'signal': signal,
                'timestamp': time.time(),
                'mid_y': mid_y,
            }
            processed_results_queue.put(result_package)
            
    except (queue.Full, Exception) as e:
        # 发生错误时也放入哨兵值，确保下游能正确结束
        processed_results_queue.put(None)
        # 捕获可能的队列已满异常或其他错误
        import traceback
        LOG.error(f"主线程 [{device_id}] > [1/6] 帧处理子线程 [{device_id}:{wk_id}] 发生错误: {traceback.format_exc()}")
    finally:
        if task_stop.is_set():
            LOG.info(f"主线程 [{device_id}] > 帧处理线程 {wk_id} 由于客户端主动中断结束")
        processed_results_queue.put(None)
        if chip_type == 'NPU':
            acl.rt.destroy_context(context)
        LOG.info(f"主线程 [{device_id}] > [1/6] 帧处理子线程 [{device_id}:{wk_id}] 已退出并清理资源。")
        del yolo

def stream_loader_accelerated(
    stream: str,
    clip_size: int,
    stride: int,
    downsample_rate: int = 4,
    yolo=None,
    create_yolo_fn=None, # 加载yolo的函数
    chip_type=None, # 芯片类型
    num_workers: int = 2,
    task_stop: threading.Event = None,
    task_models: list[threading.Event] = None
):
    """
    使用多线程流水线加速的视频流加载器。

    :param stream: 视频文件路径或URL
    :param clip_size: 剪辑的帧数
    :param stride: 滑动窗口的步长
    :param downsample_rate: 帧下采样率
    :param yolo: YOLO检测器实例
    :param return_img: (此参数已弃用，生成器始终产出标注图像)
    :param num_workers: 用于处理帧的线程数。0表示自动选择（通常是CPU核心数）。
    """
    num_workers = 2 if num_workers == 0 else num_workers # YOLO的数量
    LOG.info(f"主线程 [{yolo.device_id}] > [Process 2/4] 视频处理流水线开启，使用 1 个子线程进行帧读取，使用 {num_workers} 个子线程进行帧处理")

    
    
    video = cv2.VideoCapture(stream)
    if not video.isOpened():
        raise IOError(f"无法打开视频流: {stream}")


    if chip_type == 'NPU':
        raw_frame_queue = queue.Queue(maxsize=-1)
        processed_results_queue = queue.Queue(maxsize=-1)
        # Stage 1: 启动帧读取线程
        reader_executor = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix='Reader')
        reader_executor.submit(_frame_reader_worker, video, raw_frame_queue, downsample_rate, 
                            task_stop, num_workers, yolo.device_id)
        
        # Stage 2: 启动帧处理线程池
        processor_executor = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix='Processor')
        for wk_id in range(num_workers):
            processor_executor.submit(_frame_processor_worker, 
                                    raw_frame_queue, processed_results_queue, yolo, wk_id, 
                                    create_yolo_fn, chip_type, task_stop, task_models)
    else: # GPU
        raw_frame_queue = mp.Queue(maxsize=-1)
        processed_results_queue = mp.Queue(maxsize=-1)
        # Stage 1: 启动帧读取线程
        reader_executor = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix='Reader')
        reader_executor.submit(_frame_reader_worker, video, raw_frame_queue, downsample_rate, 
                            task_stop, num_workers, yolo.device_id)
        
        # Stage 2: 启动帧处理进程池
        processor_processes = []
        for wk_id in range(num_workers):
            processor_process = mp.Process(target=_frame_processor_worker, args=(raw_frame_queue, processed_results_queue, yolo, wk_id, 
                                                                             create_yolo_fn, chip_type, task_stop, task_models))
            processor_process.start()
            processor_processes.append(processor_process)


    # Stage 3: 主线程作为结果组合器
    # 使用 deque 实现高效的滑动窗口
    frames = deque(maxlen=clip_size)
    yolo_frames = deque(maxlen=clip_size)
    signals = deque(maxlen=clip_size)

    clips = []
    clips_yolo = []
    delta_y_s = []
    last_frame_y = None
    
    # 用于处理乱序结果的缓冲区
    output_buffer = {}
    expected_frame_idx = 0

    try:
        end_cnt = 0
        while not task_stop.is_set(): # 退出条件：哨兵、中断
            if end_cnt == num_workers:
                break
            
            # 从处理队列中获取结果
            try:
                result = processed_results_queue.get(timeout=2.0)
            except queue.Empty:
                continue
                
            # 检查哨兵值，表示处理结束
            if result is None:
                end_cnt += 1
                if end_cnt == num_workers:
                    break
                continue
            
            # 将乱序的结果存入缓冲区
            frame_idx = result['frame_idx']
            output_buffer[frame_idx] = result


            # 按顺序处理缓冲区中已准备好的帧
            while expected_frame_idx in output_buffer:
                ordered_result = output_buffer.pop(expected_frame_idx)

                # --- 这是你原始代码的后半部分逻辑 ---
                frames.append(ordered_result['global_patch'])
                yolo_frames.append(ordered_result['local_patch'])
                signals.append(ordered_result['signal'])

                mid_y = ordered_result['mid_y']
                if mid_y is not None and last_frame_y is not None:
                    delta_y_s.append(last_frame_y - mid_y)
                last_frame_y = ordered_result['mid_y'] if ordered_result['mid_y'] is not None else last_frame_y # 保证last_frame_y是连续的

                # 产出带标注的实时图像
                yield (ordered_result['annotated_img'],)

                # 当收集到足够的帧时，组装 clip
                if len(frames) == clip_size:
                    # 使用 deque 可以避免每次都创建新的列表副本
                    clip = np.stack(frames, axis=0)
                    clip_yolo = np.stack(yolo_frames, axis=0)
                    
                    # 准备产出
                    clips.append(clip)
                    clips_yolo.append(clip_yolo)
                    
                    # 使用 deque 的 popleft 实现高效的滑动
                    for _ in range(stride):
                        if frames: frames.popleft()
                        if yolo_frames: yolo_frames.popleft()

                if len(clips) == 1:
                    # 后处理和产出 clip 数据
                    final_clips = np.stack(clips, axis=0)
                    final_clips_yolo = np.stack(clips_yolo, axis=0)

                    final_clips = final_clips.astype(np.float32).transpose(0, 4, 1, 2, 3) / 255.0
                    final_clips_yolo = final_clips_yolo.astype(np.float32).transpose(0, 4, 1, 2, 3) / 255.0
                    
                    # 计算触发条件
                    # trigger_signal = any(signals) # 单个signal表示人在不在电线杆上
                    trigger_signal = any([x[0] for x in signals]) # 新版signal, [0, 0, 0, 0, 0, 0, 0, [x1, y1, x2, y2]]
                    final_signals = [0, 0, 0, 0, 0, 0, 0, [], []]
                    #     signals = [len(person_on_pole_results) > 0, len(pole_results), len(person_veri_results), 
                    #    len(veri_rod_results), len(grounding_rod_results), len(line_verified_results), 
                    #    len(verifying_results), verifying_results]
                    if signals:
                        final_signals_val = final_signals[:-2]
                        final_signals_region = []
                        final_signals_veri_d_pole = []
                        for sigs in signals:
                            final_signals_val = [x + int(y) for x, y in zip(final_signals_val, sigs[:-2])]
                            final_signals_region.extend(sigs[-2])
                            final_signals_veri_d_pole.extend(sigs[-1])
                        final_signals = final_signals_val + [final_signals_region] + [final_signals_veri_d_pole]

                    # 计算总y偏移
                    valid_delta_y = [d_y for d_y in delta_y_s if abs(d_y) < 30]
                    if valid_delta_y:
                        d_y = sum(valid_delta_y)
                    else:
                        d_y = 0

                    yield final_clips, final_clips_yolo, trigger_signal, ordered_result['timestamp'], d_y, final_signals
                    
                    delta_y_s = []
                    signals = []
                    clips.clear()
                    clips_yolo.clear()
                
                # 期望下一个连续的帧
                expected_frame_idx += downsample_rate

    except Exception as e:
        LOG.error(f"主线程 [{yolo.device_id}] > 视频处理流水线发生错误: {e}")
        import traceback
        LOG.error(f"{traceback.format_exc()}")
        LOG.error(f"signals={signals}")

    finally:
        if task_stop.is_set():
            LOG.info(f"主线程 [{yolo.device_id}] > 视频特征抽取线程由于客户端主动中断结束")
        
        LOG.info(f"主线程 [{yolo.device_id}] > [Process 2/4] 开始清理线程资源...")

        if video.isOpened():
            video.release()
        
        LOG.info(f"主线程 [{yolo.device_id}] > [Process 2/4] 所有视频帧处理完毕")
        yield [None]


def stream_loader(
    stream:str, # [path of video] or [folder of video frames]
    clip_size, 
    stride, 
    downsample_rate=4,
    yolo=None,
    return_img=False,
):
    
    
    video = cv2.VideoCapture(stream)
    # here use queue to store frames: 
    # prevent redundant I/O, speed up N×,   N = clip_size / clip_stride - 1
    clips = []
    clips_yolo = []
    frames = clip_queue()
    yolo_frames = clip_queue()
    frame_idx = 0

    det_history = []
    ema_history = []
    ema_bbox = None
    
    signals = []
    delta_y = []
    last_frame_y = None

    # 这里的fps是用于模拟视频流的fps
    last_frame_time = time.time() # 单位是秒
    while True:
        # finish if no more frames
        ret, frame = video.read()
        last_frame_time = time.time()
        frame_idx += 1
        if not ret:
            break
        if (frame_idx-1) % downsample_rate != 0: 
            del frame
            continue
        
        # push one yolo frame to "yolo_frames" (part about person)
        # frame [1080, 1920, 3]
        # 高耗时操作1
        yolo_results, _img = yolo(frame, return_img)
        
        # 高耗时操作2
        yolo_patch, det_history, ema_bbox, ema_history, signal, rec_bbox, nearest_pole =\
            yolo_postprocess_rgb(frame, yolo_results, det_history, ema_bbox, ema_history) # 返回 224 x 224 x 3 的目标人物附近区域的图像
        
        # 高耗时操作3
        if _img is not None and rec_bbox is not None:
            x1, y1, x2, y2 = rec_bbox
            if last_frame_y is not None:
                delta_y.append(last_frame_y - (y1 + y2) / 2) # 如果上升的话，这个值应该是正的，下降的话，这个值应该是负的
            cv2.rectangle(_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            last_frame_y = (y1 + y2) / 2 # 这个改成相对电线杆的y坐标
            
            
        yolo_frames.push(yolo_patch[...,[2,1,0]])
        
        # 高耗时操作4
        resized_frame = cv2.resize(frame, (224, 224))
        frames.push(resized_frame[...,[2,1,0]])
        signals.append(signal)
        del frame
        # stack "clip_size" Frames into 1 clip then drop "stride" Frames at the head of queue
        if frames.len == clip_size:
            # global
            clip = frames.tail(clip_size) # 16 × [224, 224, 3]
            clips.append(np.stack(clip, axis=0)) # [16, 224, 224, 3] # 最后送进mae的是[1, 3, 16, 224, 224]
            frames.pops(stride)
            # local
            clip_yolo = yolo_frames.tail(clip_size) # 16 × [224, 224, 3]
            clips_yolo.append(np.stack(clip_yolo, axis=0)) # [16, 224, 224, 3]
            yolo_frames.pops(stride)
            
        yield (_img,)

        if len(clips) == 1:
            # postprocess
            clips = np.stack(clips, axis=0) # [1, 16, H, W, 3]
            clips_yolo = np.stack(clips_yolo, axis=0) # [1, 16, 224, 224, 3]
            # [1, 16, 224, 224, 3] -> [1, 3, 16, 224, 224]
            clips = clips.astype(np.float32).transpose(0, 4, 1, 2, 3) / 255.0
            clips_yolo = clips_yolo.astype(np.float32).transpose(0, 4, 1, 2, 3) / 255.0
            # signal
            
            trigger_signal = sum(signals[-clip_size:])
            trigger_signal = trigger_signal > 4

            if delta_y:
                d_y = sum(delta_y)
            else:
                d_y = 0 # 要么检测不出人，要么人不怎么动

            yield clips, clips_yolo, trigger_signal, last_frame_time, d_y
            del clips, clips_yolo
            
            clips = []
            clips_yolo = []
            signals = signals[-clip_size:]
        
    video.release()






def stream_input_interface(feats: torch.Tensor, stream: str, time_stamps: list, cfg: dict, start_time: float, 
                           simu_fps: float):
    """_summary_

    Args:
        feats (torch.Tensor): [T, C]
        stream (str): path of video
        time_stamps (list): _description_
        cfg (dict): _description_
        start_time (str): _description_

    Returns:
        data_dict (dict): OpenTAD format input data
    """
    # inputs: 
    inputs = feats.transpose(0, 1).unsqueeze(0)  # 1 x C x T
    
    # masks
    masks = torch.ones(1, feats.shape[0]).bool().to(feats.device) # 1 x T
    
    # matas
    video_name = stream.split("/")[-1].split(".")[0]
    video_file = stream
    data_path = None
    
    if len(time_stamps) > 2304:
        num_feat_frames = 12 + 4 * 2304
        inputs = inputs[:, :, -2304:]
        masks = masks[:, -2304:]
        duration = float(time_stamps[-1] - time_stamps[-2304])
    else:
        num_feat_frames = 12 + 4 * len(time_stamps)
        inputs = inputs
        masks = masks
        duration = float(time_stamps[-1] - start_time)
        
    if simu_fps == -1:
        # real video stream
        fps = num_feat_frames / duration
    else:
        # simulate video stream
        duration = (num_feat_frames * 4 - 3) / simu_fps
        fps = simu_fps / 4
    snippet_stride = 4
    offset_frames = 8
    
    
    return {
        "inputs": inputs,
        "masks": masks,
        "metas": [{
            "video_name": video_name,
            "video_file": video_file,
            "data_path": data_path,
            "fps": fps,
            "duration": duration,
            "snippet_stride": snippet_stride,
            "offset_frames": offset_frames,   
        }]
    }
    
def preprocess_checkpoint(checkpoint):
    assert "state_dict_ema" in checkpoint, "No state_dict_ema found in the checkpoint"
    state_dict_ema = checkpoint["state_dict_ema"]
    state_dict = {}
    for k,v in state_dict_ema.items():
        # k starts with "module."
        state_dict[k[7:]] = v
    checkpoint["state_dict_ema"] = state_dict
    return checkpoint


def get_video_fps_simulate(video_file, cfg):
    vid = video_file.split("/")[-1].split(".")[0]
    json_file = cfg["dataset"]["common"]["anno_file"]
    with open(json_file, "r") as f:
        data = json.load(f)
    
    return data["database"][vid]["fps"]


def get_offline_video_meta(video_file):
    video = cv2.VideoCapture(video_file)
    num_frames = video.get(7) # 抽特征时实际能够抽取到的数量
    video.release()
    
    video = VideoFileClip(video_file)  
    duration = video.duration
    fps = num_frames / duration
    return duration, fps, num_frames

def get_video_num_clips(video_file, downsample_rate, clip_size, feat_stride):
    video = cv2.VideoCapture(video_file)
    num_frames  = video.get(7)
    video.release()

    num_clips = int(((num_frames-1) // downsample_rate + 1 - clip_size) // feat_stride) + 1
    return num_clips


def seconds_to_min_sec(seconds: list):
    """将秒数时间范围转换为分秒格式时间范围
    Args:
        seconds (list): [秒数1:float, 秒数2:float]
    Returns:
        str: 分秒格式的字符串: "mm分ss秒-mm分ss秒"
    """
    assert len(seconds) == 2, "seconds should be a list of length 2"
    min1, sec1 = divmod(seconds[0], 60)
    min2, sec2 = divmod(seconds[1], 60)
    min1, min2 = int(min1), int(min2)
    sec1, sec2 = int(sec1), int(sec2)
    return f"{min1:02d}分{sec1:02d}秒-{min2:02d}分{sec2:02d}秒"



def merge_actions(action_list):
    """
    合并全包含的同类动作对
    """
    if not action_list:
        return []

    # 按时间段的起始时间排序
    action_list.sort(key=lambda x: x['segment'][0])

    merged_action_list = []
    current_action = action_list[0]

    for action in action_list[1:]:
        if action['segment'][0] <= current_action['segment'][1]:  # 有重叠
            current_action['segment'][1] = max(current_action['segment'][1], action['segment'][1])
        else:
            merged_action_list.append(current_action)
            current_action = action

    merged_action_list.append(current_action)
    return merged_action_list

def post_process_actions(action_list, all_types):
    """
    后处理函数
    1. 合并同类动作的时间段
    2. 处理重叠的 "up" 和 "down" 动作，只保留分数更高的那个
    3. 小于5秒的动作不会被检测到，对应10个grid
    """
    # 合并动作，如果全包围
    new_action_list = []
    _action_list = []
    for action in action_list:
        if action['score'] >= 0.99 or action['segment'][1] - action['segment'][0] < 10:
            continue
        else:
            _action_list.append(action)
    action_list = _action_list
    for action_type in all_types:
        _actions = [action for action in action_list if action['label'] == action_type]
        _merged_actions = merge_actions(_actions)
        new_action_list.extend(_merged_actions)

    # 检查 "up" 和 "down" 动作是否有重叠，只保留分数更高的那个
    up_actions = [action for action in new_action_list if action['label'] == 'up']
    down_actions = [action for action in new_action_list if action['label'] == 'down']
    put_actions = [action for action in new_action_list if action['label'] == 'put grounding rod']
    take_actions = [action for action in new_action_list if action['label'] == 'take grounding rod']
    other_actions = [action for action in new_action_list if action['label'] not in ['up', 'down', 'put grounding rod', 'take grounding rod']]

    # 合并后的动作列表
    final_actions = other_actions  # 其他类别直接加入最终结果

    # 检查 "up" 和 "down" 动作是否有重叠
    while up_actions or down_actions:
        if up_actions and down_actions:
            up_action = up_actions.pop(0)
            down_action = down_actions.pop(0)

            # 检查是否有重叠
            if (up_action['segment'][0] < down_action['segment'][1] and
                    down_action['segment'][0] < up_action['segment'][1]):
                # 有重叠，比较分数
                if up_action['score'] > down_action['score']:
                    final_actions.append(up_action)
                else:
                    final_actions.append(down_action)
            else:
                # 没有重叠，直接加入
                final_actions.append(up_action)
                final_actions.append(down_action)
        elif up_actions:
            final_actions.append(up_actions.pop(0))
        elif down_actions:
            final_actions.append(down_actions.pop(0))
            
    while put_actions or take_actions:
        if put_actions and take_actions:
            put_action = put_actions.pop(0)
            take_action = take_actions.pop(0)

            # 检查是否有重叠
            if (put_action['segment'][0] < take_action['segment'][1] and
                    take_action['segment'][0] < put_action['segment'][1]):
                # 有重叠，比较分数
                if put_action['score'] > take_action['score']:
                    final_actions.append(put_action)
                else:
                    final_actions.append(take_action)
            else:
                # 没有重叠，直接加入
                final_actions.append(put_action)
                final_actions.append(take_action)
        elif put_actions:
            final_actions.append(put_actions.pop(0))
        elif take_actions:
            final_actions.append(take_actions.pop(0))

    return final_actions


from concurrent.futures import ThreadPoolExecutor
import functools
from copy import deepcopy
from PIL import Image
from tqdm import tqdm
from imageio import imread
from concurrent.futures import TimeoutError

class ActionBuffer:
    # 维护一个视频的增量动作结果
    def __init__(self, video_id: str, cor_id: str, output_dir: str, frame_dir:str,
                 stable_thresh: int = 4):
        self.video_id = video_id
        self.cor_id = cor_id
        self.output_dir = output_dir
        self.frame_dir = frame_dir
        self.stable_thresh = stable_thresh
        
        self.num_frames = 0 # 理论上现在应该有多少帧

        # 当前可靠结果：{(s,e): Action}
        self.unstable_actions = {}  # key=(s,e), value=(cls, score)
        self.latest_action = []
        self.actions = {}        # key=(s,e), value=(cls, score)
        # 连续稳定计数
        self.stable_cnt  = {}        # key=(s,e), value=int
        # 稳定动作 {(cls, s, e): score, url}
        self.stable_actions = set()
        self.id2stable_actions = {}
        self.segment_url = {}
        self.last_end = -1 # 最后一个稳定动作的结束时间
        self.max_action_id = -1
        # 当前动作（稳定动作+新动作）
        self.cur_results = {}
        self.executor = ThreadPoolExecutor(max_workers=10)
        self.finalized = False
        
    def update_num_frames(self, num_of_new_frames: int):
        self.num_frames += num_of_new_frames

    def get_frame(self, frame_idx: int):
        # 读取指定帧的图片
        frame_path = os.path.join(self.frame_dir, f"{frame_idx}.jpg")
        img = cv2.imread(frame_path)
        return img
        
    @property
    def now_frames(self):
        # 实际上现在有多少帧
        frame_list = os.listdir(self.frame_dir)
        frame_list = [x for x in frame_list if x.endswith(".jpg") or x.endswith(".png")]
        return len(frame_list)

    def update(self, new_list: list[tuple], final: bool = False):
        # new_list: [(cls, s, e, score), ...]
        # 逻辑：新动作只取稳定区间结束点之后的，合并区间稳定之后加入stable_actions
        # 新加入的stable_actions被赋予唯一action_id以及生成视频
        # 【稳定动作+新动作】作为返回的内容，新动作的action_id可能会变化
        # 1. 生成新的区间字典
        _new_dict = {(s, e): (cls, score) for cls, s, e, score in new_list}
        
        # 过滤逻辑
        new_dict = {}
        for (s, e), (cls, score) in _new_dict.items():
            if s <= self.last_end:
                continue
            if e-s < 3 and score > 0.8:
                continue
            new_dict[(s, e)] = (cls, score)

        # 2. 合并不稳定动作的重叠区间（并集）
        self.unstable_actions, self.latest_action = self._merge(new_dict) 
        # dict: (s, e) : (cls, score)
        # latest_action: [cls, s, e, score]

        # 3. 与历史比较：置信度择优 + 稳定计数
        for k in self.stable_cnt:
            self.stable_cnt[k][0] = max(0, self.stable_cnt[k][0] - 1)  # 减一计数
            
        for (s, e), (cls, score) in self.unstable_actions.items():
            key = (cls, int(round(s)), int(round(e)))
            if key not in self.stable_cnt:
                self.stable_cnt[key] = [1, score]              # 新增计数
            else:
                self.stable_cnt[key][0] += 2              # 加一计数
                self.stable_cnt[key][1] = max(self.stable_cnt[key][1], score)  # 取分数高的
                
        to_del = []
        for key, cnt in self.stable_cnt.items():
            if cnt[0] <= 0:
                to_del.append(key)
        for key in to_del:
            del self.stable_cnt[key]
            
        # 4. 检查是否达到稳定阈值
        for (cls, s, e), (cnt, _score) in self.stable_cnt.items():
            key = (cls, s, e)
            assert key not in self.stable_actions, "new action should not be in stable_actions"
            if cnt > self.stable_thresh:
                self.max_action_id += 1
                self.segment_url[key] = ""
                self._emit_clip(key, action_id=self.max_action_id)
                self.stable_actions.add(key)
                self.id2stable_actions[self.max_action_id] = (cls, s, e, _score)
                self.last_end = e  # 更新最后一个稳定动作的结束时间，后续在这个动作之前的detection都不再处理
                self.stable_cnt[key] = [-1, _score] # -1代表已经被处理过，不再处理
                if (s, e) in self.unstable_actions:
                    del self.unstable_actions[(s, e)]
                
        # 更新当前动作列表：索引为action_id，稳定动作，暂时不加新动作
        self.cur_results = {}
        for action_id, val in self.id2stable_actions.items():
            self.cur_results[action_id] = val

        if final: # 应该只推最后一次
            cur_action_id = self.max_action_id + 1
            for (s, e), (cls, score) in self.unstable_actions.items():
                self.segment_url[key] = ""
                self._emit_clip((cls, s, e), action_id=cur_action_id)
                self.cur_results[cur_action_id] = (cls, s, e, score)
                cur_action_id += 1        

    # ------------------ 内部工具 ------------------
    def _calculate_iou(self, interval1, interval2):
        # 计算两个时间区间 [s1, e1] 和 [s2, e2] 的交并比 (IoU).
        s1, e1 = interval1
        s2, e2 = interval2

        # 计算交集
        intersection_start = max(s1, s2)
        intersection_end = min(e1, e2)
        intersection_duration = max(0, intersection_end - intersection_start)

        # 如果没有交集，IoU为0
        if intersection_duration == 0:
            return 0

        # 计算并集
        duration1 = e1 - s1
        duration2 = e2 - s2
        union_duration = duration1 + duration2 - intersection_duration
        
        # 避免除以零
        if union_duration == 0:
            return 0
            
        return intersection_duration / union_duration
    
    def _merge(self, new_dict):
        # 把 new_dict 与当前 self.actions 做并集 + 重叠区间择优
        # 返回：{(s,e): (cls,score)}
        if not new_dict:
            return {}, []
        
        # 先把所有区间放一起
        new_actions = {}
        old_intervals = list(self.unstable_actions.items()) # 处理后动作
        new_intervals = list(new_dict.items()) # 新检测动作

        # 按 start 排序
        old_intervals = sorted(old_intervals, key=lambda x: x[0][0])
        new_intervals = sorted(new_intervals, key=lambda x: x[0][0])

        # 只有检测到的动作一直位于同一区间才会被保留
        for (ms, me), (mcls, mscore) in new_intervals: # 遍历新动作
            overlap = False
            for (s, e), (cls, score) in old_intervals:
                # 有重叠
                if self._calculate_iou((s,e), (ms, me)) > 0.7:
                    # 保留置信度高的
                    if score > mscore: # 如果旧动作分数高，保留旧动作的类别、分数
                        new_actions[(min(s, ms), max(e, me))] = (cls, score)
                    else: # 反之，保留新动作的类别、分数
                        new_actions[(min(s, ms), max(e, me))] = (mcls, mscore)
                    overlap = True
                    break
            if not overlap: # 如果没有新动作
                new_actions[(ms, me)] = (mcls, mscore)
        
        
        # 按照动作开始区间进行排序
        action_list = sorted(
            [[s, e, cls, score] for (s, e), (cls, score) in new_actions.items()],
            key=lambda x: x[0]
        )
        
        while True:
            merged_in_pass = False
            i = 0
            while i < len(action_list):
                j = i + 1
                while j < len(action_list):
                    s_i, e_i, cls_i, score_i = action_list[i]
                    s_j, e_j, cls_j, score_j = action_list[j]

                    # 条件：IoU > 0.5
                    iou = self._calculate_iou((s_i, e_i), (s_j, e_j))
                    if iou > 0.5:
                        # 同类别合并，不同类别保留较高分数
                        if cls_i == cls_j:
                            new_s = min(s_i, s_j)
                            new_e = max(e_i, e_j)
                        else:
                            new_s = s_i if score_i > score_j else s_j
                            new_e = e_i if score_i > score_j else e_j
                        # 保留置信度较高的分数
                        new_score = max(score_i, score_j)
                        # 谁置信度高留谁
                        new_cls = cls_i if score_i > score_j else cls_j

                        # 更新第i个区间
                        action_list[i] = [new_s, new_e, new_cls, new_score]
                        
                        # 移除第j个区间
                        action_list.pop(j)
                        
                        # 因为我们合并了，所以需要从头开始重新检查
                        # 以免新合并的区间现在可以和别的区间再次合并
                        merged_in_pass = True
                        # 跳出内层j循环，因为列表已修改
                        break
                    else:
                        j += 1
                
                if merged_in_pass:
                    # 如果在内层循环中发生了合并，则重置外层循环
                    break
                else:
                    # 如果没有发生合并，继续检查下一个i
                    i += 1
            
            # 如果在一整轮遍历中没有发生任何合并，则说明合并过程已稳定
            if not merged_in_pass:
                break
        
        # 步骤 3: 将最终的列表转换回字典格式
        action_list = sorted(
            action_list,
            key=lambda x: x[0] # 按照start进行排序
        )
        latest_action = action_list[-1]
        final_actions = {(int(s), int(e)): (cls, score) for s, e, cls, score in action_list}
        return final_actions, latest_action
                    
    def _emit_clip(self, key, action_id):
        # 把区间 key 对应的帧写成 mp4
        cls, s, e = key # s, e为四舍五入整数
        if action_id > self.max_action_id:
            out_path = os.path.join(self.output_dir, f"{self.video_id}_{self.cor_id}_unstable_{action_id}_{cls}.mp4")
        else:
            out_path = os.path.join(self.output_dir, f"{self.video_id}_{self.cor_id}_{action_id}_{cls}.mp4")
        # 用 cv2.VideoWriter 把帧写文件
        self.executor.submit(self._write_video, out_path, s, e, action_id, key)
    
    def _wait_until_all_saved(self, expected_files: list[str],
                         check_interval: float = 1.0,
                         timeout: float = 120.0) -> bool:
        """
        等待所有 expected_files 完全落盘（存在且大小不再变化）。
        返回 True -> 全部就绪；False -> 超时。
        """
        timeout_t = time.time() + timeout
        def get_size():
            new_size = {}
            cnt = 0
            for f in expected_files:
                if os.path.exists(f):
                    new_size[f] = os.path.getsize(f)
                    cnt += 1
                else:
                    new_size[f] = 0
            return new_size, cnt
        prev_size, num_ready = get_size()

        while time.time() < timeout_t:
            all_ready = True
            new_size, num_ready = get_size()
            for f in expected_files:
                if new_size[f] == 0:
                    all_ready = False
                    break
                if new_size[f] != prev_size[f]:
                    all_ready = False
                    break
            if all_ready:
                return True
            # 用来debug、调试
            print(f"{num_ready}/{len(expected_files)}")
            time.sleep(check_interval)
        
        # print(prev_size)
        return False

    def _write_video(self, out_path: str, start_frame: int, end_frame: int, action_id: int, key: tuple):
        """
        [这是最终的、简化的、健壮的版本]
        在工作线程中执行的、真正写视频的函数。
        包含了图片验证，移除了导致死锁的嵌套超时逻辑。
        """
        try:
            # 步骤 1: 准备文件列表
            expected_imgs = [os.path.join(self.frame_dir, f"{i}.jpg")
                                for i in range(start_frame, end_frame + 1)
                                if os.path.exists(os.path.join(self.frame_dir, f"{i}.jpg"))]
            prepared = self._wait_until_all_saved(expected_imgs)
            if not prepared:
                LOG.warning(f"video_id:{self.video_id} 的动作 {action_id} 没有足够有效帧，无法生成视频。")
                return False
            
            # 步骤 2: 验证每一张图片，过滤掉损坏的文件 (这是避免卡死的关键)
            verified_imgs = []
            for f_path in tqdm(expected_imgs, desc=f"正在读取video_id:{self.video_id} {start_frame}-{end_frame} 视频帧, {key}") :
                try:
                    img = imread(f_path)
                    text_on_frame = key[0]
                    cv2.putText(img, text_on_frame, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
                    verified_imgs.append(img)
                except Exception as img_err:
                    LOG.warning(f"跳过损坏的图片文件 {f_path}，错误: {img_err}")
            
            if not verified_imgs:
                LOG.warning(f"video_id:{self.video_id} 的动作 {action_id} 没有找到任何有效的帧，无法生成视频。")
                return

            # 步骤 3: 直接执行视频合成            
            clip = ImageSequenceClip(verified_imgs, fps=14)
            # logger=None 可以避免moviepy在控制台打印大量进度条
            clip.write_videofile(out_path, codec="libx264", threads=4)
            clip.close()
            if key is not None:
                self.segment_url[key] = out_path

            if action_id == "complete":
                LOG.info(f"video_id:{self.video_id} 完整视频已保存至 {out_path}")
            else:
                LOG.info(f"video_id:{self.video_id} 的第 {action_id} 个动作片段已保存至 {out_path}")
            return True

        except Exception as e:
            # 捕获所有可能的其他错误
            LOG.error(f"在为 video_id:{self.video_id} 的动作 {action_id} 写视频时发生严重错误: {e}")
            import traceback
            traceback.print_exc()
            return False

    def clear_frames(self):
        import shutil
        shutil.rmtree(self.frame_dir)

    def finalize(self):
        LOG.info(f"video_id:{self.video_id} ActionBuffer Finalizing...")
        # 保存整个视频
        # complete_video_path = os.path.join(self.output_dir, f"{self.video_id}_{self.cor_id}.mp4")
        # self.executor.submit(self._write_video(complete_video_path, 0, self.num_frames-1, 
        #                                        action_id="complete", key=None))
        # 保存整个视频
        self.executor.shutdown(wait=True) # 等合成完成，再清理
        # 清理帧
        self.clear_frames()
        LOG.info(f"video_id:{self.video_id} 所有视频帧已清理完毕")
        LOG.info(f"video_id:{self.video_id} 所有动作片段已经保存完毕")
        self.finalized = True
        

LABEL_TO_ACTION = {
        "up": "UP",
        "verification": "VERIFICATION",
        "put grounding rod": "GROUNDING",
        "take grounding rod": "REMOVE GROUNDING",
        "down": "DOWN"
    }

ACTION_TO_ZH = {
        "UP": "登高",
        "VERIFICATION": "验电",
        "GROUNDING": "装设接地线",
        "REMOVE GROUNDING": "拆除接地线",
        "DOWN": "下杆"
    }


    
from .time_align import time_align
lines_in_action = {}
def log_and_output(logger, actions, start_time: str, process_rate: float, video_id: str, cor_id: str,
                   result_manager: ActionBuffer, grid_offset: int, 
                   time_stamps: list[float], trigger_signals: list[bool], all_d_y: list[float], all_signals: list[np.ndarray],
                   final: bool, yolo_line, task_number: int):
    # all_signals: [人在杆数量，杆数量，验电人数量，验电棒数量，接地棒数量，被验线数量，验电区域数量，所有验电区域(列表)]
    actions = time_align(time_stamps, task_number, actions)
    if task_number > 0:
        grid_offset = 0
        print(task_number)
    # LOG.debug(f"原始动作: {actions}")
    
    if len(actions) == 0:
        return {"actions":[]}, None
    
    all_types = list(LABEL_TO_ACTION.keys())
    # 去掉重复
    actions = post_process_actions(actions, all_types=all_types)
    # 按照开始区间排序
    actions = sorted(actions, key=lambda x: x["segment"][0])

    # 过滤1：根据trigger_signal过滤掉无效动作
    def filter_actions_by_trigger(actions, trigger_signals):
        # # LOG.debug(f"执行过滤1")
        new_actions = []
        num_grid = len(trigger_signals)
        for action in actions:
            _seg = action["segment"]
            begin_grid = max(0, min(num_grid-1, math.floor(_seg[0])))
            end_grid = max(0, min(num_grid-1, math.ceil(_seg[1])))
            signals = trigger_signals[begin_grid:end_grid+1]
            n_signals = len(signals)
            signal_rate = sum(signals) / n_signals
            if signal_rate > 0.5:
                new_actions.append(action)
        # LOG.debug(f"过滤1动作: {new_actions}")
                
        return new_actions
    
    if task_number == 0:
        actions = filter_actions_by_trigger(actions, trigger_signals)

    # 过滤2：根据delta_y过滤掉无效上下杆
    def filter_actions_by_delta_y(actions, all_d_y):
        # LOG.debug("执行过滤2")
        new_actions = []
        num_grid = len(all_d_y)
        for action in actions:
            _seg = action["segment"]
            cls = action["label"]
            begin_grid = max(0, min(num_grid-1, math.floor(_seg[0])))
            end_grid = max(0, min(num_grid-1, math.ceil(_seg[1])))
            total_delta = sum(all_d_y[begin_grid:end_grid+1])
            LOG.debug(f"action: {cls}, total_delta:{total_delta} in grid:[{begin_grid}:{end_grid}]")
            if cls == "up":
                if total_delta > 60:
                    new_actions.append(action)
                elif total_delta < -60:
                    action['label'] = 'down'
                    new_actions.append(action)
            elif cls == "down":
                if total_delta < -60:
                    new_actions.append(action)
                elif total_delta > 60:
                    action['label'] = 'up'
                    new_actions.append(action)
            elif cls in ["verification", "take grounding rod", "put grounding rod"]:
                new_actions.append(action)
        # LOG.debug(f"过滤2动作: {new_actions}")
             
        return new_actions
    
    if task_number == 0:
        actions = filter_actions_by_delta_y(actions, all_d_y)

    # 过滤3：过滤验电操作数为0的动作
    def filter_actions_by_verification(actions, all_signals):
        # LOG.debug("执行过滤3")
        new_actions = []
        num_grid = len(trigger_signals)
        for action in actions:
            cls = action["label"]
            if cls != "verification":
                new_actions.append(action)
            else:
                all_verifying_regions = []
                _seg = action["segment"]
                begin_grid = max(0, min(num_grid-1, math.floor(_seg[0])))
                end_grid = max(0, min(num_grid-1, math.ceil(_seg[1])))
                signals = all_signals[begin_grid:end_grid+1]
                for sigs in signals:
                    all_verifying_regions.extend(sigs[-2])
                if not all_verifying_regions:
                    continue
                else:
                    new_actions.append(action)
        # LOG.debug(f"过滤3动作: {new_actions}")
        return new_actions
    
    if task_number == 0:
        actions = filter_actions_by_verification(actions, all_signals)

    # 过滤4：处理验电、装/拆接地线 混淆
    def process_confusion(actions, all_signals):
        LOG.info("执行过滤4")
        new_actions = []
        num_grid = len(trigger_signals)
        for action in actions:
            cls = action["label"]
            if cls not in ["verification", "put grounding rod", "take grounding rod"]:
                new_actions.append(action)
            else:
                _seg = action["segment"]
                begin_grid = max(0, min(num_grid-1, math.floor(_seg[0])))
                end_grid = max(0, min(num_grid-1, math.ceil(_seg[1])))
                signals = all_signals[begin_grid:end_grid+1]
                signals_val = np.array([sigs[:-2] for sigs in signals])
                signals_sum = signals_val.sum(axis=0)
                # LOG.debug(f"action: {cls}, all_signals:{signals_sum} in grid:[{begin_grid}:{end_grid}]")
                # all_signals: [人在杆数量，杆数量，验电人数量，验电棒数量，接地棒数量，被验线数量，验电区域数量，所有验电区域(列表)]
                # 先统计区间所有信号，如果验电棒比接地棒多，则认为是验电操作
                if signals_sum[3] > signals_sum[4]:
                    action["label"] = "verification"
                else:
                    mid_gird = len(signals) // 2
                    grounding_rods_1 = signals_val[:mid_gird, 4].sum()
                    grounding_rods_2 = signals_val[mid_gird:, 4].sum()
                    # 如果前半部分多，则是拆设接地线，否则是装设接地线
                    if grounding_rods_1 > grounding_rods_2:
                        action["label"] = "take grounding rod"
                    else:
                        action["label"] = "put grounding rod"
                    # LOG.debug(f"mid_gird: {mid_gird}, 前半部分累计接地棒：{grounding_rods_1}, 后半部分累计接地棒：{grounding_rods_2}")
                new_actions.append(action)
        # LOG.debug(f"过滤4动作: {new_actions}")
        return new_actions
    
    if task_number == 0:
        actions = process_confusion(actions, all_signals)

    # 将grid转换为秒，和帧数无关
    def grid_to_sec(segment):
        # grid_id = segment + 2
        start_grid:float = segment[0]
        end_grid:float = segment[1]
        
        start_grid += grid_offset + 2 # 加2是因为segment是从-2开始的
        end_grid += grid_offset + 2
        
        num_grid = len(time_stamps)
        start_grid = max(0, min(num_grid-1, start_grid))
        end_grid = max(0, min(num_grid-1, end_grid))
        if math.floor(start_grid) != math.ceil(start_grid):
            start_sec = time_stamps[math.floor(start_grid)] * (math.ceil(end_grid) - start_grid) + \
                        time_stamps[math.ceil(start_grid)] * (start_grid - math.floor(start_grid))
        else:
            start_sec = time_stamps[math.floor(start_grid)]
        
        if math.floor(end_grid) != math.ceil(end_grid):
            end_sec = time_stamps[math.floor(end_grid)] * (math.ceil(end_grid) - end_grid) + \
                        time_stamps[math.ceil(end_grid)] * (end_grid - math.floor(end_grid))
        else:
            end_sec = time_stamps[math.floor(end_grid)]
        begin_time_stamp = time_stamps[0]
        return [start_sec - begin_time_stamp, end_sec - begin_time_stamp]
    
    def grid_to_frame(segment):
        start_grid:float = segment[0]
        end_grid:float = segment[1]
        
        start_grid += grid_offset + 2 # 加2是因为segment是从-2开始的
        end_grid += grid_offset + 2
        # -2变成0，0变成0
        # 0变成2，2变成8
        num_frames = len(time_stamps) * 4 + 12
        start_frame = max(0, min(num_frames-1, start_grid*4))
        end_frame = max(0, min(num_frames-1, end_grid*4))
        return [start_frame, end_frame]

    # 秒版本
    segments_frame = [grid_to_frame(action["segment"]) for action in actions] # 帧版本
    segments_sec = [grid_to_sec(action["segment"]) for action in actions] # 秒版本
    segments_zh = [seconds_to_min_sec(segment) for segment in segments_sec]
    # 动作类别（大写英文）
    action_types = [LABEL_TO_ACTION[action["label"]] for action in actions]
    # 动作分数
    scores = [action["score"] for action in actions]
    
    action_list = [[act, seg[0], seg[1], score] for act, seg, score in 
                   zip(action_types, segments_frame, scores)]
    
    try:
        result_manager.update(action_list, final=final) # 传进去的动作都是frame级别的，用frame合成视频
    except:
        import traceback
        LOG.info(f"log_and_output:: video_id:{video_id} 动作片段处理失败，错误信息：{traceback.format_exc()}")
    # final的时候，动作还没生成，cur_results已经被获取了
    cur_results = result_manager.cur_results # {action_id:[cls, s, e, _score, segment_url], ...}
    # LOG.debug(f"cur_results:{result_manager.cur_results}")
    # LOG.debug(f"unstable_actions:{result_manager.unstable_actions}")
    # LOG.debug(f"stable_cnt:{result_manager.stable_cnt}")
    # LOG.debug(f"id2stable_actions{result_manager.id2stable_actions}")
    
    # --------------- 下面是输出 ------------------
    # 检测进度
    process_info = f"[{process_rate:.2%}]: " if process_rate > 0 else "[实时流]"

    # 根据动作检测结果，输出警告信息    
    warnings_per_action = {action_id: "" for action_id in cur_results}
    # 警告一、 装设接地线前没有验电操作
    for action_id, (cls, start, end, score) in cur_results.items():
        if cls in ["GROUNDING"]:
            if task_number in [6,7,8,9,10]:
                logger.warning(f"注意：[装设接地线] 前没有识别到 [验电] 操作")
                warnings_per_action[action_id] = "警告: [装设接地线] 前没有识别到 [验电] 操作"
                continue
            if action_id == 0:
                logger.warning(f"注意：[装设接地线] 前没有识别到 [验电] 操作")
                warnings_per_action[action_id] = "警告: [装设接地线] 前没有识别到 [验电] 操作"
            else:
                is_verificated = False
                for i in range(action_id):
                    _cls, _start, _end, _score = cur_results[i]
                    if _cls == "VERIFICATION" and _end < start < _end + 7200:
                        is_verificated = True
                        break
                if not is_verificated:
                    logger.warning(f"注意：[装设接地线] 前没有识别到 [验电] 操作")
                    warnings_per_action[action_id] = "警告: [装设接地线] 前没有识别到 [验电] 操作"

    # 警告三：验电缺项
    def _merge(dets: np.ndarray, iou_thresh: float = 0.01):
        """
        反复合并有重合（IoU>iou_thresh）的框，直到不能再合并。
        参数
        ----
        dets : np.ndarray, shape=(N,6)
            每行 [x1, y1, x2, y2, conf, cls]
        iou_thresh : float
            合并阈值，默认 0.01
        返回
        ----
        merged : np.ndarray, shape=(K,6)
            合并后的框数组，K≤N
        """
        if dets.size == 0:
            return np.empty((0, 6), dtype=dets.dtype)

        boxes = dets[:, :4].copy()
        confs = dets[:, 4].copy()
        clses = dets[:, 5].copy()

        # 计算 IoU 的辅助函数
        def _iou(boxes):
            x1, y1, x2, y2 = boxes.T
            areas = (x2 - x1) * (y2 - y1)
            order = np.arange(len(boxes))
            xx1 = np.maximum(x1[order[:, None]], x1[order[None, :]])
            yy1 = np.maximum(y1[order[:, None]], y1[order[None, :]])
            xx2 = np.minimum(x2[order[:, None]], x2[order[None, :]])
            yy2 = np.minimum(y2[order[:, None]], y2[order[None, :]])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            union = areas[order[:, None]] + areas[order[None, :]] - inter
            return np.where(inter > 0, inter / (union + 1e-7), 0.0)

        changed = True
        while changed:
            n = len(boxes)
            iou = _iou(boxes)
            # 只取上三角，去掉对角线
            iou[np.triu_indices(n)] = 0
            iou[iou <= iou_thresh] = 0
            # 每行最多只合并一次：找到每个框第一个可合并的目标
            merge_to = np.argmax(iou, axis=1)
            merge_mask = iou[np.arange(n), merge_to] > 0
            if not merge_mask.any():
                changed = False
                continue

            # 建立“合并组”：用并查集思路快速分组
            parent = np.arange(n)
            for i in np.where(merge_mask)[0]:
                j = merge_to[i]
                parent[i] = j

            # 路径压缩
            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for i in range(n):
                parent[i] = find(i)

            unique_groups = np.unique(parent)
            new_boxes, new_confs, new_clses = [], [], []
            for g in unique_groups:
                idx = np.where(parent == g)[0]
                group_boxes = boxes[idx]
                # 并集 bbox
                x1_min, y1_min = group_boxes[:, [0, 1]].min(axis=0)
                x2_max, y2_max = group_boxes[:, [2, 3]].max(axis=0)
                # 置信度取最大
                max_conf = confs[idx].max()
                # cls 取组内第一个（同一类，可放心）
                cls_g = clses[idx[0]]
                new_boxes.append([x1_min, y1_min, x2_max, y2_max])
                new_confs.append(max_conf)
                new_clses.append(cls_g)

            boxes = np.array(new_boxes, dtype=dets.dtype)
            confs = np.array(new_confs, dtype=dets.dtype)
            clses = np.array(new_clses, dtype=dets.dtype)

        return np.column_stack([boxes, confs[:, None], clses[:, None]])
    
    for action_id, (cls, start, end, score) in cur_results.items():
        seg_grid = [start//4-2, end//4-2]
        num_grid = len(time_stamps)
        start_grid = max(0, min(num_grid-1, seg_grid[0]))
        end_grid = max(0, min(num_grid-1, seg_grid[1]))
        if cls in ["VERIFICATION"]:
            if task_number in [1,2,3,4,5,21,22,23,24,25,26,27,28,29]:
                logger.warning(f"注意：[验电] 操作缺项")
                warnings_per_action[action_id] = '警告: [验电] 操作缺项'
                continue
            # 获取对应区间的全部验电区域，并NMS
            veri_d_pole_results = []
            for sigs in all_signals[start_grid:end_grid+1]:
                veri_d_pole_results.append(sigs[-1])
            if veri_d_pole_results:
                veri_d_pole_results = sum(veri_d_pole_results, [])
            veri_d_pole_results = np.array(veri_d_pole_results)
            merged_regions = _merge(veri_d_pole_results, 0.01)
            # LOG.debug(f"{start_grid}:{end_grid}, 验电区域操作数{len(merged_regions)}")
            
            key = (cls, start, end)
            lines_in_action[key] = 3
            num_lines = 3
            # if key in lines_in_action:  
            #     num_lines = lines_in_action[key]
            # else:
            #     mid_idx = (start + end) // 2
            #     mid_frame = result_manager.get_frame(mid_idx)
            #     result = yolo_line(mid_frame, verbose=False)
            #     if isinstance(result, np.ndarray):
            #         num_lines = len(result) # NPU
            #     else:
            #         num_lines = result[0].obb.data.shape[0]
            #     num_lines = (num_lines+1) // 2
            #     lines_in_action[key] = num_lines
            # LOG.debug(f"num_lines:{num_lines}, lines_in_action:{lines_in_action}")
            if len(merged_regions)*2 < max(3, num_lines):
                logger.warning(f"注意：[验电] 操作缺项")
                warnings_per_action[action_id] = '警告: [验电] 操作缺项'
            

    
    # 实时帧文字（稳定结果版）
    latest_action = result_manager.latest_action
    text_on_frame = ""
    if latest_action: # [s, e, cls, score]
        s, e, cls, score = latest_action
        now_frame = len(time_stamps) * 4 + 12 - 1 # 10秒钟160帧->40帧
        if now_frame - e <= 40:
            text_on_frame = f"{cls} {score:.2f}"
    
    # 检测文字输出（稳定结果版）
    info = f"{process_info} 开始检测时间：{start_time}\n"
    for action_id, (cls, start, end, score) in cur_results.items(): # [[action_id, cls, start, end, score], ...]
        # key，唯一确定一个动作
        key = (cls, start, end)
        # 需要将frame转换为秒，第16帧对应第一个time_stamp，0帧应当对应0秒
        # 先将帧转换为grid_idx
        start_grid = min(max(0, start-12) // 4, len(time_stamps)-1)
        end_grid = min(max(0, end-12) // 4, len(time_stamps)-1)
        # 再将grid_idx转换为秒
        start_sec = math.floor(time_stamps[start_grid] - time_stamps[0]) 
        end_sec = math.ceil(time_stamps[end_grid] - time_stamps[0])
        seg_zh = seconds_to_min_sec([start_sec, end_sec])
        info += f"{seg_zh} {ACTION_TO_ZH[cls]} {score:.2f}\n"
    
    # 常规输出
    logger.info(info)
    
    try:
        if final:
            result_manager.finalize()
            cur_results = result_manager.cur_results
            # 输出最终结果
        post_result = {"actions":[]}
        for action_id, (cls, start, end, score) in cur_results.items(): 
            # key，唯一确定一个动作
            key = (cls, start, end)
            # 需要将frame转换为秒，第16帧对应第一个time_stamp，0帧应当对应0秒
            # 先将帧转换为grid_idx
            start_grid = min(max(0, start-12) // 4, len(time_stamps)-1)
            end_grid = min(max(0, end-12) // 4, len(time_stamps)-1)
            # 再将grid_idx转换为秒
            start_sec = math.floor(time_stamps[start_grid] - time_stamps[0])
            end_sec = math.ceil(time_stamps[end_grid] - time_stamps[0])
            action_info = {
                "video_id": video_id,
                "cor_id": cor_id,
                "action_id": action_id,
                "action_type": ACTION_TO_ZH[cls],
                "score": np.round(score, 2),
                "segment": [start_sec, end_sec],
                "signal": warnings_per_action[action_id],
                "segment_url": result_manager.segment_url[key]
            }
            if action_info["segment_url"] != "":
                post_result["actions"].append(action_info)
            if action_info["segment_url"] == "" and final:
                LOG.debug(f"在final阶段，segment_url不应该为空，segment_url:{result_manager.segment_url}")
            
        return post_result, text_on_frame
    except:
        import traceback
        LOG.debug(f"log_and_output:: video_id:{video_id} 动作片段处理失败，错误信息：{traceback.format_exc()}")
        return {"actions":[]}, None
        
        
