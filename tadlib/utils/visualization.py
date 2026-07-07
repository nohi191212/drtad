'''
    这里保存一些将模型结果可视化的函数
'''
import torch
import imageio
import numpy as np
from sklearn.manifold import TSNE
import seaborn as sns
import matplotlib.pyplot as plt
import cv2
import os
from ultralytics import YOLO
from copy import deepcopy

"""
    cmap: viridis, plasma
"""
my_cmap1 = ['#FFFFFF','#FFEEEE','#FFDDDD','#FFCCCC','#FFBBBB','#FFAAAA',
           '#FF9999','#FF8888','#FF7777','#FF6666','#FF5555','#FF4444',
           '#FF3333','#FF2222','#FF1111','#FF0000','#DD0000','#BB0000',
           '#990000','#770000','#550000','#330000','#110000','#000000',]
my_cmap2 = ['#FFFFFF','#FFEEEE','#FFDDDD','#FFCCCC','#FFBBBB','#FFAAAA',
           '#FF9999','#FF8888','#FF7777','#FF6666','#FF5555','#FF4444',
           '#FF3333','#FF2222','#FF1111','#FF0000']

def temporal_heatmap(x:torch.Tensor) -> None:
    x = x.cpu().detach()
    maxlogit, max_indices = torch.max(x,dim=-1)
    maxlogit = maxlogit[:,None].T

    plt.figure(figsize=(10,1))
    sns.heatmap(maxlogit, cmap=my_cmap2,xticklabels=[],yticklabels=[])
    file = 'temp/heatmap.png'
    plt.savefig(file)
    plt.close()

def t_SNE(x:torch.Tensor, info:str='', epoch:int=0) -> None:
    # use t-SNE for dimension reduction
    x = x.cpu().detach()
    tsne = TSNE(n_components=2, random_state=0)
    if len(x.shape) == 3:
        B, C, T = x.shape
        for v_idx in range(B):
            featsmap = x[v_idx] # C x T
            f2d = tsne.fit_transform(featsmap)
            plt.figure(figsize=(4,3))
            sns.scatterplot(x=f2d[:,0],
                            y=f2d[:,1],
                            legend=False)
            # add title and axis
            plt.title('Distribution of Feature')
            png_name = f'temp/tsne_{info}_{epoch}_{v_idx}.png'
            plt.savefig(png_name)
            plt.close()
    elif len(x.shape) == 2:
        featsmap = x # C x T
        f2d = tsne.fit_transform(featsmap)
        plt.figure(figsize=(4,3))
        sns.scatterplot(x=f2d[:,0],
                        y=f2d[:,1],
                        legend=False)
        # add title and axis
        plt.title('Distribution of Feature')
        png_name = f'tsne_{info}_{epoch}.png'
        plt.savefig(png_name)
        plt.close()
    else:
        print('t_SNE: Invalid Tensor shape!')


def npy_feat_loader(npy_dir, video_name_list):
    """
        return: video_list
        [data_dict_0, data_dict_1, ...]
        data_dict = {'video_id': ...,
                    'feats': ...,}
    """
    npy_list = sorted(os.listdir(npy_dir))
    for npy_name in npy_list:
        video_name = npy_name[:-4] + '.mp4'
        if video_name not in video_name_list:
            continue
        npy_file = os.path.join(npy_dir, npy_name)
        feats = np.load(npy_file).astype(np.float32)
        feats = torch.from_numpy(np.ascontiguousarray(feats.transpose()))
        video_id = npy_name.split('.')[0]
        data_dict = {'video_id': video_id, 
                     'feats':feats, 
                     'segments': None, 
                     'labels': None,
                     'fps': 30,
                     'duration': 66,
                     'feat_stride': 4,
                     'feat_num_frames': 16,
                     }
        yield [data_dict]
    
def yolo_nms(bboxes, scores, iou_threshold=0.5):
    x1   = bboxes[:, 0]
    y1   = bboxes[:, 1]
    x2   = bboxes[:, 2]
    y2   = bboxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    _, order = scores.sort(descending=True)
    
    # keep记录保留下来的segs
    keep = []
    while order.numel() > 0:
        if order.numel() == 1:
            i = order.item()
            break
        else: # order.numel() > 1
            i = order[0].item() # 'i' is the max score index
        keep.append(i)  # 选出最大的加入keep保留下来
            
        # 计算segs[i]与其余各个segs的iou bb代表begin对begin, e代表end对end
        xx1 = x1[order[1:]].clamp(min=x1[i])
        yy1 = y1[order[1:]].clamp(min=y1[i])
        xx2 = x2[order[1:]].clamp(max=x2[i])
        yy2 = y2[order[1:]].clamp(max=y2[i])

        inter = (yy2 - yy1) * (xx2 - xx1).clamp(min=0)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        iou[xx2 <= xx1] = 0
        # 去掉iou > iou_threshold的部分
        idx = (iou <= iou_threshold).nonzero().squeeze()
        if idx.numel() == 0:
            break
        order = order[idx + 1]
    
    return torch.LongTensor(keep)

def yolo_postprocess_add_rec(frame, results, linewidth=2):
    h, w, c = frame.shape
    for r in results:
        boxes = r.boxes  # Boxes object for bbox outputs
        processed_results = boxes.data.cpu() # xyxy conf id N x 6
    # print(processed_results)
    # keep = yolo_nms(processed_results[:, :4], processed_results[:, 4])
    # print(len(processed_results), keep)
    # processed_results = processed_results[keep]

    if len(processed_results) > 0:
        person_mask = processed_results[:, 5] == 0 # 0 person 人
        rod_mask = processed_results[:, 5] == 1 # 1 rod 棒子
        pole_mask = processed_results[:, 5] == 2 # 2 pole 电线杆

        person_results = processed_results[person_mask]
        rod_results = processed_results[rod_mask]
        pole_results = processed_results[pole_mask]

        person_thresh_mask = person_results[:, 4] > 0.40
        rod_thresh_mask = rod_results[:, 4] > 0.20
        pole_thresh_mask = pole_results[:, 4] > 0.40

        person_results = person_results[person_thresh_mask]
        rod_results = rod_results[rod_thresh_mask]
        pole_results = pole_results[pole_thresh_mask]
        if len(person_results) > 0:
            for person_id in range(len(person_results)):
                if person_id >= 3:
                    break
                x1, y1, x2, y2 = person_results[person_id][:4] # 4: xyxy
                x1_ = max(int(x1 - 0), 0)
                x2_ = min(int(x2 + 0), w)
                y1_ = max(int(y1 - 0*0.3), 0)
                y2_ = min(int(y2 + 0*0.3), h)
                cv2.rectangle(frame, (x1_, y1_), (x2_, y2_), (0, 0, 255), linewidth)
            for rod_id in range(len(rod_results)):
                if rod_id >= 2:
                    break
                x1, y1, x2, y2 = rod_results[rod_id][:4] # 4: xyxy
                x1_ = max(int(x1 - 0), 0)
                x2_ = min(int(x2 + 0), w)
                y1_ = max(int(y1 - 0*0.3), 0)
                y2_ = min(int(y2 + 0*0.3), h)
                cv2.rectangle(frame, (x1_, y1_), (x2_, y2_), (0, 255, 0), linewidth)
            for pole_id in range(len(pole_results)):
                if pole_id >= 2:
                    break
                x1, y1, x2, y2 = pole_results[pole_id][:4] # 4: xyxy
                x1_ = max(int(x1 - 0), 0)
                x2_ = min(int(x2 + 0), w)
                y1_ = max(int(y1 - 0*0.3), 0)
                y2_ = min(int(y2 + 0*0.3), h)
                cv2.rectangle(frame, (x1_, y1_), (x2_, y2_), (255, 0, 0), linewidth)
            
    return frame

def plot_result_on_one_video(video_file, result, output_file, yolo):
    '''
        这个函数将一个视频的预测结果打印在视频上, 并输出到output_dir
    '''
    id_label_dict = {
        0: 'climb up',
        1: 'verificate',
        2: 'put grounding rod',
        3: 'climb down',
        4: 'take grounding rod',
    }

    # from PIL import Image, ImageDraw, ImageFont
    # def cv2ImgAddText(img, text, left, top, textColor=(0, 255, 0), textSize=20):
    #     if (isinstance(img, np.ndarray)):
    #         img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    #     draw = ImageDraw.Draw(img)
    #     draw.text((left, top), text, textColor)
    #     return cv2.cvtColor(np.array(img), cv2.COLOR_BGR2RGB)
    
    # 读取视频
    cap = cv2.VideoCapture(video_file)
    # 获取视频帧率 和 对应帧
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    # 设置写入视频的编码格式
    fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
    # 获取视频宽度
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    # 获取视频高度
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # 获取视频总帧数
    # frames_num=cap.get(7)
    
    # 定义写入器
    #videoWriter = cv2.VideoWriter(output_file, fourcc, fps_video, (frame_width, frame_height))
    videoWriter = imageio.get_writer(output_file, fps=fps_video, format='ffmpeg', codec='libx264', ffmpeg_params=['-b:v', '1280k'])
    # 写入过程
    frame_id = 0
    while (cap.isOpened()):
        ret, frame = cap.read()
        if ret == True:
            frame_id += 1
            # if (frame_id-1) % 16 != 0:
            #     continue
            put_count = 0

            results = yolo(frame, verbose=False)
            frame = yolo_postprocess_add_rec(frame, results)

            # item是一个子的list
            for idx, segment in enumerate(result['segments']):
                t_start = float(segment[0])
                t_end = float(segment[1])
                score = float(result['scores'][idx])
                label_id = int(result['labels'][idx])
                label = id_label_dict[label_id]
                
                frame_start = int(t_start * fps_video)
                frame_end = int(t_end * fps_video)
                if frame_id >= frame_start and frame_id <= frame_end:    
                    word_x = int(frame_width*0.1)
                    word_y = int(frame_height*0.9 - frame_height*0.1*put_count)
                    word = str(label_id) + ' ' + label + ' ' + f'{score:.2f}'
                    # frame = cv2ImgAddText(img=frame, text=word, left=word_x, top=word_y)
                    cv2.putText(frame, word, (word_x, word_y),
                                cv2.FONT_HERSHEY_SIMPLEX, fontScale=2, color=(0, 255, 0), thickness=5)
                    put_count += 1
            #videoWriter.write(frame) # OpenCV
            frame = frame[:,:,::-1]
            videoWriter.append_data(frame)
        else:
            break
    videoWriter.close()
    cap.release()

    #print(f'[finish]完成一次预测打印, 视频尺寸={frame_width} × {frame_height}, fps={fps_video}, frame_start={frame_start}, frame_end={frame_end}, 总帧数={frames_num} ')


def get_time_str(segment):
    start_sec = int(segment[0])
    end_sec = int(segment[1])
    start_min = start_sec // 60
    _start_sec = start_sec - start_min * 60
    end_min = end_sec // 60
    _end_sec = end_sec - end_min * 60
    return f"{start_min}分{_start_sec}秒 - {end_min}分{_end_sec}秒 ({start_sec}秒 - {end_sec}秒)"

def postprocess_result(result_dict, threshold=0.2):
    vid = result_dict['video_id']
    valid_mask = result_dict['scores'] > threshold
    segments = result_dict['segments'][valid_mask]
    scores = result_dict['scores'][valid_mask]
    labels = result_dict['labels']
    rank_idxs = torch.argsort(segments[:, 0], descending=False)

    result_dict['segments'] = segments[rank_idxs]
    result_dict['scores'] = scores[rank_idxs]
    result_dict['labels'] = labels[rank_idxs]

    return result_dict


def adaptive_score_thresh(result_dict, score_thresh=(0.2, 0.2, 0.2)):
    vid = result_dict['video_id']
    new_segments = []
    new_scores = []
    new_labels = []
    for i in range(len(result_dict['scores'])):
        seg = result_dict['segments'][i]
        score = result_dict['scores'][i]
        label = result_dict['labels'][i]
        if (int(label) == 0 and score > score_thresh[0]) or \
            (int(label) == 1 and score > score_thresh[1]) or \
            ((int(label) == 2 and score > score_thresh[2])):
            new_segments.append(seg.cpu().numpy())
            new_scores.append(score.cpu().numpy())
            new_labels.append(label.cpu().numpy())

    segments = torch.Tensor(np.array(new_segments))
    scores = torch.Tensor(np.array(new_scores))
    labels = torch.Tensor(np.array(new_labels))

    result_dict['segments'] = segments
    result_dict['scores'] = scores
    result_dict['labels'] = labels

    return result_dict



def print_result(result_dict):
    id_to_label = {
        0: '登高',
        1: '验电',
        2: '挂接地线',
        3: '下杆',
        4: '取接地线',
    }
    for segment, score, label in zip(result_dict['segments'], result_dict['scores'], result_dict['labels']):
        time_str = get_time_str(segment)
        if score > 0.2:
            print(f"动作时间: {time_str}, 动作类型: {label} {id_to_label[int(label)]}, 置信度: {score:.02f}")

def display_results(video_dir, results, id_label_dict, output_dir):
    '''
        plot result inferenced by model on video
        results = [{'video_id': vidx,  'segments': segs,  'scores': scores,  'labels': labels}, {...}, {...}]
        result = {'video_id': vidx,  'segments': segs,  'scores': scores,  'labels': labels}
    '''
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for result in results: # result is a dict refering to a video
        video_id = result['video_id']
        video_file = os.path.join(video_dir, video_id+'.mp4')
        output_file = os.path.join(output_dir, video_id+'_output.mp4')
        print(video_file, output_file)
        plot_result_on_one_video(video_file, result, id_label_dict, output_file)

