# common used libs
import argparse
import os
import sys
current_dir = os.path.dirname(__file__)
sys.path.append(current_dir)
import numpy as np
from copy import deepcopy
from tqdm import tqdm
import yaml
import time
# yolo
from timm.models import create_model
from ultralytics import YOLO

# pytorch
import torch
from torch.utils.data import DataLoader

# our code
from feature_lib_mae import (video_to_clips_yolo, 
                             DatasetForVideoMaeFeauture, 
                             NORMAL, NPY_EXISTS, INVALID_VIDEO, 
                             show_memory)

# register model
from pytorch_mae import vit_small_patch16_224, vit_base_patch16_224, vit_giant_patch14_224

# multiprocess
import torch.distributed as dist
import torch.multiprocessing as mp


################################################################################
@torch.no_grad()
def extract_fn(mae, yolo, dataloader, cfg, pid, local_rank, downsample_rate):
    '''
        'extract_fn' handles the main process of extracting features of a certain group of videos.
        Args:
            mae         (nn.Module),        the network to extract features
            dataloader  (data.DataLoader),  the loader to load 'video_name', 'state', 'info_dict'
            cfg         (dict),             the config dict contains basic infomation of dataset
            pid,        (int),              id of process, from 0 to n_processes-1
            local_rank, (int),              id of GPU, from 0 to n_gpus-1
        
        Return:
            None
    '''
    clip_stride = cfg['extract_cfg']['feat_stride']
    clip_size = cfg['extract_cfg']['num_frames']
    feat_dir = cfg['extract_cfg']['feat_dir']
    os.makedirs(feat_dir, exist_ok=True)

    for data in dataloader:
        # clips: list of clip tensor, video_name: list of one name
        video_name, state, info_dict = data
        video_name = video_name[0]

        # clips is a list of clip(tensor), the len of clips is num_clips
        if state == NORMAL:
            video_file = info_dict['video_file'][0]
            feat_file = info_dict['feat_file'][0]
            num_clips = info_dict['num_clips'].item()
            
            feats_global = []
            feats_local = [] # person

            print(f'[{local_rank}:{pid}] extracting: {video_name}, num_clips: {num_clips}')
            clip_generator = video_to_clips_yolo(video_file, clip_size, clip_stride, 
                                             downsample_rate=downsample_rate, yolo=yolo,
                                            )
            total_yolo_time = 0
            total_mae_time = 0
            for clip_global, clip_local, yolo_time in tqdm(clip_generator, total=num_clips, unit=f'clip', desc='Extracting  features'):
                now = time.time()
                # global
                clip_global = clip_global.to(local_rank) # [1 x 3 x 16 x 224 x 224]
                feat_global = mae.forward_features(clip_global) # 'feat' is abbr. of 'feature'
                feat_global = feat_global.reshape(1,-1).data.cpu().numpy()
                feats_global.append(feat_global)
                # local
                clip_local = clip_local.to(local_rank)
                feat_local = mae.forward_features(clip_local) # 'feat' is abbr. of 'feature'
                feat_local = feat_local.reshape(1,-1).data.cpu().numpy()
                feats_local.append(feat_local)
                
                total_mae_time += time.time() - now
                total_yolo_time += yolo_time
            feats_global = np.vstack(feats_global) # shape [num_clips x 768]
            feats_local = np.vstack(feats_local)
            feats_final = np.concatenate([feats_global, feats_local], axis=1)
            # save npy
            np.save(feat_file, feats_final)
            show_memory(f'{video_name} 的特征已经抽取完毕, 目前已有特征数量 {len(os.listdir(feat_dir))}个')
            print(f'average yolo time: {total_yolo_time / num_clips:.4f} s')
            print(f'average mae time: {total_mae_time / num_clips:.4f} s')
    

@torch.no_grad()
def extract_features(cfg, local_rank):
    # necessary infomation about extracting features
    video_input = cfg['extract_cfg']['video_input']
    feat_dir = cfg['extract_cfg']['feat_dir']
    mae_type = cfg['extract_cfg']['mae_type']
    mae_ckpt = cfg['extract_cfg']['mae_ckpt']
    clip_stride = cfg['extract_cfg']['feat_stride']
    clip_size = cfg['extract_cfg']['num_frames']
    downsample_rate = cfg['extract_cfg']['downsample_rate']
    n_processes = cfg['extract_cfg']['n_process_per_gpu']
    yolo_model = cfg['extract_cfg']['yolo_model']
    
    # device
    device = torch.device(f'cuda:{local_rank}')

    # setup dataset
    dataset = DatasetForVideoMaeFeauture(
                video_input, feat_dir, clip_size, clip_stride, downsample_rate
            )

    subloaders = []
    for pid in range(n_processes):
        sub_dataset = deepcopy(dataset)
        sub_dataset.split_dataset(pid, n_processes)
        data_sampler = torch.utils.data.DistributedSampler(sub_dataset)
        subloaders.append(DataLoader(sub_dataset, batch_size=1, sampler=data_sampler, num_workers=0, 
                                     shuffle=False, pin_memory=True))
    

    # setup the model
    yolo = YOLO(yolo_model).cuda()
    yolo.confidence_threshold = 0.2
    mae = create_model(
        mae_type,
        img_size=224,
        pretrained=False,
        num_classes=710,
        all_frames=16,
        tubelet_size=2,
        drop_path_rate=0.3,
        use_mean_pooling=True)
    ckpt = torch.load(mae_ckpt, map_location='cpu')
    for model_key in ['model', 'module']:
        if model_key in ckpt:
            ckpt = ckpt[model_key]
            break
    mae.load_state_dict(ckpt)
    mae.eval()
    mae.cuda()
    print(f'model complete, device: {device}, downsample_rate: {downsample_rate}')

    # multiprocess: 
    processes = []
    for pid in range(n_processes):
        p = mp.Process(target=extract_fn, args=(mae, yolo, subloaders[pid], cfg, pid, local_rank, downsample_rate))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()
        


if __name__ == '__main__':
    """Entry Point"""
    # the arg parser
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/YOUR_CONFIG.yaml')
    args = parser.parse_args()
    
    # load config
    with open(args.config, 'r') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    # DDP: local_rank is the id of GPU of this process
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')

    # To use CUDA with multiprocessing, must use the 'spawn' start method
    mp.set_start_method('spawn')
    mp.set_sharing_strategy('file_system')

    # generate npy
    extract_features(cfg, local_rank)
    
