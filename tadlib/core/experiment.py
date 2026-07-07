import torch
import os
import numpy as np
import random
import torch
import torch.distributed as dist
import matplotlib.pyplot as plt  
import csv

# WeChat message (Server酱)
import requests
import re

from .config import save_config
from ..utils import create_folder, setup_logger

class ExperimentManager:
    def __init__(self, cfg, mode, use_ddp=True) -> None:                    
        # DDP init
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.rank = int(os.environ.get("RANK", 0))
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
        print(f"Distributed init (rank {self.rank}/{self.world_size}, local rank {self.local_rank})")
        self.use_ddp = use_ddp and self.world_size > 1
        if self.use_ddp:
            if self.device.type != "cuda":
                raise RuntimeError("Distributed training/testing requires CUDA in this project.")
            dist.init_process_group("nccl", rank=self.rank, world_size=self.world_size)
            torch.cuda.set_device(self.local_rank)
        elif self.device.type == "cuda":
            torch.cuda.set_device(self.local_rank)
        
        # set random seed
        print(f"Random seed: {cfg['random_seed']}")
        set_seed(cfg['random_seed'])
        
        # work_dir of this exp
        self.work_dir = cfg['work_dir']
        create_folder(self.work_dir)
        self.work_id = os.path.basename(self.work_dir)
        
        # save config
        save_config(cfg)
        
        # ckpt dir for saving checkpoints
        self.ckpt_dir = os.path.join(self.work_dir, "checkpoint")
        create_folder(self.ckpt_dir)
        
        # output dir for prediction.json
        self.output_dir = os.path.join(self.work_dir, 'outputs')
        create_folder(self.output_dir)
            
        # setup logger
        self.logger = setup_logger(name=mode, save_dir=self.output_dir, distributed_rank=self.rank)
        self.logger.info(f"Using torch version: {torch.__version__}, CUDA version: {torch.version.cuda}")
        
        # WeChat message (Server酱) key
        self.server_key = cfg.get('SENDKEY', None)
        
        # record
        self.losses = {}
        self.mAPs = []
        self.loss_output_file = os.path.join(self.output_dir, 'losses.csv')
        self.mAP_output_file = os.path.join(self.output_dir,'mAPs.csv')
        
    
    def early_stop(self):
        if len(self.mAPs) < 4 or not isinstance(self.mAPs[-1], float):
            return False
        
        if self.mAPs[-1] < self.mAPs[-2] < self.mAPs[-3] < self.mAPs[-4]:
            return True 
        else:
            return False
        
        
    def info(self, msg, *args, **kwargs):
        if self.local_rank == 0:
            self.logger.info(msg, *args, **kwargs)
            
    def update_loss(self, key, value):
        if key not in self.losses:
            self.losses[key] = []
        self.losses[key].append(value)
        
    def get_loss_names(self):
        return list(self.losses.keys())
        
    def loss_to_csv(self):
        if self.local_rank != 0: return
        
        if not os.path.exists(self.loss_output_file):
            with open(self.loss_output_file, 'w') as f:
                writer = csv.writer(f)
                writer.writerow(self.losses.keys())
                row = [self.losses[k][-1] for k in self.losses.keys()]
                writer.writerow(row)
        else:
            with open(self.loss_output_file, 'a') as f:
                writer = csv.writer(f)
                row = [self.losses[k][-1] for k in self.losses.keys()]
                writer.writerow(row)
        
    def avg_loss(self, key, steps):
        if key not in self.losses:
            raise ValueError(f"Loss {key} not found in losses")
        losses = self.losses[key][-steps:]
        return sum(losses) / len(losses)
        
        
    def save_checkpoint(self, model, model_ema, optimizer, scheduler, epoch, ckpt_name=None):
        if self.local_rank != 0: return 
            
        save_dir = os.path.join(self.work_dir, "checkpoint")

        save_states = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }

        if model_ema != None:
            save_states.update({"state_dict_ema": model_ema.module.state_dict()})

        if not os.path.exists(save_dir):
            os.mkdir(save_dir)
        if ckpt_name:
            checkpoint_path = os.path.join(save_dir, f"epoch_{epoch}_{ckpt_name}.pth")
        else:
            checkpoint_path = os.path.join(save_dir, f"epoch_{epoch}.pth")
        torch.save(save_states, checkpoint_path)
        
    
    def wechat_message(self, title, desp='', options=None):
        sendkey = self.server_key
        if sendkey is None or self.local_rank != 0:
            return
        
        if options is None:
            options = {}
        # 判断 sendkey 是否以 'sctp' 开头，并提取数字构造 URL
        if sendkey.startswith('sctp'):
            match = re.match(r'sctp(\d+)t', sendkey)
            if match:
                num = match.group(1)
                url = f'https://{num}.push.ft07.com/send/{sendkey}.send'
            else:
                raise ValueError('Invalid sendkey format for sctp')
        else:
            url = f'https://sctapi.ftqq.com/{sendkey}.send'
        params = {
            'title': title,
            'desp': desp,
            **options
        }
        headers = {
            'Content-Type': 'application/json;charset=utf-8'
        }
        response = requests.post(url, json=params, headers=headers)
        result = response.json()
        return result

        
    def output_losses(self):  
        # output .jpg
        time_steps = list(range(len(self.train_det_losses)))  # 时间步从0到999  
        
        plt.figure(figsize=(10, 6))  
        plt.plot(time_steps, self.train_det_losses, label='Train Loss')
        if len(self.train_det_losses) == len(self.val_det_losses):
            plt.plot(time_steps, self.val_det_losses, label='Val Loss')
        plt.plot()  
        
        plt.xlabel('Epoch')  
        plt.ylabel('Detection Loss')   
        plt.legend()  
        plt.grid(True) 
        
        save_img_name = 'loss_curve.jpg'
        plt.savefig(os.path.join(self.work_dir, save_img_name))
        
        
        # output .csv
        if len(self.train_det_losses) == len(self.val_det_losses):
            headers = ["train_det_loss", "train_cls_loss", "train_reg_loss", "train_dom_loss", 
                       "val_det_loss", "val_cls_loss", "val_reg_loss"]  
            data = [[float(tl),float(tc),float(tr),float(td),float(vl),float(vc),float(vr)] 
                    for tl, tc, tr, td, vl, vc, vr in 
                    zip(self.train_det_losses, self.train_cls_losses, self.train_reg_losses, self.train_dom_losses, 
                        self.val_det_losses, self.val_cls_losses, self.val_reg_losses)]
        else:
            headers = ["train_det_loss", "train_cls_loss", "train_reg_loss", "train_dom_loss"]  
            data = [[float(tl),float(tc),float(tr),float(td)] 
                    for tl, tc, tr, td in 
                    zip(self.train_det_losses, self.train_cls_losses, self.train_reg_losses, self.train_dom_losses)]
            
        with open(os.path.join(self.work_dir, 'losses.csv'), 'w') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(data)
            
    def output_mAPs(self):
        plt.figure(figsize=(10, 6))  
        plt.plot(self.mAPs)
        plt.plot()  
        
        plt.xlabel('Epoch')  
        plt.ylabel('Average mAP')   
        plt.grid(True) 
        
        save_img_name = 'mAP_curve.jpg'
        plt.savefig(os.path.join(self.work_dir, save_img_name))
        
        headers = ["mAP"]  
        data = [[mAP*100] for mAP in self.mAPs]
            
        with open(os.path.join(self.work_dir, 'mAPs.csv'), 'w') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(data)

def set_seed(seed, disable_deterministic=False):
    """Set randon seed for pytorch and numpy"""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    if disable_deterministic:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
