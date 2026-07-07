# common used libs
import argparse
import os
import sys

sys.dont_write_bytecode = True
path = os.path.join(os.path.dirname(__file__), "..")
if path not in sys.path:
    sys.path.insert(0, path)
    
import yaml
from copy import deepcopy

# torch imports
import torch
import torch.nn as nn
import torch.utils.data

# our code
import tadlib.models # import modules
import tadlib.datasets # register datasets
from tadlib.core import (load_config, ExperimentManager,
                  build_detector, build_optimizer, build_scheduler, 
                  train_one_epoch, val_one_epoch, eval_one_epoch)
from tadlib.datasets import build_dataset, build_dataloader
from tadlib.utils import ModelEma

# distributed
from torch.nn.parallel import DistributedDataParallel as DDP


################################################################################

def parse_args():
    """initializations"""
    # parse args
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/temp/actionformer/actionformer_thumos_i3d.yaml')
    parser.add_argument('--ckpt', default='exps/actionformer_thumos_i3d/checkpoint/best.pth')
    args = parser.parse_args()
    
    return args
    

def main():
    """main function that handles training"""

    """1. Initializations"""
    # parse args
    args = parse_args()
    cfg = load_config(args.config)
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # set logger & seed & DDP & ckpt folder
    exp_manager = ExperimentManager(cfg, mode='Test', use_ddp=(world_size > 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    exp_manager.info('Initializations finished')



    """2. create dataset / dataloader"""
    # dataset
    test_dataset  = build_dataset(cfg['dataset'], mode='test')

    # data loader
    test_loader   = build_dataloader(test_dataset, is_training=False, loader_cfg=cfg['loader']['test'])



    """3. create model, optimizer, and scheduler"""
    # model
    model = build_detector(cfg["model"]).to(exp_manager.device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    checkpoint = torch.load(args.ckpt, map_location=exp_manager.device)
    model.load_state_dict(checkpoint["state_dict_ema"])
    

    """4. testing"""
    exp_manager.info("Start testing model {:s} ...".format(cfg['model']['type']))
    eval_one_epoch(
        test_loader,
        model,
        cfg,
        exp_manager,
    )

    exp_manager.info(f'Testing finished.')
    
    return


################################################################################
if __name__ == '__main__':
    main()
