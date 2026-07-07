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
    parser.add_argument("--config", default="configs/temp/actionformer/actionformer_thumos_i3d.yaml")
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
    exp_manager = ExperimentManager(cfg, mode="Train", use_ddp=(world_size > 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    exp_manager.info("Initializations finished")



    """2. create dataset / dataloader"""
    # datasets
    train_dataset = build_dataset(cfg["dataset"], mode="train")
    # val_dataset   = build_dataset(cfg["dataset"], mode="val")
    test_dataset  = build_dataset(cfg["dataset"], mode="test")

    # data loaders
    train_loader  = build_dataloader(train_dataset, is_training=True, loader_cfg=cfg["loader"]["train"])
    # val_loader    = build_dataloader(val_dataset, is_training=False, loader_cfg=cfg["loader"]["val"])
    test_loader   = build_dataloader(test_dataset, is_training=False, loader_cfg=cfg["loader"]["test"])



    """3. create model, optimizer, and scheduler"""
    # model
    model = build_detector(cfg["model"]).to(local_rank)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    
    # optimizer
    optimizer = build_optimizer(cfg["train"]["optimizer"], model)
    
    # schedule
    scheduler = build_scheduler(cfg["train"]["scheduler"], optimizer, len(train_loader))
    
    # model EMA
    print("Using model EMA ...")
    model_ema = ModelEma(model, decay=cfg["train"]["ema_alpha"])


    """4. training / validation loop"""
    exp_manager.info("Start training model {:s} ...".format(cfg["model"]["type"]))

    # start training
    max_epoch = int(os.environ.get("MAX_EPOCH", cfg["train"]["scheduler"]["max_epoch"]))
    start_eval_epoch = int(os.environ.get("EVAL_START_EPOCH", cfg["train"]["workflow"]["eval_start_epoch"]))
    eval_interval = cfg["train"]["workflow"].get("eval_interval", 1)
    if start_eval_epoch < 1:
        raise ValueError(f"eval_start_epoch must be >= 1, but got {start_eval_epoch}")
    if eval_interval < 1:
        raise ValueError(f"eval_interval must be >= 1, but got {eval_interval}")
    best_mAP = 0              
    best_ep = 0                 # best model出现的回合

    exp_manager.wechat_message(title='训练开始', desp=f'work_id: {exp_manager.work_id}')
    model.train()
    
    for epoch in range(0, max_epoch):   # 如果从0训练, start=0; 如果从ckpt加载训练, start=保存点
        train_loader.sampler.set_epoch(epoch)
        current_epoch = epoch + 1

        # train for one epoch
        train_one_epoch(
            train_loader,
            model,
            optimizer,
            scheduler,
            epoch,
            exp_manager=exp_manager,
            model_ema=model_ema,
            clip_grad_l2norm=cfg["train"]["clip_grad_norm"],
            logging_interval=cfg["train"]["workflow"]["logging_interval"],
        )

        should_eval = (
            current_epoch >= start_eval_epoch
            and (current_epoch - start_eval_epoch) % eval_interval == 0
        )
        if should_eval and local_rank == 0:
            mAP = eval_one_epoch(
                test_loader,
                model,
                cfg,
                exp_manager,
                model_ema=model_ema
            )
            exp_manager.mAPs.append(mAP)
            exp_manager.save_checkpoint(model, model_ema, optimizer, scheduler, current_epoch, ckpt_name=f"{mAP:.4f}")
            
            if mAP > best_mAP:
                best_mAP = mAP
                best_ep = current_epoch
                exp_manager.info(f"epoch: {current_epoch}, mAP: {mAP}, best so far.")
            else:
                exp_manager.info(f"epoch: {current_epoch}, mAP: {mAP}, best epoch {best_ep} with {best_mAP} mAP.")
            # exp_manager.wechat_message(title=f'Epoch {current_epoch} finished', desp=f'local_rank: {local_rank}, best epoch: {best_ep}, mAP: {best_mAP}')

                
            # early stopping
            if exp_manager.early_stop():
                exp_manager.info("Early stopping at epoch {:d}".format(current_epoch))
                break
    
    exp_manager.info(f"Training finished, best epoch {best_ep} with {best_mAP} mAP.")
    exp_manager.wechat_message(title='Training finished', desp=f'work_id: {exp_manager.work_id}, best epoch: {best_ep}, mAP: {best_mAP}')
    
    return


################################################################################
if __name__ == "__main__":
    main()
