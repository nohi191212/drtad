'''
    functions handles:
        check:  check the shape of input/output
        visualization: t-SNE
'''
import os
import numpy as np
import random
import torch
import psutil
import yaml


def check_params(loss, model: torch.nn.Module, q=False):
    with open('params.txt', 'a') as f:
        for name, param in model.named_parameters():
            f.write(f"层名称: {name}, 参数量: {param.numel()}\n")
    
    total_params = sum(p.numel() for p in model.parameters())
    with open('params.txt', 'a') as f:
        f.write(f"总参数量: {total_params}\n")
    print(f"Total number of parameters: {total_params}")
    
    grads = torch.autograd.grad(loss, model.parameters())
    total_grad_params = sum(grad.numel() for grad in grads)
    print(f"Total number of grad parameters: {total_grad_params}")
    if q:
        quit()
    

def n_param(model):
    return sum(p.numel() for p in model.parameters())

def get_gpu_mem_info(gpu_id, info=None):
    """
    根据显卡 id 获取显存使用信息, 单位 MB
    :param gpu_id: 显卡 ID
    :return: total 所有的显存，used 当前使用的显存, free 可使用的显存
    """
    import pynvml
    pynvml.nvmlInit()
    if gpu_id < 0 or gpu_id >= pynvml.nvmlDeviceGetCount():
        print(f'gpu_id {gpu_id} 对应的显卡不存在!')
        return

    handler = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
    meminfo = pynvml.nvmlDeviceGetMemoryInfo(handler)
    total = round(meminfo.total / 1024 / 1024 / 1024 , 2)
    used = round(meminfo.used / 1024 / 1024 / 1024, 2)
    free = round(meminfo.free / 1024 / 1024 / 1024, 2)
    if info is None:
        print(f"GPU {gpu_id}: used {used:.02f} GB,  free {free:.02f} GB")
    else:
        print(f"{info}, GPU {gpu_id}: used {used:.02f} GB,  free {free:.02f} GB")


def get_cpu_mem_info():
    """
    获取当前机器的内存信息, 单位 MB
    :return: mem_total 当前机器所有的内存 mem_free 当前机器可用的内存 mem_process_used 当前进程使用的内存
    """
    mem_total = round(psutil.virtual_memory().total / 1024 / 1024 / 1024, 2)
    mem_free = round(psutil.virtual_memory().available / 1024 / 1024 / 1024, 2)
    mem_process_used = round(psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024 / 1024, 2)
    print(f"memory: used {mem_process_used:.02f} GB,  free {mem_free:.02f} GB")


def qprint(*args):
    print('----qprint----')
    for i in args:
        print(i)
    quit()

def lprint(info, local_rank) -> None:
    if local_rank == 0:
        print(info)

def isnan(x):
    if isinstance(x, (list,tuple)):
        return isnan(x[0])
    if isinstance(x, torch.Tensor):
        return torch.isnan(x).any()
    if isinstance(x, dict):
        return isnan(x['segments'])


def save_tensor(tensor, txt):
    assert isinstance(tensor, torch.Tensor), "Not a torch.Tensor!"
    if len(tensor.shape) < 3:
        context = tensor.detach().cpu().numpy()
    else:
        context = tensor[0].detach().cpu().numpy()
    np.savetxt(txt, context)

def deal_state_dict(state_dict):
    for key in list(state_dict.keys()):
        if not key.startswith('module'):
            new_key = 'module.'+key
            state_dict[new_key] = state_dict.pop(key)        
    return state_dict

def remove_module_(state_dict):
    for key in list(state_dict.keys()):
        if key.startswith('module'):
            new_key = key[7:]
            state_dict[new_key] = state_dict.pop(key)        
    return state_dict


def create_folder(folder_path):
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if local_rank == 0:
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            

def save_config(config, work_dir):
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if local_rank == 0:
        config_path = os.path.join(work_dir, 'config.yaml')
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)