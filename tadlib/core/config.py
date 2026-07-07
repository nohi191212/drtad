import yaml
import json
import os
from datetime import datetime

def merge_config(base_cfg: dict, tmp_cfg: dict):
    if not isinstance(base_cfg, dict):
        raise TypeError('merge_config: base_cfg  should be a dict')
    for k, v in base_cfg.items():
        if k not in tmp_cfg:
            tmp_cfg[k] = v
        else:
            if isinstance(v, dict):
                tmp_cfg[k] = merge_config(v, tmp_cfg[k])
            else:
                tmp_cfg[k] = v 
    return tmp_cfg


def load_config(config_file):
    cfg = {}
    
    # load tmp. config
    tmp_cfg = load_yaml(config_file)
    
    # load and merge base configs (model and dataset)
    base_cfg_paths = tmp_cfg['base']
    assert isinstance(base_cfg_paths, list)
    for base_cfg_path in base_cfg_paths:
        if not os.path.exists(base_cfg_path):
            raise FileNotFoundError(f"load_config:  base config file {base_cfg_path} not exists")
        cfg = merge_config(load_yaml(base_cfg_path), cfg) 
    
    # merge tmp. config
    cfg = merge_config(tmp_cfg, cfg)
    
    # update dataset
    if 'dataset' in tmp_cfg.keys():
        for k in ['train', 'val', 'test']:
            for kk, vv in cfg['dataset']['common'].items():
                cfg['dataset'][k][kk] = vv
        cfg['dataset']['evaluation']['ground_truth_filename'] = cfg['dataset']['common']['anno_file']
                
    return cfg


def save_config(cfg, config_file=None):
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if local_rank == 0:
        if config_file is None:
            config_file = os.path.join(cfg['work_dir'], 'config.yaml')
        with open(config_file, 'w') as f:
            yaml.dump(cfg, f, sort_keys=False, default_flow_style=False)


def load_yaml(yaml_file):
    if not os.path.exists(yaml_file):
        raise FileNotFoundError(f'load_yaml: {yaml_file} file not exists')
    with open(yaml_file, 'r') as f:
        file = yaml.load(f, Loader=yaml.FullLoader)
    return file


def load_json(json_file):
    if not os.path.exists(json_file):
        raise FileNotFoundError('load_json: .json file not exists')
    with open(json_file, 'r') as f:
        file = json.load(f)
    return file


def make_config(added_cfg:dict):
    work_path = os.getcwd()

    # load base config
    if 'base_config' in added_cfg:
        cfg = load_config(os.path.join(work_path, added_cfg['base_config']))
    else:
        cfg = {
            'extract_cfg': None,
        }
    cfg_type = added_cfg['config_type']
    
    
    # change config
    if cfg_type == 'extract':
        cfg['extract_cfg'] = added_cfg['extract_cfg']

    elif cfg_type == 'infer':
        raise NotImplementedError('infer config not implemented yet')
        
    elif cfg_type == 'stream_infer':
        cfg['stream_infer'] = {}
        cfg['stream_infer']['mae_type'] = added_cfg['mae_type']
        cfg['stream_infer']['mae_ckpt'] = added_cfg['mae_ckpt']
        cfg['stream_infer']['object_detector'] = added_cfg['object_detector']
        cfg['stream_infer']['action_detector'] = added_cfg['action_detector']
        cfg['stream_infer']['od_conf_thres'] = added_cfg['od_conf_thres']
        cfg['stream_infer']['ad_conf_thres'] = added_cfg['ad_conf_thres']
        cfg['stream_infer']['stream_list'] = added_cfg['stream_list']
        cfg['stream_infer']['simulate'] = added_cfg['simulate']
        cfg['stream_infer']['output_dir'] = added_cfg['output_dir']
        cfg['stream_infer']['downsample_rate'] = added_cfg['downsample_rate']
        if not os.path.exists(added_cfg['output_dir']):
            os.mkdir(added_cfg['output_dir'])

    # save new config
    cfg_dir = './configs/_history'
    date_time = datetime.now().strftime("_%Y%m%d_%H%M")
    new_cfg_path = os.path.join(cfg_dir, cfg_type + date_time + '.yaml')
    with open(new_cfg_path, 'w') as f:
        yaml.dump(cfg, f, sort_keys=False, default_flow_style=False)

    return new_cfg_path


def get_config(added_cfg:str):
    added_cfg = load_yaml(added_cfg)
    cfg = load_config(added_cfg['base_config'])
        
    cfg['stream_infer'] = {}
    for k, v in added_cfg.items():
        cfg['stream_infer'][k] = v 
    
    if not os.path.exists(added_cfg['output_dir']):
        os.makedirs(added_cfg['output_dir'])

    return cfg