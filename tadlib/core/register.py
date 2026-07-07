# modify from https://github.com/happyharrycn/actionformer_release/blob/main/libs/modeling/models.py
import os
import inspect
import torch

def builder_error_message(func):
    def wrapper(cfg, **kwargs):
        try:
            return func(cfg, **kwargs)
        except Exception as e:
            raise e
    return wrapper

# class to file path
cls_to_path = {}

# backbone
backbones = {}
def register_backbone(name):
    def decorator(cls):
        file_path = inspect.getfile(cls)
        cls_to_path[name] = file_path
        backbones[name] = cls
        return cls
    return decorator

# neck (e.g., FPN)
necks = {}
def register_neck(name):
    def decorator(cls):
        file_path = inspect.getfile(cls)
        cls_to_path[name] = file_path
        necks[name] = cls
        return cls
    return decorator

# location generator (point, segment, etc)
generators = {}
def register_generator(name):
    def decorator(cls):
        file_path = inspect.getfile(cls)
        cls_to_path[name] = file_path
        generators[name] = cls
        return cls
    return decorator

# head
heads = {}
def register_head(name):
    def decorator(cls):
        file_path = inspect.getfile(cls)
        cls_to_path[name] = file_path
        heads[name] = cls
        return cls
    return decorator

# loss
losses = {}
def register_loss(name):
    def decorator(cls):
        file_path = inspect.getfile(cls)
        cls_to_path[name] = file_path
        losses[name] = cls
        return cls
    return decorator

# meta arch (the actual implementation of each model)
detectors = {}
def register_detector(name):
    def decorator(cls):
        file_path = inspect.getfile(cls)
        cls_to_path[name] = file_path
        detectors[name] = cls
        return cls
    return decorator

# classifier
classifiers = {}
def register_classifier(name):
    def decorator(cls):
        file_path = inspect.getfile(cls)
        cls_to_path[name] = file_path
        classifiers[name] = cls
        return cls
    return decorator

# builder functions
@builder_error_message
def build_backbone(backbone_cfg) -> torch.nn.Module:
    name = backbone_cfg['type']
    backbone_cfg.pop('type')
    backbone = backbones[name](**backbone_cfg)
    return backbone

@builder_error_message
def build_neck(neck_cfg) -> torch.nn.Module:
    name = neck_cfg['type']
    neck_cfg.pop('type')
    neck = necks[name](**neck_cfg)
    return neck

@builder_error_message
def build_generator(generator_cfg):
    name = generator_cfg['type']
    generator_cfg.pop('type')
    generator = generators[name](**generator_cfg)
    return generator

@builder_error_message
def build_head(head_cfg) -> torch.nn.Module:
    name = head_cfg['type']
    head_cfg.pop('type')
    head = heads[name](**head_cfg)
    return head

@builder_error_message
def build_loss(loss_cfg):
    name = loss_cfg['type']
    loss_cfg.pop('type')
    loss = losses[name](**loss_cfg)
    return loss

@builder_error_message
def build_detector(model_cfg: dict) -> torch.nn.Module:
    name = model_cfg['type']
    model_cfg.pop('type')
    detector = detectors[name](**model_cfg)
    model_cfg['type'] = name
    return detector

@builder_error_message
def build_classifier(classifier_cfg):
    name = classifier_cfg['type']
    classifier_cfg.pop('type')
    classifier = classifiers[name](**classifier_cfg)
    return classifier