import copy
import os
import pickle
import random
import torch
import random
import pandas as pd
import numpy as np

from ..register import register_pipeline
from torch.nn import functional as F


@register_pipeline("Augmentation")
class Augmentation:
    def __init__(self, inputs, p_drop=0.01, p_drop_t=0.1, noise=0.005):
        self.inputs = inputs
        self.p_drop_all = p_drop
        self.p_drop_temporal = p_drop_t
        self.noise = noise
        self.aug_pipeline = [self.dropout_all, self.dropout_temporal, self.add_noise]
        
    def dropout_all(self, inputs):
        return F.dropout(inputs, p=self.p_drop_all)
    
    def dropout_temporal(self, inputs):
        C, T = inputs.shape
        mask = torch.ones((1, T), device=inputs.device)
        mask = F.dropout(mask, p=self.p_drop_temporal)
        return inputs * mask
    
    def add_noise(self, inputs):
        noise = torch.randn_like(inputs, device=inputs.device) * self.noise
        return inputs + noise

    def __call__(self, results):
        inputs = results[self.inputs]
        for aug in self.aug_pipeline:
            inputs = aug(inputs)
        results["inputs"] = inputs
        return results
