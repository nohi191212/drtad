import torch
import torch.nn as nn
import torch.nn.functional as F

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class Mish(nn.Module):
    def forward(self, x):
        softplus = torch.log1p(torch.exp(x))  # softplus(x) = ln(1 + e^x)
        return x * torch.tanh(softplus)

