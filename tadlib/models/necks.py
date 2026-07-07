import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import math

from .blocks import ConvModule
from .utils import Mish, Swish
from ..core.register import register_neck

@register_neck("FPN")
class FPN(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_levels,
        norm_cfg=None,
    ):
        super().__init__()

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        if isinstance(in_channels, int):
            in_channels = [in_channels] * num_levels

        for i in range(num_levels):
            self.lateral_convs.append(
                ConvModule(
                    in_channels[i],
                    out_channels,
                    kernel_size=1,
                    norm_cfg=norm_cfg,
                )
            )
            self.fpn_convs.append(
                ConvModule(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    norm_cfg=norm_cfg,
                )
            )

    def forward(self, input_list, mask_list):
        assert len(input_list) == len(self.lateral_convs)

        # build laterals
        laterals = [self.lateral_convs[i](input_list[i], mask_list[i])[0] for i in range(len(self.lateral_convs))]

        # build top-down path
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] += F.interpolate(laterals[i], scale_factor=2, mode="nearest")

        # build outputs
        fpn_outs = [self.fpn_convs[i](laterals[i], mask_list[i])[0] for i in range(len(laterals))]
        return fpn_outs, mask_list



@register_neck("FPNIdentity")
class FPNIdentity(nn.Module):
    def __init__(
        self,
        in_channels,  # input feature channels, len(in_channels) = #levels
        out_channels,  # output feature channel
        num_levels=0,
        scale_factor=2.0,  # downsampling rate between two fpn levels
        start_level=0,  # start fpn level
        end_level=-1,  # end fpn level
        norm_cfg=dict(type="LN"),  # if no norm, set to none
    ):
        super().__init__()

        self.in_channels = [in_channels] * num_levels
        self.out_channel = out_channels
        self.scale_factor = scale_factor

        self.start_level = start_level
        if end_level == -1:
            self.end_level = len(self.in_channels)
        else:
            self.end_level = end_level
        assert self.end_level <= len(self.in_channels)
        assert (self.start_level >= 0) and (self.start_level < self.end_level)

        if norm_cfg is not None:
            norm_cfg = copy.copy(norm_cfg)  # make a copy
            norm_type = norm_cfg["type"]
            norm_cfg.pop("type")
            self.norm_type = norm_type
        else:
            self.norm_type = None

        self.fpn_norms = nn.ModuleList()
        for i in range(self.start_level, self.end_level):
            # check feat dims
            assert self.in_channels[i] == self.out_channel

            if self.norm_type == "BN":
                fpn_norm = nn.BatchNorm1d(num_features=out_channels, **norm_cfg)
            elif self.norm_type == "GN":
                fpn_norm = nn.GroupNorm(num_channels=out_channels, **norm_cfg)
            elif self.norm_type == "LN":
                fpn_norm = nn.LayerNorm(out_channels, eps=1e-6)
            else:
                assert self.norm_type is None
                fpn_norm = nn.Identity()
            self.fpn_norms.append(fpn_norm)

    def forward(self, inputs, fpn_masks):
        # inputs must be a list / tuple
        assert len(inputs) == len(self.in_channels)
        assert len(fpn_masks) == len(self.in_channels)

        # apply norms, fpn_masks will remain the same with 1x1 convs
        fpn_feats = tuple()
        new_fpn_masks = tuple()
        for i in range(len(self.fpn_norms)):
            x = inputs[i + self.start_level]
            if self.norm_type == "LN":
                x = self.fpn_norms[i](x.permute(0, 2, 1)).permute(0, 2, 1)
            else:
                x = self.fpn_norms[i](x)
            fpn_feats += (x,)
            new_fpn_masks += (fpn_masks[i + self.start_level],)

        return fpn_feats, new_fpn_masks



def _process_mask(mask):
    # 确保mask的形状与特征相匹配
    if mask.dim() == 2:
        mask = mask.unsqueeze(1)  # (batch_size, 1, sequence_length)
    elif mask.dim() == 3:
        mask = mask
    else:
        raise ValueError(f"Unexpected mask shape: {mask.shape}")
    return mask


class CrossLayerAggregation(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels, 
        act_cfg=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.vk = nn.Conv1d(in_channels, out_channels*2, kernel_size=1)
        self.q = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.scaler = math.sqrt(out_channels)
        
        # upward alignment
        self.psi_1 = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.psi_2 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.maxpooling = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        # downward alignment
        self.phi = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        
        # activation
        if act_cfg is None:
            self.act = nn.Identity()
        elif act_cfg["type"] == "relu":
            self.act = nn.ReLU()
        elif act_cfg["type"] == "mish":
            self.act = Mish()
        elif act_cfg["type"] == "swish":
            self.act = Swish()
        else:
            raise ValueError(f"Unsupported activation type: {act_cfg['type']}")
        
        # for name, param in self.named_parameters():
        #     print(f"Parameter Name: {name}")
        #     print(f"Shape: {param.shape}")
        #     print(f"Initial Values: \n{param.data}\n")
        
    def forward(self, up_input, down_input):
        # target, source = (bsz, c, t)
        up2down = F.interpolate(up_input + self.phi(up_input), size=(down_input.shape[-1]), mode='nearest') # nearest | bilinear
        down2up = self.maxpooling(down_input) + self.psi_2(self.act(self.psi_1(down_input)))
        vk_u2d = self.vk(up2down)
        vk_d2u = self.vk(down2up)
        v_u2d, k_u2d = torch.split(vk_u2d, [self.out_channels, self.out_channels], dim=1) # (bsz, n_dim, t_len)
        v_d2u, k_d2u = torch.split(vk_d2u, [self.out_channels, self.out_channels], dim=1)
        q_u = self.q(up_input)
        q_d = self.q(down_input)
        # attn: channel attention
        attn_d2u = F.softmax(torch.bmm(q_u, k_d2u.permute(0, 2, 1)) / self.scaler, dim=-1)
        attn_u2d = F.softmax(torch.bmm(q_d, k_u2d.permute(0, 2, 1)) / self.scaler, dim=-1)
        up_output = up_input + torch.bmm(attn_d2u, v_d2u) 
        down_output = down_input + torch.bmm(attn_u2d, v_u2d)
        
        return up_output, down_output
        

@register_neck("MSCA")
class MSCA(nn.Module):
    def __init__(
        self,
        in_channels,  # input feature channels, len(in_channels) = #levels
        out_channels,  # output feature channel
        num_levels=0,
        scale_factor=2.0,  # downsampling rate between two fpn levels
        start_level=0,  # start fpn level
        end_level=-1,  # end fpn level
        norm_cfg=dict(type="LN"),  # if no norm, set to none
        act_cfg=None,  # activation function
        top_forbidden_num=0,
    ):
        super().__init__()
        self.top_forbidden_num = top_forbidden_num
        self.num_levels = num_levels
        self.in_channels = [in_channels] * num_levels
        self.out_channel = out_channels
        self.scale_factor = scale_factor

        self.start_level = start_level
        if end_level == -1:
            self.end_level = len(self.in_channels)
        else:
            self.end_level = end_level
        assert self.end_level-self.start_level <= len(self.in_channels)
        assert (self.start_level >= 0) and (self.start_level < self.end_level)

        if norm_cfg is not None:
            norm_cfg = copy.copy(norm_cfg)  # make a copy
            norm_type = norm_cfg["type"]
            norm_cfg.pop("type")
            self.norm_type = norm_type
        else:
            self.norm_type = None
            
        # cross-layer aggregation
        self.cla = CrossLayerAggregation(in_channels, out_channels, act_cfg)
            
        # norm
        self.fpn_norms = nn.ModuleList()
        for i in range(self.num_levels):
            # check feat dims
            assert self.in_channels[i] == self.out_channel

            if self.norm_type == "BN":
                fpn_norm = nn.BatchNorm1d(num_features=out_channels, **norm_cfg)
            elif self.norm_type == "GN":
                fpn_norm = nn.GroupNorm(num_channels=out_channels, **norm_cfg)
            elif self.norm_type == "LN":
                fpn_norm = nn.LayerNorm(out_channels, eps=1e-6)
            else:
                assert self.norm_type is None
                fpn_norm = nn.Identity()
            self.fpn_norms.append(fpn_norm)

    def forward(self, inputs, fpn_masks):
        
        inputs = inputs[self.start_level:self.end_level]
        fpn_masks = fpn_masks[self.start_level:self.end_level]
        # inputs must be a list / tuple
        assert len(inputs) == len(self.in_channels)
        assert len(fpn_masks) == len(self.in_channels)
        
        # apply feature aggregation
        ag_inputs = [inputs[lvl] for lvl in range(len(inputs))]
        ag_masks = [fpn_masks[lvl] for lvl in range(len(fpn_masks))]
        assert len(ag_inputs) == len(inputs), f"len({ag_inputs}) == len({inputs})"
        for i in range(len(self.fpn_norms) - self.top_forbidden_num - 1, 0, -1):
            x_up = ag_inputs[i]
            x_down = ag_inputs[i-1]
            ag_inputs[i], ag_inputs[i-1] = \
                self.cla(x_up, x_down)

        # apply norms, fpn_masks will remain the same with 1x1 convs
        # fpn_feats = tuple()
        # new_fpn_masks = tuple()
        # for i in range(len(self.fpn_norms)):
        #     x = ag_inputs[i]
        #     if self.norm_type == "LN":
        #         x = self.fpn_norms[i](x.permute(0, 2, 1)).permute(0, 2, 1)
        #     else:
        #         x = self.fpn_norms[i](x)
        #     fpn_feats += (x,)
        #     new_fpn_masks += (fpn_masks[i],)

        # apply norms and masks
        fpn_feats = []
        new_fpn_masks = []
        for i in range(len(self.fpn_norms)):
            x = ag_inputs[i]
            if self.norm_type == "LN":
                x = self.fpn_norms[i](x.permute(0, 2, 1)).permute(0, 2, 1)
            else:
                x = self.fpn_norms[i](x)
            mask = ag_masks[i]
            x = x * _process_mask(mask)

            fpn_feats.append(x)
            new_fpn_masks.append(mask)
            
        return fpn_feats, new_fpn_masks