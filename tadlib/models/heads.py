import math
import torch
import torch.nn as nn
from torch.nn import functional as F


from .blocks import (ConvModule, Scale, TrainableMappingModule,
                     CrossAttentionModuleV1, CrossAttentionModuleV2,
                     CrossAttentionModuleV3, CrossAttentionModuleV4,)
from ..core.register import register_head, build_generator, build_loss

@register_head("ConvHead")
class ConvHead(nn.Module):
    def __init__(
        self,
        num_classes,
        in_channels,
        feat_channels,
        num_convs=3,
        prior_generator=None,
        loss=None,
        loss_normalizer=100,
        loss_normalizer_momentum=0.9,
        center_sample="radius",
        center_sample_radius=1.5,
        label_smoothing=0,
        cls_prior_prob=0.01,
        loss_weight=1.0,
        filter_similar_gt=True,
        norm_cfg=dict(type="LN"),
        act_cfg=dict(type="relu"),
    ):
        super(ConvHead, self).__init__()

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.num_convs = num_convs
        self.cls_prior_prob = cls_prior_prob
        self.label_smoothing = label_smoothing
        self.filter_similar_gt = filter_similar_gt

        self.loss_weight = loss_weight
        self.center_sample = center_sample
        self.center_sample_radius = center_sample_radius
        self.loss_normalizer_momentum = loss_normalizer_momentum
        self.register_buffer("loss_normalizer", torch.tensor(loss_normalizer))  # save in the state_dict

        # point generator
        self.prior_generator = build_generator(prior_generator)
        
        # norm and activation
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg

        self._init_layers()

        self.cls_loss = build_loss(loss["cls_loss"])
        self.reg_loss = build_loss(loss["reg_loss"])

    def _init_layers(self):
        """Initialize layers of the head."""
        self._init_cls_convs()
        self._init_reg_convs()
        self._init_heads()

    def _init_cls_convs(self):
        """Initialize classification conv layers of the head."""
        self.cls_convs = nn.ModuleList([])
        for i in range(self.num_convs):
            self.cls_convs.append(
                ConvModule(
                    self.in_channels if i == 0 else self.feat_channels,
                    self.feat_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                )
            )

    def _init_reg_convs(self):
        """Initialize bbox regression conv layers of the head."""
        self.reg_convs = nn.ModuleList([])
        for i in range(self.num_convs):
            self.reg_convs.append(
                ConvModule(
                    self.in_channels if i == 0 else self.feat_channels,
                    self.feat_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                )
            )

    def _init_heads(self):
        """Initialize predictor layers of the head."""
        self.cls_head = nn.Conv1d(self.feat_channels, self.num_classes, kernel_size=3, padding=1)
        self.reg_head = nn.Conv1d(self.feat_channels, 2, kernel_size=3, padding=1)
        self.scale = nn.ModuleList([Scale() for _ in range(len(self.prior_generator.strides))])

        # use prior in model initialization to improve stability
        # this will overwrite other weight init
        if self.cls_prior_prob > 0:
            bias_value = -(math.log((1 - self.cls_prior_prob) / self.cls_prior_prob))
            nn.init.constant_(self.cls_head.bias, bias_value)

    def forward_train(self, feat_list, mask_list, gt_segments, gt_labels, **kwargs):
        cls_pred = []
        reg_pred = []

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat = feat
            reg_feat = feat

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)

            cls_pred.append(self.cls_head(cls_feat))
            reg_pred.append(F.relu(self.scale[l](self.reg_head(reg_feat))))

        points = self.prior_generator(feat_list)

        losses = self.losses(cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels)
        return losses

    def forward_test(self, feat_list, mask_list, **kwargs):
        cls_pred = []
        reg_pred = []

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat = feat
            reg_feat = feat

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)

            cls_pred.append(self.cls_head(cls_feat))
            reg_pred.append(F.relu(self.scale[l](self.reg_head(reg_feat))))

        points = self.prior_generator(feat_list)

        # get refined proposals and scores
        proposals, scores = self.get_valid_proposals_scores(points, reg_pred, cls_pred, mask_list)  # list [T,2]
        return proposals, scores

    def get_refined_proposals(self, points, reg_pred):
        points = torch.cat(points, dim=0)  # [T,4]
        reg_pred = torch.cat(reg_pred, dim=-1).permute(0, 2, 1)  # [B,T,2]

        start = points[:, 0][None] - reg_pred[:, :, 0] * points[:, 3][None]
        end = points[:, 0][None] + reg_pred[:, :, 1] * points[:, 3][None]
        proposals = torch.stack((start, end), dim=-1)  # [B,T,2]
        return proposals

    def get_valid_proposals_scores(self, points, reg_pred, cls_pred, mask_list):
        # apply regression to get refined proposals
        proposals = self.get_refined_proposals(points, reg_pred)  # [B,T,2]
        # proposal scores
        scores = torch.cat(cls_pred, dim=-1).permute(0, 2, 1).sigmoid()  # [B,T,num_classes]

        # mask out invalid, and return a list with batch size
        masks = torch.cat(mask_list, dim=1)  # [B,T]
        new_proposals, new_scores = [], []
        for proposal, score, mask in zip(proposals, scores, masks):
            new_proposals.append(proposal[mask])  # [T,2]
            new_scores.append(score[mask])  # [T,num_classes]
        return new_proposals, new_scores

    def losses(self, cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels):
        gt_cls, gt_reg = self.prepare_targets(points, gt_segments, gt_labels)

        # positive mask
        gt_cls = torch.stack(gt_cls)
        valid_mask = torch.cat(mask_list, dim=1)
        pos_mask = torch.logical_and((gt_cls.sum(-1) > 0), valid_mask)
        num_pos = pos_mask.sum().item()

        # maintain an EMA of foreground to stabilize the loss normalizer
        # useful for small mini-batch training
        if self.training:
            self.loss_normalizer = self.loss_normalizer_momentum * self.loss_normalizer + (
                1 - self.loss_normalizer_momentum
            ) * max(num_pos, 1)
            loss_normalizer = self.loss_normalizer
        else:
            loss_normalizer = max(num_pos, 1)

        # 1. classification loss
        cls_pred = [x.permute(0, 2, 1) for x in cls_pred]
        cls_pred = torch.cat(cls_pred, dim=1)[valid_mask]
        gt_target = gt_cls[valid_mask]

        # optional label smoothing
        gt_target *= 1 - self.label_smoothing
        gt_target += self.label_smoothing / (self.num_classes + 1)

        cls_loss = self.cls_loss(cls_pred, gt_target, reduction="sum")
        cls_loss /= loss_normalizer

        # 2. regression using IoU/GIoU/DIOU loss (defined on positive samples)
        split_size = [reg.shape[-1] for reg in reg_pred]
        gt_reg = torch.stack(gt_reg).permute(0, 2, 1).split(split_size, dim=-1)  # [B,2,T]
        pred_segments = self.get_refined_proposals(points, reg_pred)[pos_mask]
        gt_segments = self.get_refined_proposals(points, gt_reg)[pos_mask]
        if num_pos == 0:
            reg_loss = pred_segments.sum() * 0
        else:
            # giou loss defined on positive samples
            reg_loss = self.reg_loss(pred_segments, gt_segments, reduction="sum")
            reg_loss /= loss_normalizer

        if self.loss_weight > 0:
            loss_weight = self.loss_weight
        else:
            loss_weight = cls_loss.detach() / max(reg_loss.item(), 0.01)

        return {"cls_loss": cls_loss, "reg_loss": reg_loss * loss_weight}

    @torch.no_grad()
    def prepare_targets(self, points, gt_segments, gt_labels):
        concat_points = torch.cat(points, dim=0)
        num_pts = concat_points.shape[0]
        gt_cls, gt_reg = [], []

        for gt_segment, gt_label in zip(gt_segments, gt_labels):
            num_gts = gt_segment.shape[0]

            # corner case where current sample does not have actions
            if num_gts == 0:
                gt_cls.append(gt_segment.new_full((num_pts, self.num_classes), 0))
                gt_reg.append(gt_segment.new_zeros((num_pts, 2)))
                continue

            # compute the lengths of all segments -> F T x N
            lens = gt_segment[:, 1] - gt_segment[:, 0]
            lens = lens[None, :].repeat(num_pts, 1)

            # compute the distance of every point to each segment boundary
            # auto broadcasting for all reg target-> F T x N x2
            gt_segs = gt_segment[None].expand(num_pts, num_gts, 2)
            left = concat_points[:, 0, None] - gt_segs[:, :, 0]
            right = gt_segs[:, :, 1] - concat_points[:, 0, None]
            reg_targets = torch.stack((left, right), dim=-1)

            if self.center_sample == "radius":
                # center of all segments F T x N
                center_pts = 0.5 * (gt_segs[:, :, 0] + gt_segs[:, :, 1])
                # center sampling based on stride radius
                # compute the new boundaries:
                # concat_points[:, 3] stores the stride
                t_mins = center_pts - concat_points[:, 3, None] * self.center_sample_radius
                t_maxs = center_pts + concat_points[:, 3, None] * self.center_sample_radius
                # prevent t_mins / maxs from over-running the action boundary
                # left: torch.maximum(t_mins, gt_segs[:, :, 0])
                # right: torch.minimum(t_maxs, gt_segs[:, :, 1])
                # F T x N (distance to the new boundary)
                cb_dist_left = concat_points[:, 0, None] - torch.maximum(t_mins, gt_segs[:, :, 0])
                cb_dist_right = torch.minimum(t_maxs, gt_segs[:, :, 1]) - concat_points[:, 0, None]
                # F T x N x 2
                center_seg = torch.stack((cb_dist_left, cb_dist_right), -1)
                # F T x N
                inside_gt_seg_mask = center_seg.min(-1)[0] > 0
            else:
                # inside an gt action
                inside_gt_seg_mask = reg_targets.min(-1)[0] > 0

            # limit the regression range for each location
            max_regress_distance = reg_targets.max(-1)[0]
            # F T x N
            inside_regress_range = torch.logical_and(
                (max_regress_distance >= concat_points[:, 1, None]), (max_regress_distance <= concat_points[:, 2, None])
            )

            # if there are still more than one actions for one moment
            # pick the one with the shortest duration (easiest to regress)
            lens.masked_fill_(inside_gt_seg_mask == 0, float("inf"))
            lens.masked_fill_(inside_regress_range == 0, float("inf"))
            # F T x N -> F T
            min_len, min_len_inds = lens.min(dim=1)

            # corner case: multiple actions with very similar durations (e.g., THUMOS14)
            if self.filter_similar_gt:
                min_len_mask = torch.logical_and((lens <= (min_len[:, None] + 1e-3)), (lens < float("inf")))
            else:
                min_len_mask = lens < float("inf")
            min_len_mask = min_len_mask.to(reg_targets.dtype)

            # cls_targets: F T x C; reg_targets F T x 2
            gt_label_one_hot = F.one_hot(gt_label.long(), self.num_classes).to(reg_targets.dtype)
            cls_targets = min_len_mask @ gt_label_one_hot
            # to prevent multiple GT actions with the same label and boundaries
            cls_targets.clamp_(min=0.0, max=1.0)
            # OK to use min_len_inds
            reg_targets = reg_targets[range(num_pts), min_len_inds]
            # normalization based on stride
            reg_targets /= concat_points[:, 3, None]

            gt_cls.append(cls_targets)
            gt_reg.append(reg_targets)
        return gt_cls, gt_reg


@register_head("RiskHead")
class RiskHead(nn.Module):
    def __init__(
        self,
        num_classes,
        in_channels,
        feat_channels,
        num_convs=3,
        prior_generator=None,
        loss=None,
        loss_normalizer=100,
        loss_normalizer_momentum=0.9,
        center_sample="radius",
        center_sample_radius=1.5,
        label_smoothing=0,
        cls_prior_prob=0.01,
        loss_weight=1.0,
        filter_similar_gt=True,
        norm_cfg=dict(type="LN"),
        act_cfg=dict(type="relu"),
    ):
        super(RiskHead, self).__init__()

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.num_convs = num_convs
        self.cls_prior_prob = cls_prior_prob
        self.label_smoothing = label_smoothing
        self.filter_similar_gt = filter_similar_gt

        self.loss_weight = loss_weight
        self.center_sample = center_sample
        self.center_sample_radius = center_sample_radius
        self.loss_normalizer_momentum = loss_normalizer_momentum
        self.register_buffer("loss_normalizer", torch.tensor(loss_normalizer))  # save in the state_dict

        # point generator
        self.prior_generator = build_generator(prior_generator)
        
        # norm and activation
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg

        self._init_layers()

        self.cls_loss = build_loss(loss["cls_loss"])
        self.reg_loss = build_loss(loss["reg_loss"])
        self.risk_loss = build_loss(loss["risk_loss"])

    def _init_layers(self):
        """Initialize layers of the head."""
        self._init_cls_convs()
        self._init_reg_convs()
        self._init_risk_convs()
        self._init_heads()

    def _init_cls_convs(self):
        """Initialize classification conv layers of the head."""
        self.cls_convs = nn.ModuleList([])
        for i in range(self.num_convs):
            self.cls_convs.append(
                ConvModule(
                    self.in_channels if i == 0 else self.feat_channels,
                    self.feat_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                )
            )

    def _init_reg_convs(self):
        """Initialize bbox regression conv layers of the head."""
        self.reg_convs = nn.ModuleList([])
        for i in range(self.num_convs):
            self.reg_convs.append(
                ConvModule(
                    self.in_channels if i == 0 else self.feat_channels,
                    self.feat_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                )
            )
            
    def _init_risk_convs(self):
        self.risk_convs = nn.ModuleList([])
        for i in range(self.num_convs):
            self.risk_convs.append(
                ConvModule(
                    self.in_channels if i == 0 else self.feat_channels,
                    self.feat_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                )
            )

    def _init_heads(self):
        """Initialize predictor layers of the head."""
        self.cls_head = nn.Conv1d(self.feat_channels, self.num_classes, kernel_size=3, padding=1)
        self.reg_head = nn.Conv1d(self.feat_channels, 2, kernel_size=3, padding=1)
        self.risk_head = nn.Conv1d(self.feat_channels, 1, kernel_size=3, padding=1)
        self.scale = nn.ModuleList([Scale() for _ in range(len(self.prior_generator.strides))])

        # use prior in model initialization to improve stability
        # this will overwrite other weight init
        if self.cls_prior_prob > 0:
            bias_value = -(math.log((1 - self.cls_prior_prob) / self.cls_prior_prob))
            nn.init.constant_(self.cls_head.bias, bias_value)
            
    
    def get_gt_risk(self, gt_segments, gt_labels, mask_list):
        # gt_segments: List, len=B, (N,2) # -2<=val<=2302
        # gt_labels: List, len=B, (N,)  #idx (0:up, 1:verification, 2:put grounding rod, 3: down, 4:take grounding rod)
        # mask_list: List, len=L, [(B, 2304), (B, 1152), (B, 576), (B, 288), (B, 144), (B, 72)] <-size
        gt_risk = []
        
        # 对每个batch单独处理
        for b in range(len(gt_segments)):
            # 获取当前batch的动作并排序
            segments = gt_segments[b]
            labels = gt_labels[b]
            
            # 过滤无效动作并排序
            valid_actions = []
            for seg, lbl in zip(segments, labels):
                start, end = seg[0].item(), seg[1].item()
                if start < end:  # 确保是有效的动作区间
                    valid_actions.append((start, end, lbl.item()))
            
            # 按照开始时间排序
            valid_actions.sort(key=lambda x: x[0])
            
            # 为每个分辨率级别生成风险图
            batch_risk_maps = []
            
            for level, mask in enumerate(mask_list):
                T = mask.shape[1]  # 当前级别的时间长度
                scale_factor = T / mask_list[0].shape[1]  # 相对于原始分辨率的缩放因子
                
                risk_map = torch.zeros(T, dtype=torch.float32)
                
                if len(valid_actions) == 0:
                    batch_risk_maps.append(risk_map.unsqueeze(0))
                    continue
                
                # 构建完整的时间线事件
                timeline = []
                
                # 处理第一个动作之前的时间段
                first_start = valid_actions[0][0]
                if first_start > 0:
                    # 根据第一个动作类型确定之前时间的风险值
                    first_label = valid_actions[0][2]
                    if first_label == 0:  # up之前风险为0
                        initial_risk = 0.0
                    elif first_label == 1:  # verification之前风险为0.8
                        initial_risk = 0.8
                    elif first_label in [2, 4]:  # put/take grounding rod之前风险为0.5
                        initial_risk = 0.5
                    elif first_label == 3:  # down之前风险为0.5
                        initial_risk = 0.5
                    else:
                        initial_risk = 0.0
                    
                    timeline.append(('gap', 0, first_start, initial_risk, initial_risk))
                
                # 处理动作和动作之间的间隙
                for i, (start, end, label) in enumerate(valid_actions):
                    # 添加当前动作
                    if label == 0:  # up: 0 -> 0.8
                        risk_start, risk_end = 0.0, 0.8
                    elif label == 1:  # verification: 0.8 -> 0.5
                        risk_start, risk_end = 0.8, 0.5
                    elif label == 2:  # put grounding rod: 0.5 -> 0.5
                        risk_start, risk_end = 0.5, 0.5
                    elif label == 3:  # down: 0.5 -> 0
                        risk_start, risk_end = 0.5, 0.0
                    elif label == 4:  # take grounding rod: 0.5 -> 0.5
                        risk_start, risk_end = 0.5, 0.5
                    else:
                        risk_start, risk_end = 0.0, 0.0
                    
                    timeline.append(('action', start, end, risk_start, risk_end))
                    
                    # 处理到下一个动作的间隙
                    if i < len(valid_actions) - 1:
                        next_start = valid_actions[i+1][0]
                        if end < next_start:
                            # 确定间隙的风险值
                            current_label = label
                            next_label = valid_actions[i+1][2]
                            
                            # 根据动作序列确定间隙风险值
                            if current_label == 0 and next_label == 1:  # up -> verification
                                gap_risk = 0.8
                            elif current_label == 1 and next_label == 2:  # verification -> put grounding rod
                                gap_risk = 0.5
                            elif current_label == 2 and next_label == 4:  # put grounding rod -> take grounding rod
                                gap_risk = 0.5
                            elif current_label == 4 and next_label == 3:  # take grounding rod -> down
                                gap_risk = 0.5
                            else:
                                # 默认使用当前动作结束时的风险值
                                gap_risk = risk_end
                            
                            timeline.append(('gap', end, next_start, gap_risk, gap_risk))
                
                # 处理最后一个动作之后的时间段
                last_end = valid_actions[-1][1]
                total_length = mask_list[0].shape[1]
                if last_end < total_length:
                    last_label = valid_actions[-1][2]
                    if last_label == 0:
                        final_risk = 0.8
                    elif last_label == 1:
                        final_risk = 0.5
                    elif last_label in [2, 4]:
                        final_risk = 0.5
                    elif last_label == 3:
                        final_risk = 0.0
                    else:
                        final_risk = 0.0
                    
                    timeline.append(('gap', last_end, total_length, final_risk, final_risk))
                
                # 填充风险值
                for event_type, start, end, risk_start, risk_end in timeline:
                    scaled_start = int(start * scale_factor)
                    scaled_end = int(end * scale_factor)
                    
                    # 确保索引在有效范围内
                    scaled_start = max(0, min(scaled_start, T))
                    scaled_end = max(0, min(scaled_end, T))
                    
                    if scaled_start < scaled_end:
                        if event_type == 'action':
                            # 动作区间使用线性插值
                            risk_values = torch.linspace(risk_start, risk_end, scaled_end - scaled_start)
                        else:
                            # 间隙区间使用恒定值
                            risk_values = torch.full((scaled_end - scaled_start,), risk_start)
                        
                        risk_map[scaled_start:scaled_end] = risk_values
                
                batch_risk_maps.append(risk_map.unsqueeze(0))
            
            # 将当前batch的风险图添加到结果中
            if len(gt_risk) == 0:
                # 第一次循环，初始化gt_risk
                for level in range(len(mask_list)):
                    gt_risk.append(batch_risk_maps[level])
            else:
                # 后续循环，拼接每个级别的风险图
                for level in range(len(mask_list)):
                    gt_risk[level] = torch.cat([gt_risk[level], batch_risk_maps[level]], dim=0)
        
        # import pdb
        # pdb.set_trace()
        
        return gt_risk

    def forward_train(self, feat_list, mask_list, gt_segments, gt_labels, **kwargs):
        cls_pred = []
        reg_pred = []
        risk_pred = []
        gt_risk = self.get_gt_risk(gt_segments, gt_labels, mask_list) # L (B, T)

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat = feat
            reg_feat = feat
            risk_feat = feat

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask) # (B,C,T), (B,T)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)
                risk_feat, mask = self.risk_convs[i](risk_feat, mask)
                

            cls_pred.append(self.cls_head(cls_feat)) # L (B,Ncls,T)
            reg_pred.append(F.relu(self.scale[l](self.reg_head(reg_feat)))) # L (B,2,T)
            risk_pred.append(F.sigmoid(self.risk_head(risk_feat))) # L (B,1,T)

        points = self.prior_generator(feat_list)

        losses = self.losses(cls_pred, reg_pred, risk_pred, mask_list, points, gt_segments, gt_labels, gt_risk)
        return losses

    def forward_test(self, feat_list, mask_list, **kwargs):
        cls_pred = []
        reg_pred = []
        risk_pred = []

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat = feat
            reg_feat = feat
            risk_feat = feat

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)
                risk_feat, mask = self.risk_convs[i](risk_feat, mask)

            cls_pred.append(self.cls_head(cls_feat))
            reg_pred.append(F.relu(self.scale[l](self.reg_head(reg_feat))))
            risk_pred.append(F.sigmoid(self.risk_head(risk_feat))) # L (B,1,T)

        points = self.prior_generator(feat_list)
        
        _risk_pred = risk_pred[0].squeeze(1) # (B, sumT)
        risk_pred = []
        for b, _r in enumerate(_risk_pred):
            true_len = mask_list[b][0].sum()
            risk_pred.append(_r[:true_len].detach().cpu().numpy().tolist())
        # get refined proposals and scores
        proposals, scores = self.get_valid_proposals_scores(points, reg_pred, cls_pred, mask_list)  # list [T,2]
        return proposals, scores, risk_pred

    def get_refined_proposals(self, points, reg_pred):
        points = torch.cat(points, dim=0)  # [T,4]
        reg_pred = torch.cat(reg_pred, dim=-1).permute(0, 2, 1)  # [B,T,2]

        start = points[:, 0][None] - reg_pred[:, :, 0] * points[:, 3][None]
        end = points[:, 0][None] + reg_pred[:, :, 1] * points[:, 3][None]
        proposals = torch.stack((start, end), dim=-1)  # [B,T,2]
        return proposals

    def get_valid_proposals_scores(self, points, reg_pred, cls_pred, mask_list):
        # apply regression to get refined proposals
        proposals = self.get_refined_proposals(points, reg_pred)  # [B,T,2]
        # proposal scores
        scores = torch.cat(cls_pred, dim=-1).permute(0, 2, 1).sigmoid()  # [B,T,num_classes]

        # mask out invalid, and return a list with batch size
        masks = torch.cat(mask_list, dim=1)  # [B,T]
        new_proposals, new_scores = [], []
        for proposal, score, mask in zip(proposals, scores, masks):
            new_proposals.append(proposal[mask])  # [T,2]
            new_scores.append(score[mask])  # [T,num_classes]
        return new_proposals, new_scores

    def losses(self, cls_pred, reg_pred, risk_pred, mask_list, points, gt_segments, gt_labels, gt_risk):
        gt_cls, gt_reg = self.prepare_targets(points, gt_segments, gt_labels)

        # positive mask
        gt_cls = torch.stack(gt_cls)
        valid_mask = torch.cat(mask_list, dim=1)
        pos_mask = torch.logical_and((gt_cls.sum(-1) > 0), valid_mask)
        num_pos = pos_mask.sum().item()

        # maintain an EMA of foreground to stabilize the loss normalizer
        # useful for small mini-batch training
        if self.training:
            self.loss_normalizer = self.loss_normalizer_momentum * self.loss_normalizer + (
                1 - self.loss_normalizer_momentum
            ) * max(num_pos, 1)
            loss_normalizer = self.loss_normalizer
        else:
            loss_normalizer = max(num_pos, 1)

        # 1. classification loss
        cls_pred = [x.permute(0, 2, 1) for x in cls_pred]
        cls_pred = torch.cat(cls_pred, dim=1)[valid_mask]
        gt_target = gt_cls[valid_mask]

        # optional label smoothing
        gt_target *= 1 - self.label_smoothing
        gt_target += self.label_smoothing / (self.num_classes + 1)

        cls_loss = self.cls_loss(cls_pred, gt_target, reduction="sum")
        cls_loss /= loss_normalizer

        # 2. regression using IoU/GIoU/DIOU loss (defined on positive samples)
        split_size = [reg.shape[-1] for reg in reg_pred]
        gt_reg = torch.stack(gt_reg).permute(0, 2, 1).split(split_size, dim=-1)  # [B,2,T]
        pred_segments = self.get_refined_proposals(points, reg_pred)[pos_mask]
        gt_segments = self.get_refined_proposals(points, gt_reg)[pos_mask]
        if num_pos == 0:
            reg_loss = pred_segments.sum() * 0
        else:
            # giou loss defined on positive samples
            reg_loss = self.reg_loss(pred_segments, gt_segments, reduction="sum")
            reg_loss /= loss_normalizer

        if self.loss_weight > 0:
            loss_weight = self.loss_weight
        else:
            loss_weight = cls_loss.detach() / max(reg_loss.item(), 0.01)
            
        # risk loss
        # risk_pred L [B,T]
        # gt_risk L [B,T]
        # import pdb
        # pdb.set_trace()
        risk_pred = torch.cat(risk_pred, dim=-1).squeeze(1)[valid_mask] # [B, sumPOS]
        gt_risk = torch.cat(gt_risk, dim=-1).to(risk_pred.device)[valid_mask] # [B, sumPOS]   

        risk_loss = self.risk_loss(risk_pred, gt_risk, reduction="sum")
        risk_loss /= valid_mask.sum().item()

        return {"cls_loss": cls_loss, "reg_loss": reg_loss * loss_weight, "risk_loss": risk_loss*5 }

    @torch.no_grad()
    def prepare_targets(self, points, gt_segments, gt_labels):
        concat_points = torch.cat(points, dim=0)
        num_pts = concat_points.shape[0]
        gt_cls, gt_reg = [], []

        for gt_segment, gt_label in zip(gt_segments, gt_labels):
            num_gts = gt_segment.shape[0]

            # corner case where current sample does not have actions
            if num_gts == 0:
                gt_cls.append(gt_segment.new_full((num_pts, self.num_classes), 0))
                gt_reg.append(gt_segment.new_zeros((num_pts, 2)))
                continue

            # compute the lengths of all segments -> F T x N
            lens = gt_segment[:, 1] - gt_segment[:, 0]
            lens = lens[None, :].repeat(num_pts, 1)

            # compute the distance of every point to each segment boundary
            # auto broadcasting for all reg target-> F T x N x2
            gt_segs = gt_segment[None].expand(num_pts, num_gts, 2)
            left = concat_points[:, 0, None] - gt_segs[:, :, 0]
            right = gt_segs[:, :, 1] - concat_points[:, 0, None]
            reg_targets = torch.stack((left, right), dim=-1)

            if self.center_sample == "radius":
                # center of all segments F T x N
                center_pts = 0.5 * (gt_segs[:, :, 0] + gt_segs[:, :, 1])
                # center sampling based on stride radius
                # compute the new boundaries:
                # concat_points[:, 3] stores the stride
                t_mins = center_pts - concat_points[:, 3, None] * self.center_sample_radius
                t_maxs = center_pts + concat_points[:, 3, None] * self.center_sample_radius
                # prevent t_mins / maxs from over-running the action boundary
                # left: torch.maximum(t_mins, gt_segs[:, :, 0])
                # right: torch.minimum(t_maxs, gt_segs[:, :, 1])
                # F T x N (distance to the new boundary)
                cb_dist_left = concat_points[:, 0, None] - torch.maximum(t_mins, gt_segs[:, :, 0])
                cb_dist_right = torch.minimum(t_maxs, gt_segs[:, :, 1]) - concat_points[:, 0, None]
                # F T x N x 2
                center_seg = torch.stack((cb_dist_left, cb_dist_right), -1)
                # F T x N
                inside_gt_seg_mask = center_seg.min(-1)[0] > 0
            else:
                # inside an gt action
                inside_gt_seg_mask = reg_targets.min(-1)[0] > 0

            # limit the regression range for each location
            max_regress_distance = reg_targets.max(-1)[0]
            # F T x N
            inside_regress_range = torch.logical_and(
                (max_regress_distance >= concat_points[:, 1, None]), (max_regress_distance <= concat_points[:, 2, None])
            )

            # if there are still more than one actions for one moment
            # pick the one with the shortest duration (easiest to regress)
            lens.masked_fill_(inside_gt_seg_mask == 0, float("inf"))
            lens.masked_fill_(inside_regress_range == 0, float("inf"))
            # F T x N -> F T
            min_len, min_len_inds = lens.min(dim=1)

            # corner case: multiple actions with very similar durations (e.g., THUMOS14)
            if self.filter_similar_gt:
                min_len_mask = torch.logical_and((lens <= (min_len[:, None] + 1e-3)), (lens < float("inf")))
            else:
                min_len_mask = lens < float("inf")
            min_len_mask = min_len_mask.to(reg_targets.dtype)

            # cls_targets: F T x C; reg_targets F T x 2
            gt_label_one_hot = F.one_hot(gt_label.long(), self.num_classes).to(reg_targets.dtype)
            cls_targets = min_len_mask @ gt_label_one_hot
            # to prevent multiple GT actions with the same label and boundaries
            cls_targets.clamp_(min=0.0, max=1.0)
            # OK to use min_len_inds
            reg_targets = reg_targets[range(num_pts), min_len_inds]
            # normalization based on stride
            reg_targets /= concat_points[:, 3, None]

            gt_cls.append(cls_targets)
            gt_reg.append(reg_targets)
        return gt_cls, gt_reg


@register_head("ClsBasedLocHead")
class ClsBasedLocHead(nn.Module):
    def __init__(
        self,
        num_classes,
        in_channels,
        feat_channels,
        num_convs=3,
        prior_generator=None,
        loss=None,
        loss_normalizer=100,
        loss_normalizer_momentum=0.9,
        center_sample="radius",
        center_sample_radius=1.5,
        label_smoothing=0,
        cls_prior_prob=0.01,
        loss_weight=1.0,
        filter_similar_gt=True,
        norm_cfg=dict(type="LN"),
        act_cfg=dict(type="relu"),
        num_loc_intervals=100,
        temporal_temperature=1.5,
    ):
        super(ClsBasedLocHead, self).__init__()

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.num_convs = num_convs
        self.cls_prior_prob = cls_prior_prob
        self.label_smoothing = label_smoothing
        self.filter_similar_gt = filter_similar_gt

        self.loss_weight = loss_weight
        self.center_sample = center_sample
        self.center_sample_radius = center_sample_radius
        self.loss_normalizer_momentum = loss_normalizer_momentum
        self.register_buffer("loss_normalizer", torch.tensor(loss_normalizer))  # save in the state_dict

        # point generator
        self.prior_generator = build_generator(prior_generator)
        
        # norm and activation
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        
        # keypoint parameters
        self.num_loc_intervals = num_loc_intervals
        self.temporal_temperature = temporal_temperature

        self._init_layers()

        self.cls_loss = build_loss(loss["cls_loss"])

    def _init_layers(self):
        """Initialize layers of the head."""
        self._init_cls_convs()
        self._init_reg_convs()
        self._init_heads()

    def _init_cls_convs(self):
        """Initialize classification conv layers of the head."""
        self.cls_convs = nn.ModuleList([])
        for i in range(self.num_convs):
            self.cls_convs.append(
                ConvModule(
                    self.in_channels if i == 0 else self.feat_channels,
                    self.feat_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                )
            )

    def _init_reg_convs(self):
        """Initialize bbox regression conv layers of the head."""
        self.reg_convs = nn.ModuleList([])
        for i in range(self.num_convs):
            self.reg_convs.append(
                ConvModule(
                    self.in_channels if i == 0 else self.feat_channels,
                    self.feat_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                )
            )

    def _init_heads(self):
        """Initialize predictor layers of the head."""
        self.cls_head = nn.Conv1d(self.feat_channels, self.num_classes, kernel_size=3, padding=1)
        
        # Modify the regression head to output K classes (start and end) with K/2 intervals each
        K = self.num_loc_intervals
        self.reg_head = nn.Conv1d(self.feat_channels, K, kernel_size=3, padding=1)  # K is the number of intervals
        # self.scale = nn.ModuleList([Scale() for _ in range(len(self.prior_generator.strides))])

        # use prior in model initialization to improve stability
        # this will overwrite other weight init
        if self.cls_prior_prob > 0:
            bias_value = -(math.log((1 - self.cls_prior_prob) / self.cls_prior_prob))
            nn.init.constant_(self.cls_head.bias, bias_value)
            nn.init.constant_(self.reg_head.bias, bias_value)

    def forward_train(self, feat_list, mask_list, gt_segments, gt_labels, **kwargs):
        cls_pred = []
        reg_pred = []

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat = feat
            reg_feat = feat

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)

            cls_pred.append(self.cls_head(cls_feat))
            # reg_pred.append(F.relu(self.scale[l](self.reg_head(reg_feat))))
            reg_pred.append(self.reg_head(reg_feat))
            # reg_pred.append(self.scale[l](self.reg_head(reg_feat)))

        points = self.prior_generator(feat_list)

        losses = self.losses(cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels)
        return losses

    def forward_test(self, feat_list, mask_list, **kwargs):
        cls_pred = []
        reg_pred = []

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat = feat
            reg_feat = feat

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)

            cls_pred.append(self.cls_head(cls_feat))
            # reg_pred.append(F.relu(self.scale[l](self.reg_head(reg_feat))))
            reg_pred.append(self.reg_head(reg_feat))
            # reg_pred.append(self.scale[l](self.reg_head(reg_feat)))

        points = self.prior_generator(feat_list)

        # get refined proposals and scores
        proposals, scores = self.get_valid_proposals_scores(points, reg_pred, cls_pred, mask_list)  # list [T,2]
        return proposals, scores

    def get_refined_proposals(self, points, reg_pred):
        points = torch.cat(points, dim=0)  # [T,4]
        reg_pred = torch.cat(reg_pred, dim=-1).permute(0, 2, 1)  # [B, T, K]
        
        # get K
        K = self.num_loc_intervals
        half_K = K // 2

        # Split the reg_pred into start and end probabilities
        start_probs = reg_pred[:, :, :half_K]  # [B, T, K//2]
        end_probs = reg_pred[:, :, half_K:]  # [B, T, K//2]

        # Get the most probable interval for each start and end
        start_interval = start_probs.argmax(dim=-1)  # [B, T] 0~K-1
        end_interval = end_probs.argmax(dim=-1)  # [B, T]

        # Calculate the actual time points based on the intervals
        interval_length = 4.0 / (K//2)
        start = points[:, 0][None] + (start_interval + 0.5 - half_K) * interval_length * points[:, 3][None]  # [B, T]
        end = points[:, 0][None] + (end_interval + 0.5) * interval_length * points[:, 3][None]  # [B, T]

        proposals = torch.stack((start, end), dim=-1)  # [B, T, 2]
        return proposals

    def get_valid_proposals_scores(self, points, reg_pred, cls_pred, mask_list):
        # apply regression to get refined proposals
        proposals = self.get_refined_proposals(points, reg_pred)  # [B,T,2]
        # proposal scores
        scores = torch.cat(cls_pred, dim=-1).permute(0, 2, 1).sigmoid()  # [B,T,num_classes]

        # mask out invalid, and return a list with batch size
        masks = torch.cat(mask_list, dim=1)  # [B,T]
        new_proposals, new_scores = [], []
        for proposal, score, mask in zip(proposals, scores, masks):
            new_proposals.append(proposal[mask])  # [T,2]
            new_scores.append(score[mask])  # [T,num_classes]
        return new_proposals, new_scores

    def losses(self, cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels):
        gt_cls, gt_reg_start, gt_reg_end = self.prepare_targets(points, gt_segments, gt_labels)

        # positive mask
        gt_cls = torch.stack(gt_cls)
        valid_mask = torch.cat(mask_list, dim=1)
        pos_mask = torch.logical_and((gt_cls.sum(-1) > 0), valid_mask)
        num_pos = pos_mask.sum().item()

        # maintain an EMA of foreground to stabilize the loss normalizer
        # useful for small mini-batch training
        if self.training:
            self.loss_normalizer = self.loss_normalizer_momentum * self.loss_normalizer + (
                1 - self.loss_normalizer_momentum
            ) * max(num_pos, 1)
            loss_normalizer = self.loss_normalizer
        else:
            loss_normalizer = max(num_pos, 1)

        # 1. classification loss
        cls_pred = [x.permute(0, 2, 1) for x in cls_pred]
        cls_pred = torch.cat(cls_pred, dim=1)[valid_mask]
        gt_target = gt_cls[valid_mask]

        # optional label smoothing
        gt_target *= 1 - self.label_smoothing
        gt_target += self.label_smoothing / (self.num_classes + 1)

        cls_loss = self.cls_loss(cls_pred, gt_target, reduction="sum")
        cls_loss /= loss_normalizer

        # 2. regression using cross-entropy loss (modified)
        """description:
            reg_pred (list): list(L) of Size([B, K, T_i])
            gt_reg_start (list): list(B) of Size([SumT, K/2]), probability distribution
            gt_reg_end (list): list(B) of Size([SumT, K/2]), probability distribution
            pos_mask (Tensor): Size([B, SumT])
        """
        K = self.num_loc_intervals
        half_K = K // 2
        concat_reg_pred = torch.cat(reg_pred, dim=-1).permute(0, 2, 1) # [B, SumT, K]
        pred_start_logits = concat_reg_pred[:, :, :half_K][pos_mask]  # [num_pos, K/2]
        pred_end_logits = concat_reg_pred[:, :, half_K:][pos_mask]  # [num_pos, K/2]
        gt_start_probs = torch.stack(gt_reg_start)[pos_mask]  # [num_pos, K/2]
        gt_end_probs = torch.stack(gt_reg_end)[pos_mask]  # [num_pos, K/2]

        if num_pos == 0:
            reg_loss = 0.
        else:
            start_loss = self.cls_loss(pred_start_logits, gt_start_probs, reduction="sum")
            end_loss = self.cls_loss(pred_end_logits, gt_end_probs, reduction="sum")
            reg_loss = (start_loss + end_loss) / loss_normalizer

        if self.loss_weight > 0:
            loss_weight = self.loss_weight
        else:
            loss_weight = cls_loss.detach() / max(reg_loss.item(), 0.01)

        return {"cls_loss": cls_loss, "reg_loss": reg_loss * loss_weight}

    @torch.no_grad()
    def prepare_targets(self, points, gt_segments, gt_labels):
        """_summary_

        Args:
            points (list): list(L) of Tensor(T_i, 4), 4: {t, len_min, len_max, stride}
            gt_segments (list): list(bsz) of Tensor(num_gts, 2)
            gt_labels (list): list(bsz) of Tensor(num_gts)

        Returns:
            gt_cls (list): list(bsz) of Tensor(sum_T, num_cls)
            gt_reg_start (list): list(bsz) of Tensor(sum_T, K/2), probability distribution
            gt_reg_end (list): list(bsz) of Tensor(sum_T, K/2), probability distribution
        """
        concat_points = torch.cat(points, dim=0)
        num_pts = concat_points.shape[0]
        gt_cls, gt_reg_start, gt_reg_end = [], [], []
        K = self.num_loc_intervals

        for gt_segment, gt_label in zip(gt_segments, gt_labels):
            num_gts = gt_segment.shape[0]

            # corner case where current sample does not have actions
            if num_gts == 0:
                gt_cls.append(gt_segment.new_full((num_pts, self.num_classes), 0))
                gt_reg_start.append(gt_segment.new_zeros((num_pts, ), dtype=torch.long))
                gt_reg_end.append(gt_segment.new_zeros((num_pts, ), dtype=torch.long))
                continue

            # compute the lengths of all segments -> F T x N
            lens = gt_segment[:, 1] - gt_segment[:, 0]
            lens = lens[None, :].repeat(num_pts, 1)

            # compute the distance of every point to each segment boundary
            # auto broadcasting for all reg target-> F T x N x2
            gt_segs = gt_segment[None].expand(num_pts, num_gts, 2)
            left = concat_points[:, 0, None] - gt_segs[:, :, 0]
            right = gt_segs[:, :, 1] - concat_points[:, 0, None]
            reg_targets = torch.stack((left, right), dim=-1)

            if self.center_sample == "radius":
                # center of all segments F T x N
                center_pts = 0.5 * (gt_segs[:, :, 0] + gt_segs[:, :, 1])
                # center sampling based on stride radius
                # compute the new boundaries:
                # concat_points[:, 3] stores the stride
                t_mins = center_pts - concat_points[:, 3, None] * self.center_sample_radius
                t_maxs = center_pts + concat_points[:, 3, None] * self.center_sample_radius
                # prevent t_mins / maxs from over-running the action boundary
                # left: torch.maximum(t_mins, gt_segs[:, :, 0])
                # right: torch.minimum(t_maxs, gt_segs[:, :, 1])
                # F T x N (distance to the new boundary)
                cb_dist_left = concat_points[:, 0, None] - torch.maximum(t_mins, gt_segs[:, :, 0])
                cb_dist_right = torch.minimum(t_maxs, gt_segs[:, :, 1]) - concat_points[:, 0, None]
                # F T x N x 2
                center_seg = torch.stack((cb_dist_left, cb_dist_right), -1)
                # F T x N
                inside_gt_seg_mask = center_seg.min(-1)[0] > 0
            else:
                # inside an gt action
                inside_gt_seg_mask = reg_targets.min(-1)[0] > 0

            # limit the regression range for each location
            max_regress_distance = reg_targets.max(-1)[0]
            # F T x N
            inside_regress_range = torch.logical_and(
                (max_regress_distance >= concat_points[:, 1, None]), (max_regress_distance <= concat_points[:, 2, None])
            )

            # if there are still more than one actions for one moment
            # pick the one with the shortest duration (easiest to regress)
            lens.masked_fill_(inside_gt_seg_mask == 0, float("inf"))
            lens.masked_fill_(inside_regress_range == 0, float("inf"))
            # F T x N -> F T
            min_len, min_len_inds = lens.min(dim=1)

            # corner case: multiple actions with very similar durations (e.g., THUMOS14)
            if self.filter_similar_gt:
                min_len_mask = torch.logical_and((lens <= (min_len[:, None] + 1e-3)), (lens < float("inf")))
            else:
                min_len_mask = lens < float("inf")
            min_len_mask = min_len_mask.to(reg_targets.dtype)

            # cls_targets: F T x C; reg_targets F T x 2
            gt_label_one_hot = F.one_hot(gt_label.long(), self.num_classes).to(reg_targets.dtype)
            cls_targets = min_len_mask @ gt_label_one_hot
            # to prevent multiple GT actions with the same label and boundaries
            cls_targets.clamp_(min=0.0, max=1.0)
            # OK to use min_len_inds
            reg_targets = reg_targets[range(num_pts), min_len_inds]
            # normalization based on stride
            reg_targets /= concat_points[:, 3, None] # 标准化单位，已经除以stride

            # Convert reg_targets to classification targets (start and end indices)
            _start_indices = (K//2-1 - reg_targets[:, 0] / (4.0 / (K//2))).floor().long() # SumT
            _end_indices = (reg_targets[:, 1] / (4.0 / (K//2))).floor().long() # SumT
            
            indices_template = torch.arange(K//2).long().to(reg_targets.device) # K/2
            expand_start_indices = _start_indices[:, None].repeat(1, K//2) # SumT x K/2
            expand_end_indices = _end_indices[:, None].repeat(1, K//2) # SumT x K/2
            
            start_distance = (indices_template[None] - expand_start_indices).float() # SumT x K/2
            end_distance = (indices_template[None] - expand_end_indices).float() # SumT x K/2
            
            temperature = self.temporal_temperature
            
            start_exp_decay_probs = F.softmax(-start_distance.abs() / temperature, dim=-1) # SumT x K/2
            end_exp_decay_probs = F.softmax(-end_distance.abs() / temperature, dim=-1) # SumT x K/2

            gt_reg_start.append(start_exp_decay_probs)
            gt_reg_end.append(end_exp_decay_probs)
            gt_cls.append(cls_targets)
            
            # pos_mask = cls_targets.sum(-1) > 0
            # import pdb
            # pdb.set_trace()
            # quit()

        return gt_cls, gt_reg_start, gt_reg_end



@register_head("ThreshLocHead")
class ThreshLocHead(ClsBasedLocHead):
    def __init__(
        self,
        num_classes,
        in_channels,
        feat_channels,
        num_convs=3,
        prior_generator=None,
        loss=None,
        loss_normalizer=100,
        loss_normalizer_momentum=0.9,
        center_sample="radius",
        center_sample_radius=1.5,
        label_smoothing=0,
        cls_prior_prob=0.01,
        loss_weight=1.0,
        filter_similar_gt=True,
        norm_cfg=dict(type="LN"),
        act_cfg=dict(type="relu"),
        num_loc_intervals=100,
        scale=4.0,
    ):
        super(ClsBasedLocHead, self).__init__()

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.num_convs = num_convs
        self.cls_prior_prob = cls_prior_prob
        self.label_smoothing = label_smoothing
        self.filter_similar_gt = filter_similar_gt

        self.loss_weight = loss_weight
        self.center_sample = center_sample
        self.center_sample_radius = center_sample_radius
        self.loss_normalizer_momentum = loss_normalizer_momentum
        self.register_buffer("loss_normalizer", torch.tensor(loss_normalizer))  # save in the state_dict

        # point generator
        self.prior_generator = build_generator(prior_generator)
        
        # norm and activation
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        
        # keypoint parameters
        self.num_loc_intervals = num_loc_intervals
        self.scale = scale
        
        self._init_layers()

        self.cls_loss = build_loss(loss["cls_loss"])
        self.reg_loss = build_loss(loss["reg_loss"])
        
    def _init_heads(self):
        """Initialize predictor layers of the head."""
        self.cls_head = nn.Conv1d(self.feat_channels, self.num_classes, kernel_size=3, padding=1)
        
        # Modify the regression head to output K classes (start and end) with K/2 intervals each
        K = self.num_loc_intervals
        self.reg_head = nn.Conv1d(self.feat_channels, K, kernel_size=3, padding=1)  # K is the number of intervals
        # self.scale = nn.ModuleList([Scale() for _ in range(len(self.prior_generator.strides))])

        # use prior in model initialization to improve stability
        # this will overwrite other weight init
        if self.cls_prior_prob > 0:
            bias_value = -(math.log((1 - self.cls_prior_prob) / self.cls_prior_prob))
            nn.init.constant_(self.cls_head.bias, bias_value)
            nn.init.constant_(self.reg_head.bias, bias_value)

    def get_refined_proposals(self, points, reg_pred):
        points = torch.cat(points, dim=0)  # [T,4]
        reg_pred = torch.cat(reg_pred, dim=-1).permute(0, 2, 1)  # [B, SumT, K]
        
        # get K
        K = self.num_loc_intervals
        half_K = K // 2

        # Split the reg_pred into start and end probabilities        
        start_probs = F.sigmoid(reg_pred[:, :, :half_K]) # [B, SumT, K/2]
        end_probs = F.sigmoid(reg_pred[:, :, half_K:])

        # Get the most probable interval for each start and end
        start_interval = torch.sum((start_probs >= 0.50), dim=-1) # [B, SumT]
        end_interval = torch.sum((end_probs >= 0.50), dim=-1) # [B, SumT]

        # Calculate the actual time points based on the intervals
        interval_length = self.scale / (K//2)
        start = points[:, 0][None] + (start_interval - half_K) * interval_length * points[:, 3][None]  # [B, T]
        end = points[:, 0][None] + (end_interval) * interval_length * points[:, 3][None]  # [B, T]

        proposals = torch.stack((start, end), dim=-1)  # [B, T, 2]
        return proposals


    def losses(self, cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels):
        gt_cls, gt_reg_start, gt_reg_end, gt_reg = self.prepare_targets(points, gt_segments, gt_labels)

        # positive mask
        gt_cls = torch.stack(gt_cls)
        valid_mask = torch.cat(mask_list, dim=1)
        pos_mask = torch.logical_and((gt_cls.sum(-1) > 0), valid_mask)
        num_pos = pos_mask.sum().item()

        # maintain an EMA of foreground to stabilize the loss normalizer
        # useful for small mini-batch training
        if self.training:
            self.loss_normalizer = self.loss_normalizer_momentum * self.loss_normalizer + (
                1 - self.loss_normalizer_momentum
            ) * max(num_pos, 1)
            loss_normalizer = self.loss_normalizer
        else:
            loss_normalizer = max(num_pos, 1)

        # 1. classification loss
        cls_pred = [x.permute(0, 2, 1) for x in cls_pred]
        cls_pred = torch.cat(cls_pred, dim=1)[valid_mask]
        gt_target = gt_cls[valid_mask]

        # optional label smoothing
        gt_target *= 1 - self.label_smoothing
        gt_target += self.label_smoothing / (self.num_classes + 1)

        cls_loss = self.cls_loss(cls_pred, gt_target, reduction="sum")
        cls_loss /= loss_normalizer

        # 2. regression using cross-entropy loss (modified)
        """description:
            reg_pred (list): list(L) of Size([B, K*2, T_i])
            gt_reg_start (list): list(B) of Size([SumT, K/2]), probability distribution
            gt_reg_end (list): list(B) of Size([SumT, K/2]), probability distribution
            gt_reg (list): list(B) of Size([SumT, 2]), value in [-inf, 4]
            pos_mask (Tensor): Size([B, SumT])
        """
        K = self.num_loc_intervals
        half_K = K // 2
        concat_reg_pred = torch.cat(reg_pred, dim=-1).permute(0, 2, 1) # [B, SumT, K]

        pred_start_logits = concat_reg_pred[:, :, :half_K][pos_mask]  # [num_pos, K/2]
        pred_end_logits = concat_reg_pred[:, :, half_K:][pos_mask]  # [num_pos, K/2]
        gt_start_idx = torch.stack(gt_reg_start)[pos_mask]  # [num_pos, K/2]
        gt_end_idx = torch.stack(gt_reg_end)[pos_mask]  # [num_pos, K/2]
        
        if num_pos == 0:
            reg_loss = 0.
        else:
            # reg loss, classification part
            template = torch.arange(K//2).long().to(pred_start_logits.device) # [K/2]
            template_start_a = gt_start_idx >= template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            template_start_b = gt_start_idx < template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            template_start = torch.stack((template_start_a, template_start_b), dim=-1)  # [num_pos, K/2, 2]
            template_end_a = gt_end_idx >= template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            template_end_b = gt_end_idx < template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            template_end = torch.stack((template_end_a, template_end_b), dim=-1)  # [num_pos, K/2, 2]
            
            start_a = torch.log(F.sigmoid(pred_start_logits).clamp(min=1e-9)) # [num_pos, K/2]
            start_b = torch.log((1 - F.sigmoid(pred_start_logits)).clamp(min=1e-9))
            start_log_probs = torch.stack((start_a, start_b), dim=-1)  # [num_pos, K/2, 2]
            end_a = torch.log(F.sigmoid(pred_end_logits).clamp(min=1e-9))
            end_b = torch.log((1 - F.sigmoid(pred_end_logits)).clamp(min=1e-9))
            end_log_probs = torch.stack((end_a, end_b), dim=-1)  # [num_pos, K/2, 2]
            
            start_loss = - torch.mean(template_start * start_log_probs)
            end_loss = - torch.mean(template_end * end_log_probs)
            
            reg_loss = (start_loss + end_loss) / 2.0

        if self.loss_weight > 0:
            loss_weight = self.loss_weight
        else:
            loss_weight = cls_loss.detach() / max(reg_loss.item(), 0.01)

        return {"cls_loss": cls_loss, "reg_loss": reg_loss * loss_weight}

    @torch.no_grad()
    def prepare_targets(self, points, gt_segments, gt_labels):
        """_summary_

        Args:
            points (list): list(L) of Tensor(T_i, 4), 4: {t, len_min, len_max, stride}
            gt_segments (list): list(bsz) of Tensor(num_gts, 2)
            gt_labels (list): list(bsz) of Tensor(num_gts)

        Returns:
            gt_cls (list): list(bsz) of Tensor(sum_T, num_cls)
            gt_reg_start (list): list(bsz) of Tensor(sum_T, K/2), probability distribution
            gt_reg_end (list): list(bsz) of Tensor(sum_T, K/2), probability distribution
            gt_reg (list): list(bsz) of Tensor(sum_T, 2), value in [0, 4]
        """
        concat_points = torch.cat(points, dim=0)
        num_pts = concat_points.shape[0]
        gt_cls, gt_reg_start, gt_reg_end, gt_reg = [], [], [], []
        K = self.num_loc_intervals

        for gt_segment, gt_label in zip(gt_segments, gt_labels):
            num_gts = gt_segment.shape[0]

            # corner case where current sample does not have actions
            if num_gts == 0:
                gt_cls.append(gt_segment.new_full((num_pts, self.num_classes), 0))
                gt_reg_start.append(gt_segment.new_zeros((num_pts, K//2), dtype=torch.long))
                gt_reg_end.append(gt_segment.new_zeros((num_pts, K//2), dtype=torch.long))
                continue

            # compute the lengths of all segments -> F T x N
            lens = gt_segment[:, 1] - gt_segment[:, 0]
            lens = lens[None, :].repeat(num_pts, 1)

            # compute the distance of every point to each segment boundary
            # auto broadcasting for all reg target-> F T x N x2
            gt_segs = gt_segment[None].expand(num_pts, num_gts, 2)
            left = concat_points[:, 0, None] - gt_segs[:, :, 0]
            right = gt_segs[:, :, 1] - concat_points[:, 0, None]
            reg_targets = torch.stack((left, right), dim=-1)

            if self.center_sample == "radius":
                # center of all segments F T x N
                center_pts = 0.5 * (gt_segs[:, :, 0] + gt_segs[:, :, 1])
                # center sampling based on stride radius
                # compute the new boundaries:
                # concat_points[:, 3] stores the stride
                t_mins = center_pts - concat_points[:, 3, None] * self.center_sample_radius
                t_maxs = center_pts + concat_points[:, 3, None] * self.center_sample_radius
                # prevent t_mins / maxs from over-running the action boundary
                # left: torch.maximum(t_mins, gt_segs[:, :, 0])
                # right: torch.minimum(t_maxs, gt_segs[:, :, 1])
                # F T x N (distance to the new boundary)
                cb_dist_left = concat_points[:, 0, None] - torch.maximum(t_mins, gt_segs[:, :, 0])
                cb_dist_right = torch.minimum(t_maxs, gt_segs[:, :, 1]) - concat_points[:, 0, None]
                # F T x N x 2
                center_seg = torch.stack((cb_dist_left, cb_dist_right), -1)
                # F T x N
                inside_gt_seg_mask = center_seg.min(-1)[0] > 0
            else:
                # inside an gt action
                inside_gt_seg_mask = reg_targets.min(-1)[0] > 0

            # limit the regression range for each location
            max_regress_distance = reg_targets.max(-1)[0]
            # F T x N
            inside_regress_range = torch.logical_and(
                (max_regress_distance >= concat_points[:, 1, None]), (max_regress_distance <= concat_points[:, 2, None])
            )

            # if there are still more than one actions for one moment
            # pick the one with the shortest duration (easiest to regress)
            lens.masked_fill_(inside_gt_seg_mask == 0, float("inf"))
            lens.masked_fill_(inside_regress_range == 0, float("inf"))
            # F T x N -> F T
            min_len, min_len_inds = lens.min(dim=1)

            # corner case: multiple actions with very similar durations (e.g., THUMOS14)
            if self.filter_similar_gt:
                min_len_mask = torch.logical_and((lens <= (min_len[:, None] + 1e-3)), (lens < float("inf")))
            else:
                min_len_mask = lens < float("inf")
            min_len_mask = min_len_mask.to(reg_targets.dtype)

            # cls_targets: F T x C; reg_targets F T x 2
            gt_label_one_hot = F.one_hot(gt_label.long(), self.num_classes).to(reg_targets.dtype)
            cls_targets = min_len_mask @ gt_label_one_hot
            # to prevent multiple GT actions with the same label and boundaries
            cls_targets.clamp_(min=0.0, max=1.0)
            # OK to use min_len_inds
            reg_targets = reg_targets[range(num_pts), min_len_inds]
            # normalization based on stride
            reg_targets /= concat_points[:, 3, None] # 标准化单位，已经除以stride

            # Convert reg_targets to cost-sensitive classification targets (start and end indices)
            _start_indices = (K//2-1 - reg_targets[:, 0] / (self.scale / (K//2))).floor().long() # SumT
            _end_indices = (reg_targets[:, 1] / (self.scale / (K//2))).floor().long() # SumT
            
            expand_start_indices = _start_indices[:, None].repeat(1, K//2) # SumT x K/2
            expand_end_indices = _end_indices[:, None].repeat(1, K//2) # SumT x K/2

            gt_reg_start.append(expand_start_indices)
            gt_reg_end.append(expand_end_indices)
            gt_cls.append(cls_targets)
            gt_reg.append(reg_targets)

        return gt_cls, gt_reg_start, gt_reg_end, gt_reg




@register_head("AdaptiveDynamicThreshLocHead")
class AdaptiveDynamicThreshLocHead(ClsBasedLocHead):
    def __init__(
        self,
        num_classes,
        in_channels,
        feat_channels,
        num_convs=3,
        prior_generator=None,
        loss=None,
        loss_normalizer=100,
        loss_normalizer_momentum=0.9,
        center_sample="radius",
        center_sample_radius=1.5,
        label_smoothing=0,
        cls_prior_prob=0.01,
        loss_weight=1.0,
        filter_similar_gt=True,
        norm_cfg=dict(type="LN"),
        act_cfg=dict(type="relu"),
        num_loc_intervals=100,
        scale=4.0,
        cls_to_reg_type="cross_attn",
        merge_idxs=[1],
    ):
        super(ClsBasedLocHead, self).__init__()

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.num_convs = num_convs
        self.cls_prior_prob = cls_prior_prob
        self.label_smoothing = label_smoothing
        self.filter_similar_gt = filter_similar_gt

        self.loss_weight = loss_weight
        self.center_sample = center_sample
        self.center_sample_radius = center_sample_radius
        self.loss_normalizer_momentum = loss_normalizer_momentum
        self.register_buffer("loss_normalizer", torch.tensor(loss_normalizer))  # save in the state_dict

        # point generator
        self.prior_generator = build_generator(prior_generator)
        
        # norm and activation
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        
        # keypoint parameters
        self.num_loc_intervals = num_loc_intervals
        self.scale = scale
        self.mapper = TrainableMappingModule()
        self._init_merger(cls_to_reg_type, merge_idxs)
        self.cls_to_reg_type = cls_to_reg_type
        
        # build the head
        self._init_layers()

        # build the loss
        self.cls_loss = build_loss(loss["cls_loss"])
        self.reg_loss = build_loss(loss["reg_loss"])
    
    def _init_merger(self, cls_to_reg_type, merge_idxs):
        self.cls_to_reg = nn.ModuleDict({})
        if cls_to_reg_type == "conv":
            for i in merge_idxs:
                self.cls_to_reg[f"merger_{i}"] = ConvModule(
                        self.feat_channels,
                        self.feat_channels,
                        kernel_size=1,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg,
                    )
        elif "cross_attn" in cls_to_reg_type:
            cross_attn_module_dict = { "cross_attn": CrossAttentionModuleV1, 
                        "cross_attn_v1": CrossAttentionModuleV1, "cross_attn_v2": CrossAttentionModuleV2, 
                       "cross_attn_v3": CrossAttentionModuleV3, "cross_attn_v4": CrossAttentionModuleV4}
            for i in merge_idxs:
                self.cls_to_reg[f"merger_{i}"] = cross_attn_module_dict[cls_to_reg_type](self.feat_channels)
        
    def _init_heads(self):
        """Initialize predictor layers of the head."""
        self.cls_head = nn.Conv1d(self.feat_channels, self.num_classes, kernel_size=3, padding=1)
        
        # Modify the regression head to output K classes (start and end) with K/2 intervals each
        K = self.num_loc_intervals
        self.reg_head = nn.Conv1d(self.feat_channels, K, kernel_size=3, padding=1)  # K is the number of intervals
        # self.scale = nn.ModuleList([Scale() for _ in range(len(self.prior_generator.strides))])

        # use prior in model initialization to improve stability
        # this will overwrite other weight init
        if self.cls_prior_prob > 0:
            bias_value = -(math.log((1 - self.cls_prior_prob) / self.cls_prior_prob))
            nn.init.constant_(self.cls_head.bias, bias_value)
            nn.init.constant_(self.reg_head.bias, bias_value)
            
    
    def forward_train(self, feat_list, mask_list, gt_segments, gt_labels, **kwargs):
        cls_pred = []
        reg_pred = []

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat = feat
            reg_feat = feat

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask)
                # two branch merge
                if f"merger_{i}" in self.cls_to_reg.keys():
                    if self.cls_to_reg_type == "conv":
                        cls_to_reg, _ = self.cls_to_reg[f"merger_{i}"](cls_feat, mask)
                        reg_feat = reg_feat + cls_to_reg
                    else:
                        _, reg_feat = self.cls_to_reg[f"merger_{i}"](cls_feat, reg_feat, mask)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)

            cls_pred.append(self.cls_head(cls_feat))
            reg_pred.append(self.reg_head(reg_feat))


        points = self.prior_generator(feat_list)

        losses = self.losses(cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels)
        return losses

    def forward_test(self, feat_list, mask_list, **kwargs):
        cls_pred = []
        reg_pred = []

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat = feat
            reg_feat = feat

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask)
                # two branch merge
                if f"merger_{i}" in self.cls_to_reg.keys():
                    if self.cls_to_reg_type == "conv":
                        cls_to_reg, _ = self.cls_to_reg[f"merger_{i}"](cls_feat, mask)
                        reg_feat = reg_feat + cls_to_reg
                    else:
                        _, reg_feat = self.cls_to_reg[f"merger_{i}"](cls_feat, reg_feat, mask)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)

            cls_pred.append(self.cls_head(cls_feat))
            reg_pred.append(self.reg_head(reg_feat))

        points = self.prior_generator(feat_list)

        # get refined proposals and scores
        proposals, scores = self.get_valid_proposals_scores(points, reg_pred, cls_pred, mask_list)  # list [T,2]
        return proposals, scores
    

    def get_refined_proposals(self, points, reg_pred):
        points = torch.cat(points, dim=0)  # [T,4]
        reg_pred = torch.cat(reg_pred, dim=-1).permute(0, 2, 1)  # [B, SumT, K]
        
        # get K
        K = self.num_loc_intervals
        half_K = K // 2

        # Split the reg_pred into start and end probabilities        
        start_probs = self.mapper(reg_pred[:, :, :half_K]) # [B, SumT, K/2]
        end_probs = self.mapper(reg_pred[:, :, half_K:])

        # Get the most probable interval for each start and end
        start_interval = torch.sum((start_probs >= 0.50), dim=-1) # [B, SumT]
        end_interval = torch.sum((end_probs >= 0.50), dim=-1) # [B, SumT]

        # Calculate the actual time points based on the intervals
        interval_length = self.scale / (K//2)
        start = points[:, 0][None] + (start_interval - half_K) * interval_length * points[:, 3][None]  # [B, T]
        end = points[:, 0][None] + (end_interval) * interval_length * points[:, 3][None]  # [B, T]

        proposals = torch.stack((start, end), dim=-1)  # [B, T, 2]
        return proposals


    def losses(self, cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels):
        gt_cls, gt_reg_start, gt_reg_end, gt_reg = self.prepare_targets(points, gt_segments, gt_labels)

        # positive mask
        gt_cls = torch.stack(gt_cls)
        valid_mask = torch.cat(mask_list, dim=1)
        pos_mask = torch.logical_and((gt_cls.sum(-1) > 0), valid_mask)
        num_pos = pos_mask.sum().item()

        # maintain an EMA of foreground to stabilize the loss normalizer
        # useful for small mini-batch training
        if self.training:
            self.loss_normalizer = self.loss_normalizer_momentum * self.loss_normalizer + (
                1 - self.loss_normalizer_momentum
            ) * max(num_pos, 1)
            loss_normalizer = self.loss_normalizer
        else:
            loss_normalizer = max(num_pos, 1)

        # 1. classification loss
        cls_pred = [x.permute(0, 2, 1) for x in cls_pred]
        cls_pred = torch.cat(cls_pred, dim=1)[valid_mask]
        gt_target = gt_cls[valid_mask]

        # optional label smoothing
        gt_target *= 1 - self.label_smoothing
        gt_target += self.label_smoothing / (self.num_classes + 1)

        cls_loss = self.cls_loss(cls_pred, gt_target, reduction="sum")
        cls_loss /= loss_normalizer

        # 2. regression using cross-entropy loss (modified)
        """description:
            reg_pred (list): list(L) of Size([B, K*2, T_i])
            gt_reg_start (list): list(B) of Size([SumT, K/2]), probability distribution
            gt_reg_end (list): list(B) of Size([SumT, K/2]), probability distribution
            gt_reg (list): list(B) of Size([SumT, 2]), value in [-inf, 4]
            pos_mask (Tensor): Size([B, SumT])
        """
        K = self.num_loc_intervals
        half_K = K // 2
        concat_reg_pred = torch.cat(reg_pred, dim=-1).permute(0, 2, 1) # [B, SumT, K]

        pred_start_logits = concat_reg_pred[:, :, :half_K][pos_mask]  # [num_pos, K/2]
        pred_end_logits = concat_reg_pred[:, :, half_K:][pos_mask]  # [num_pos, K/2]
        gt_start_idx = torch.stack(gt_reg_start)[pos_mask]  # [num_pos, K/2]
        gt_end_idx = torch.stack(gt_reg_end)[pos_mask]  # [num_pos, K/2]
            
        
        if num_pos == 0:
            reg_loss = 0.
        else:
            # reg loss, classification part
            template = torch.arange(K//2).long().to(pred_start_logits.device) # [K/2]
            template_start_a = gt_start_idx >= template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            template_start_b = gt_start_idx < template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            template_start = torch.stack((template_start_a, template_start_b), dim=-1)  # [num_pos, K/2, 2]
            template_end_a = gt_end_idx >= template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            template_end_b = gt_end_idx < template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            template_end = torch.stack((template_end_a, template_end_b), dim=-1)  # [num_pos, K/2, 2]
            
            start_a = torch.log(self.mapper(pred_start_logits).clamp(min=1e-9)) # [num_pos, K/2]
            start_b = torch.log((1 - self.mapper(pred_start_logits)).clamp(min=1e-9))
            start_log_probs = torch.stack((start_a, start_b), dim=-1)  # [num_pos, K/2, 2]
            end_a = torch.log(self.mapper(pred_end_logits).clamp(min=1e-9))
            end_b = torch.log((1 - self.mapper(pred_end_logits)).clamp(min=1e-9))
            end_log_probs = torch.stack((end_a, end_b), dim=-1)  # [num_pos, K/2, 2]
            
            start_loss = - torch.mean(template_start * start_log_probs)
            end_loss = - torch.mean(template_end * end_log_probs)
            
            reg_loss = (start_loss + end_loss) / 2.0

        if self.loss_weight > 0:
            loss_weight = self.loss_weight
        else:
            loss_weight = cls_loss.detach() / max(reg_loss.item(), 0.01)

        return {"cls_loss": cls_loss, "reg_loss": reg_loss * loss_weight}

    @torch.no_grad()
    def prepare_targets(self, points, gt_segments, gt_labels):
        """_summary_

        Args:
            points (list): list(L) of Tensor(T_i, 4), 4: {t, len_min, len_max, stride}
            gt_segments (list): list(bsz) of Tensor(num_gts, 2)
            gt_labels (list): list(bsz) of Tensor(num_gts)

        Returns:
            gt_cls (list): list(bsz) of Tensor(sum_T, num_cls)
            gt_reg_start (list): list(bsz) of Tensor(sum_T, K/2), probability distribution
            gt_reg_end (list): list(bsz) of Tensor(sum_T, K/2), probability distribution
            gt_reg (list): list(bsz) of Tensor(sum_T, 2), value in [0, 4]
        """
        concat_points = torch.cat(points, dim=0)
        num_pts = concat_points.shape[0]
        gt_cls, gt_reg_start, gt_reg_end, gt_reg = [], [], [], []
        K = self.num_loc_intervals

        for gt_segment, gt_label in zip(gt_segments, gt_labels):
            num_gts = gt_segment.shape[0]

            # corner case where current sample does not have actions
            if num_gts == 0:
                gt_cls.append(gt_segment.new_full((num_pts, self.num_classes), 0))
                gt_reg_start.append(gt_segment.new_zeros((num_pts, K//2), dtype=torch.long))
                gt_reg_end.append(gt_segment.new_zeros((num_pts, K//2), dtype=torch.long))
                continue

            # compute the lengths of all segments -> F T x N
            lens = gt_segment[:, 1] - gt_segment[:, 0]
            lens = lens[None, :].repeat(num_pts, 1)

            # compute the distance of every point to each segment boundary
            # auto broadcasting for all reg target-> F T x N x2
            gt_segs = gt_segment[None].expand(num_pts, num_gts, 2)
            left = concat_points[:, 0, None] - gt_segs[:, :, 0]
            right = gt_segs[:, :, 1] - concat_points[:, 0, None]
            reg_targets = torch.stack((left, right), dim=-1)

            if self.center_sample == "radius":
                # center of all segments F T x N
                center_pts = 0.5 * (gt_segs[:, :, 0] + gt_segs[:, :, 1])
                # center sampling based on stride radius
                # compute the new boundaries:
                # concat_points[:, 3] stores the stride
                t_mins = center_pts - concat_points[:, 3, None] * self.center_sample_radius
                t_maxs = center_pts + concat_points[:, 3, None] * self.center_sample_radius
                # prevent t_mins / maxs from over-running the action boundary
                # left: torch.maximum(t_mins, gt_segs[:, :, 0])
                # right: torch.minimum(t_maxs, gt_segs[:, :, 1])
                # F T x N (distance to the new boundary)
                cb_dist_left = concat_points[:, 0, None] - torch.maximum(t_mins, gt_segs[:, :, 0])
                cb_dist_right = torch.minimum(t_maxs, gt_segs[:, :, 1]) - concat_points[:, 0, None]
                # F T x N x 2
                center_seg = torch.stack((cb_dist_left, cb_dist_right), -1)
                # F T x N
                inside_gt_seg_mask = center_seg.min(-1)[0] > 0
            else:
                # inside an gt action
                inside_gt_seg_mask = reg_targets.min(-1)[0] > 0

            # limit the regression range for each location
            max_regress_distance = reg_targets.max(-1)[0]
            # F T x N
            inside_regress_range = torch.logical_and(
                (max_regress_distance >= concat_points[:, 1, None]), (max_regress_distance <= concat_points[:, 2, None])
            )

            # if there are still more than one actions for one moment
            # pick the one with the shortest duration (easiest to regress)
            lens.masked_fill_(inside_gt_seg_mask == 0, float("inf"))
            lens.masked_fill_(inside_regress_range == 0, float("inf"))
            # F T x N -> F T
            min_len, min_len_inds = lens.min(dim=1)

            # corner case: multiple actions with very similar durations (e.g., THUMOS14)
            if self.filter_similar_gt:
                min_len_mask = torch.logical_and((lens <= (min_len[:, None] + 1e-3)), (lens < float("inf")))
            else:
                min_len_mask = lens < float("inf")
            min_len_mask = min_len_mask.to(reg_targets.dtype)

            # cls_targets: F T x C; reg_targets F T x 2
            gt_label_one_hot = F.one_hot(gt_label.long(), self.num_classes).to(reg_targets.dtype)
            cls_targets = min_len_mask @ gt_label_one_hot
            # to prevent multiple GT actions with the same label and boundaries
            cls_targets.clamp_(min=0.0, max=1.0)
            # OK to use min_len_inds
            reg_targets = reg_targets[range(num_pts), min_len_inds]
            # normalization based on stride
            reg_targets /= concat_points[:, 3, None] # 标准化单位，已经除以stride

            # Convert reg_targets to cost-sensitive classification targets (start and end indices)
            _start_indices = (K//2-1 - reg_targets[:, 0] / (self.scale / (K//2))).floor().long() # SumT
            _end_indices = (reg_targets[:, 1] / (self.scale / (K//2))).floor().long() # SumT
            
            expand_start_indices = _start_indices[:, None].repeat(1, K//2) # SumT x K/2
            expand_end_indices = _end_indices[:, None].repeat(1, K//2) # SumT x K/2

            gt_reg_start.append(expand_start_indices)
            gt_reg_end.append(expand_end_indices)
            gt_cls.append(cls_targets)
            gt_reg.append(reg_targets)

        return gt_cls, gt_reg_start, gt_reg_end, gt_reg
    
    