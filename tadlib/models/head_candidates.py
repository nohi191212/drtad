import math
import torch
import torch.nn as nn
from torch.nn import functional as F


from .blocks import ConvModule, Scale
from .heads import ClsBasedLocHead
from ..core.register import register_head, build_generator, build_loss

    
@register_head("CostSensLocHead")
class CostSensLocHead(ClsBasedLocHead):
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
        self.reg_loss = build_loss(loss["reg_loss"])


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
            start_loss = self.reg_loss(pred_start_logits, gt_start_probs, reduction="sum")
            end_loss = self.reg_loss(pred_end_logits, gt_end_probs, reduction="sum")
            reg_loss = (start_loss + end_loss) / loss_normalizer / 4
            # import pdb
            # pdb.set_trace()
            # quit()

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

            # Convert reg_targets to cost-sensitive classification targets (start and end indices)
            _start_indices = (K//2-1 - reg_targets[:, 0] / (4.0 / (K//2))).floor().long() # SumT
            _end_indices = (reg_targets[:, 1] / (4.0 / (K//2))).floor().long() # SumT
            
            indices_template = torch.arange(K//2).long().to(reg_targets.device) # K/2
            expand_start_indices = _start_indices[:, None].repeat(1, K//2) # SumT x K/2
            expand_end_indices = _end_indices[:, None].repeat(1, K//2) # SumT x K/2
            
            start_distance = (indices_template[None] - expand_start_indices).float() # SumT x K/2
            end_distance = (indices_template[None] - expand_end_indices).float() # SumT x K/2
            
            temperature = self.temporal_temperature
            
            start_exp_decay_probs = F.softmax(-start_distance.abs().sqrt() / temperature, dim=-1) # SumT x K/2
            end_exp_decay_probs = F.softmax(-end_distance.abs().sqrt() / temperature, dim=-1) # SumT x K/2
            
            # import pdb
            # pdb.set_trace()

            gt_reg_start.append(start_exp_decay_probs)
            gt_reg_end.append(end_exp_decay_probs)
            gt_cls.append(cls_targets)

        return gt_cls, gt_reg_start, gt_reg_end



@register_head("BinaryLocHead")
class BinaryLocHead(ClsBasedLocHead):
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
        self.reg_loss = build_loss(loss["reg_loss"])
        
    def _init_heads(self):
        """Initialize predictor layers of the head."""
        self.cls_head = nn.Conv1d(self.feat_channels, self.num_classes, kernel_size=3, padding=1)
        
        # Modify the regression head to output K classes (start and end) with K/2 intervals each
        K = self.num_loc_intervals
        self.reg_head = nn.Conv1d(self.feat_channels, K*2, kernel_size=3, padding=1)  # K is the number of intervals
        # self.scale = nn.ModuleList([Scale() for _ in range(len(self.prior_generator.strides))])

        # use prior in model initialization to improve stability
        # this will overwrite other weight init
        if self.cls_prior_prob > 0:
            bias_value = -(math.log((1 - self.cls_prior_prob) / self.cls_prior_prob))
            nn.init.constant_(self.cls_head.bias, bias_value)
            nn.init.constant_(self.reg_head.bias, bias_value)

    def get_refined_proposals(self, points, reg_pred):
        points = torch.cat(points, dim=0)  # [T,4]
        reg_pred = torch.cat(reg_pred, dim=-1).permute(0, 2, 1)  # [B, SumT, K*2]
        B, T, K2 = reg_pred.shape
        reg_pred = reg_pred.reshape(B, T, K2//2, 2) # [B, SumT, K, 2]
        
        # get K
        K = self.num_loc_intervals
        half_K = K // 2

        # Split the reg_pred into start and end probabilities
        # start_probs = F.softmax(reg_pred[:, :, :half_K, :], dim=-1)  # [B, T, K/2, 2]
        # end_probs = F.softmax(reg_pred[:, :, half_K:, :], dim=-1)  # [B, T, K/2, 2]
        
        start_probs = F.sigmoid(reg_pred[:, :, :half_K, :])
        end_probs = F.sigmoid(reg_pred[:, :, half_K:, :])

        # Get the most probable interval for each start and end
        # start_interval = torch.sum(start_probs[..., 0], dim=-1) # [B, T]
        # end_interval = torch.sum(end_probs[..., 0], dim=-1) # [B, T]
        
        start_interval = torch.sum((start_probs[..., 0] <= 0.5), dim=-1) # [B, T]
        end_interval = torch.sum((end_probs[..., 0] <= 0.5), dim=-1) # [B, T]

        # Calculate the actual time points based on the intervals
        interval_length = 4.0 / (K//2)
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
        concat_reg_pred = torch.cat(reg_pred, dim=-1).permute(0, 2, 1) # [B, SumT, K*2]
        gt_reg = torch.stack(gt_reg, dim=0) # [B, SumT, 2]

        B, T, K2 = concat_reg_pred.shape
        concat_reg_pred = concat_reg_pred.reshape(B, T, K, 2) # [B, SumT, K, 2]
        pred_start_logits = concat_reg_pred[:, :, :half_K, :][pos_mask]  # [num_pos, K/2, 2]
        pred_end_logits = concat_reg_pred[:, :, half_K:, :][pos_mask]  # [num_pos, K/2, 2]
        gt_start_idx = torch.stack(gt_reg_start)[pos_mask]  # [num_pos, K/2]
        gt_end_idx = torch.stack(gt_reg_end)[pos_mask]  # [num_pos, K/2]
        gt_reg_pos = gt_reg[pos_mask]  # [num_pos, 2]
        
        if num_pos == 0:
            reg_loss = 0.
        else:
            # reg loss, classification part
            template = torch.arange(K//2).long().to(pred_start_logits.device) # [K/2]
            
            # template_start_a = gt_start_idx >= template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            # template_start_b = gt_start_idx < template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            # template_start = torch.stack((template_start_a, template_start_b), dim=-1)  # [num_pos, K/2, 2]
            # template_end_a = gt_end_idx >= template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            # template_end_b = gt_end_idx < template[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            # template_end = torch.stack((template_end_a, template_end_b), dim=-1)  # [num_pos, K/2, 2]
            
            # loss_start = - torch.mean(template_start * F.log_softmax(pred_start_logits, dim=-1))
            # loss_end = - torch.mean(template_end * F.log_softmax(pred_end_logits, dim=-1))
            # reg_loss_1 = (loss_start + loss_end)
            
            template = template.float()[None, :].repeat(num_pos, 1)  # [num_pos, K/2]
            t = self.temporal_temperature
            
            template_prob_start_a = F.sigmoid((template - gt_start_idx) / t) # [num_pos, K/2]
            template_prob_start_b = 1 - template_prob_start_a # [num_pos, K/2]
            template_prob_start = torch.stack((template_prob_start_a, template_prob_start_b), dim=-1).reshape(-1, 2)  # [num_pos, K/2 ,2]
            template_prob_end_a = F.sigmoid((template - gt_end_idx) / t)
            template_prob_end_b = 1 - template_prob_end_a
            template_prob_end = torch.stack((template_prob_end_a, template_prob_end_b), dim=-1).reshape(-1, 2)  # [num_pos, K/2, 2]
            
            loss_start = self.cls_loss(pred_start_logits.reshape(-1, 2), template_prob_start, reduction="sum")
            loss_end = self.cls_loss(pred_end_logits.reshape(-1, 2), template_prob_end, reduction="sum")
            reg_loss_1 = (loss_start + loss_end) / template_prob_start.shape[0] / 2
            
            # reg loss, regression part
            # Split the reg_pred into start and end probabilities
            # start_probs = F.softmax(pred_start_logits, dim=-1)  # [B, T, K/2, 2]
            # end_probs = F.softmax(pred_end_logits, dim=-1)  # [B, T, K/2, 2]

            # # # Get the most probable interval for each start and end
            # start_interval = torch.sum(start_probs[..., 0], dim=-1) # [B, T]
            # end_interval = torch.sum(end_probs[..., 0], dim=-1) # [B, T]
            
            # interval_length = 4.0 / (K//2)
            # pred_reg_pos_start = (K//2 - start_interval) * interval_length
            # pred_reg_pos_end = (end_interval) * interval_length
            # pred_reg_pos = torch.stack((pred_reg_pos_start, pred_reg_pos_end), dim=-1)  # [num_pos, 2]
            # pred_reg_pos[:, 0] *= -1
            # gt_reg_pos[:, 0] *= -1
            # reg_loss_2 = self.reg_loss(pred_reg_pos, gt_reg_pos, reduction="sum") / num_pos
            # print(reg_loss_1, reg_loss_2)
            # if reg_loss_2 > 1:
            #     import pdb
            #     pdb.set_trace()
            # reg_loss = (reg_loss_1 + reg_loss_2) / 2.0
            reg_loss = reg_loss_1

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

            # Convert reg_targets to cost-sensitive classification targets (start and end indices)
            _start_indices = (K//2-1 - reg_targets[:, 0] / (4.0 / (K//2))).floor().long() # SumT
            _end_indices = (reg_targets[:, 1] / (4.0 / (K//2))).floor().long() # SumT
            
            expand_start_indices = _start_indices[:, None].repeat(1, K//2) # SumT x K/2
            expand_end_indices = _end_indices[:, None].repeat(1, K//2) # SumT x K/2

            gt_reg_start.append(expand_start_indices)
            gt_reg_end.append(expand_end_indices)
            gt_cls.append(cls_targets)
            gt_reg.append(reg_targets)

        return gt_cls, gt_reg_start, gt_reg_end, gt_reg
    
    
@register_head("WThreshLocHead")
class WThreshLocHead(ClsBasedLocHead):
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
        start_interval = torch.sum((start_probs >= 0.5), dim=-1) # [B, SumT]
        end_interval = torch.sum((end_probs >= 0.5), dim=-1) # [B, SumT]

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

        cls_loss = self.cls_loss(cls_pred, gt_target, reduction="none") # [num_valid, n_cls]
        scale_ratio = torch.cat(points, dim=0)[None, ...].repeat(gt_cls.shape[0], 1, 1)[valid_mask][:, -1] # [num_valid]
        gt_reg_valid = torch.stack(gt_reg, dim=0)[valid_mask] # [num_valid, 2]
        real_length = (gt_reg_valid[:, 1] + gt_reg_valid[:, 0]) * scale_ratio # [num_valid]
        size_based_weight = 1 / torch.log(real_length.clamp(min=1e-3))[..., None]
        normalized_weight = size_based_weight / size_based_weight.sum() * real_length.shape[0] # [num_valid, 1]
        cls_loss = (cls_loss * normalized_weight).sum() / loss_normalizer
        # cls_loss /= loss_normalizer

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
            
            # weight
            scale_ratio_2 = torch.cat(points, dim=0)[None, ...].repeat(gt_cls.shape[0], 1, 1)[pos_mask][:, -1] # [num_pos]
            gt_reg_valid_2 = torch.stack(gt_reg, dim=0)[pos_mask] # [num_pos, 2]
            real_length_2 = (gt_reg_valid_2[:, 1] + gt_reg_valid_2[:, 0]) * scale_ratio_2 # [num_pos]
            size_based_weight_2 = 1 / torch.log(real_length_2.clamp(min=1e-3))[..., None]
            normalized_weight_2 = (size_based_weight_2 / size_based_weight_2.sum())[..., None]\
                                    * real_length_2.shape[0] # [num_pos, 1, 1]
            
            start_loss = - torch.mean(template_start * start_log_probs * normalized_weight_2)
            end_loss = - torch.mean(template_end * end_log_probs * normalized_weight_2)
            # start_loss = - torch.mean(template_start * start_log_probs)
            # end_loss = - torch.mean(template_end * end_log_probs)
            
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