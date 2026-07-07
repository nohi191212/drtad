import torch
import torch.nn as nn
import torch.nn.functional as F
from ..core.register import register_loss


@register_loss('MSELoss')
class MSELoss(nn.Module):
    def __init__(self):
        super(MSELoss, self).__init__()

    def forward(self, inputs, targets, reduction:str="none"):
        if reduction == "mean":
            return F.mse_loss(inputs, targets, reduction='mean')
        elif reduction == 'sum':
            return F.mse_loss(inputs, targets, reduction='sum') 


@register_loss('FocalLoss')
class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor, reduction: str = "none") -> torch.Tensor:
        """
        Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.
        Taken from
        https://github.com/facebookresearch/fvcore/blob/master/fvcore/nn/focal_loss.py
        # Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

        Args:
            inputs: A float tensor of arbitrary shape.
                    The predictions for each example.
            targets: A float tensor with the same shape as inputs. Stores the binary
                    classification label for each element in inputs
                    (0 for the negative class and 1 for the positive class).
            alpha: (optional) Weighting factor in range (0,1) to balance
                    positive vs negative examples. Default = 0.25.
            gamma: Exponent of the modulating factor (1 - p_t) to
                balance easy vs hard examples.
            reduction: 'none' | 'mean' | 'sum'
                    'none': No reduction will be applied to the output.
                    'mean': The output will be averaged.
                    'sum': The output will be summed.
        Returns:
            Loss tensor with the reduction option applied.
        """
        loss = sigmoid_focal_loss(inputs, targets, self.alpha, self.gamma)

        if reduction == "mean":
            loss = loss.mean()
        elif reduction == "sum":
            loss = loss.sum()

        return loss

    def __repr__(self):
        return f"{self.__class__.__name__}(alpha={self.alpha}, gamma={self.gamma})"


def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    inputs = inputs.float()
    targets = targets.float()
    p = torch.sigmoid(inputs)
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    return loss


@register_loss('DIOULoss')
class DIOULoss(nn.Module):
    def __init__(self):
        super(DIOULoss, self).__init__()

    def forward(
        self,
        input_bboxes: torch.Tensor,
        target_bboxes: torch.Tensor,
        reduction: str = "none",
        eps: float = 1e-8,
    ) -> torch.Tensor:
        loss = 1 - torch.diag(compute_diou_torch(target_bboxes, input_bboxes))

        if reduction == "mean":
            loss = loss.mean() if loss.numel() > 0 else 0.0 * loss.sum()
        elif reduction == "sum":
            loss = loss.sum()

        return loss


@register_loss('GIOULoss')
class GIOULoss(nn.Module):
    def __init__(self):
        super(GIOULoss, self).__init__()

    def forward(
        self,
        input_bboxes: torch.Tensor,
        target_bboxes: torch.Tensor,
        reduction: str = "none",
        eps: float = 1e-8,
    ) -> torch.Tensor:
        loss = 1 - torch.diag(compute_giou_torch(target_bboxes, input_bboxes))

        if reduction == "mean":
            loss = loss.mean() if loss.numel() > 0 else 0.0 * loss.sum()
        elif reduction == "sum":
            loss = loss.sum()
        return loss


def compute_giou_torch(gt_boxes, anchors):
    """Compute GIoU between gt_boxes and anchors.
    gt_boxes: shape [N, 2]
    anchors:  shape [M, 2]
    """

    N = gt_boxes.shape[0]
    M = anchors.shape[0]

    gt_areas = (gt_boxes[:, 1] - gt_boxes[:, 0]).view(1, N)
    anchors_areas = (anchors[:, 1] - anchors[:, 0]).view(M, 1)

    boxes = anchors.view(M, 1, 2).repeat(1, N, 1)
    query_boxes = gt_boxes.view(1, N, 2).repeat(M, 1, 1)

    inter_max = torch.min(boxes[..., 1], query_boxes[..., 1])
    inter_min = torch.max(boxes[..., 0], query_boxes[..., 0])
    inter = (inter_max - inter_min).clamp(min=0)

    union = anchors_areas + gt_areas - inter

    iou = inter / union.clamp(min=1e-6)  # shape [M, N]

    x1_enclosing = torch.min(boxes[..., 0], query_boxes[..., 0])
    x2_enclosing = torch.max(boxes[..., 1], query_boxes[..., 1])
    area = (x2_enclosing - x1_enclosing).clamp(min=1e-7)

    # GIOU
    giou = iou - (area - union) / (area + 1e-6)
    return giou.to(anchors.dtype)  # [M,N]


def compute_diou_torch(gt_boxes, anchors, eps=1e-7):
    """
    Compute DIoU (Distance Intersection over Union) between pairs of 1D boxes.

    Encourages maximizing the overlap and minimizing the distance between the centers of the boxes.

    Tensor broadcasting and repeating are used to efficiently compute overlaps and distances
    between all pairs of boxes.

    Args:
    gt_boxes (torch.Tensor): Ground truth boxes, shape (N, 2)
    anchors (torch.Tensor): Anchor boxes, shape (M, 2)
    eps (float, optional): A small number to prevent division by zero.
    Returns:
    torch.Tensor: The DIoU between each pair of boxes, shape (M, N)
    """

    N = gt_boxes.shape[0]
    M = anchors.shape[0]

    gt_areas = (gt_boxes[:, 1] - gt_boxes[:, 0]).view(1, N)
    anchors_areas = (anchors[:, 1] - anchors[:, 0]).view(M, 1)

    boxes = anchors.view(M, 1, 2).repeat(1, N, 1)
    query_boxes = gt_boxes.view(1, N, 2).repeat(M, 1, 1)

    # overlap
    inter_max = torch.min(boxes[..., 1], query_boxes[..., 1])
    inter_min = torch.max(boxes[..., 0], query_boxes[..., 0])
    inter = (inter_max - inter_min).clamp(min=0)

    # union
    union = anchors_areas + gt_areas - inter

    # IoU
    iou = inter / union.clamp(min=eps)  # shape [M, N]

    # enclose area
    x1_enclosing = torch.min(boxes[..., 0], query_boxes[..., 0])
    x2_enclosing = torch.max(boxes[..., 1], query_boxes[..., 1])
    area = x2_enclosing - x1_enclosing

    # center distance
    c1 = (boxes[..., 0] + boxes[..., 1]) / 2
    c2 = (query_boxes[..., 0] + query_boxes[..., 1]) / 2
    c_dist = (c2 - c1).abs()

    # DIoU
    diou = iou - c_dist * c_dist / (area * area).clamp(min=eps)
    return diou.to(anchors.dtype)  # [M,N]

@register_loss('KLDivLoss')
class KLDivLoss(nn.Module):
    def __init__(self):
        super(KLDivLoss, self).__init__()

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor, reduction: str = "none", eps: float = 1e-8) -> torch.Tensor:
        """
        Args:
            inputs: A float tensor of arbitrary shape.
                    The predictions for each example.
            targets: A float tensor with the same shape as inputs. Stores the binary
                    classification label for each element in inputs
                    (0 for the negative class and 1 for the positive class).
            reduction: 'none' | 'mean' | 'sum'
                    'none': No reduction will be applied to the output.
                    'mean': The output will be averaged.
                    'sum': The output will be summed.
        Returns:
            Loss tensor with the reduction option applied.
        """
        pred_probs = F.softmax(inputs, dim=1)
        loss = targets * torch.log(targets / pred_probs + eps)

        if reduction == "mean":
            loss = loss.mean()
        elif reduction == "sum":
            loss = loss.sum()

        return loss

    def __repr__(self):
        return f"{self.__class__.__name__}"