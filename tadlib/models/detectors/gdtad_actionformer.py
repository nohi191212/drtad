from ...core.register import register_detector
from ..domain_generalization import DomainGeneralizationAdapter
from .single_stage import ActionFormer


@register_detector("GDTADActionFormer")
class GDTADActionFormer(ActionFormer):
    def __init__(self, backbone, neck, head, domain_adapter=None):
        super().__init__(backbone, neck, head)

        adapter_cfg = domain_adapter or {}
        self.domain_adapter = DomainGeneralizationAdapter(
            in_channels=backbone["in_channels"],
            num_domains=adapter_cfg.get("num_domains", 4),
            num_bases=adapter_cfg.get("num_bases", 4),
            hidden_channels=adapter_cfg.get("hidden_channels"),
            dom_loss_weight=adapter_cfg.get("dom_loss_weight", 0.5),
            align_loss_weight=adapter_cfg.get("align_loss_weight", 0.2),
            aug_loss_weight=adapter_cfg.get("aug_loss_weight", 0.2),
            basis_loss_weight=adapter_cfg.get("basis_loss_weight", 0.05),
            use_dad=adapter_cfg.get("use_dad", True),
        )

    def _adapt_inputs(self, inputs, masks, domain_label=None):
        x, masks = self.pad_data(inputs, masks)
        adapted_x, domain_losses = self.domain_adapter(x, masks, domain_label=domain_label)
        return adapted_x, masks, domain_losses

    def forward_train(self, inputs, masks, metas, gt_segments, gt_labels, **kwargs):
        domain_label = kwargs.pop("domain_label", None)
        losses = dict()

        x, masks, domain_losses = self._adapt_inputs(inputs, masks, domain_label=domain_label)
        x, masks = self.backbone(x, masks)
        x, masks = self.neck(x, masks)

        training_losses = self.head.forward_train(
            x,
            masks,
            gt_segments=gt_segments,
            gt_labels=gt_labels,
            **kwargs,
        )
        losses.update(training_losses)
        losses.update(domain_losses)
        losses["cost"] = sum(_value for _key, _value in losses.items())
        return losses

    def forward_test(self, inputs, masks, metas=None, infer_cfg=None, **kwargs):
        domain_label = kwargs.pop("domain_label", None)
        x, masks, _ = self._adapt_inputs(inputs, masks, domain_label=domain_label)
        x, masks = self.backbone(x, masks)
        x, masks = self.neck(x, masks)
        proposals, scores = self.head.forward_test(x, masks, **kwargs)
        predictions = proposals, scores
        return predictions
