import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DomainGeneralizationAdapter(nn.Module):
    """A lightweight domain-aware feature adapter for DG-TAD experiments.

    The module follows the project plan's intent in a compact form:
    - frequency-domain summaries model domain-sensitive cues,
    - learnable domain bases instantiate domain factors,
    - a residual decoupling path removes domain-biased components,
    - auxiliary losses keep the adapter predictive and stable.
    """

    def __init__(
        self,
        in_channels,
        num_domains=4,
        num_bases=4,
        hidden_channels=None,
        dom_loss_weight=0.5,
        align_loss_weight=0.2,
        aug_loss_weight=0.2,
        basis_loss_weight=0.05,
        use_dad=True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_domains = num_domains
        self.num_bases = num_bases
        self.hidden_channels = hidden_channels or in_channels
        self.dom_loss_weight = dom_loss_weight
        self.align_loss_weight = align_loss_weight
        self.aug_loss_weight = aug_loss_weight
        self.basis_loss_weight = basis_loss_weight
        self.use_dad = use_dad

        self.domain_embed = nn.Embedding(num_domains, in_channels)
        self.domain_bases = nn.Parameter(torch.randn(num_domains, num_bases, in_channels) * 0.02)

        self.freq_proj = nn.Sequential(
            nn.Linear(in_channels, self.hidden_channels),
            nn.GELU(),
            nn.Linear(self.hidden_channels, in_channels),
        )
        self.domain_predictor = nn.Linear(in_channels, num_domains)
        self.gate_proj = nn.Sequential(nn.Linear(in_channels, in_channels), nn.Sigmoid())
        self.domain_proj = nn.Linear(in_channels, in_channels)
        self.aug_proj = nn.Linear(in_channels, in_channels)

    def _normalize_domain_labels(self, domain_label, batch_size, device):
        if domain_label is None:
            return torch.zeros(batch_size, dtype=torch.long, device=device)
        if isinstance(domain_label, list):
            domain_label = torch.as_tensor(domain_label, device=device)
        if not isinstance(domain_label, torch.Tensor):
            domain_label = torch.as_tensor(domain_label, device=device)
        domain_label = domain_label.to(device=device, dtype=torch.long).view(-1)
        if domain_label.numel() != batch_size:
            domain_label = domain_label[:batch_size]
        return domain_label.clamp(min=0, max=self.num_domains - 1)

    def _masked_avg(self, x, mask):
        if mask is None:
            return x.mean(dim=-1)
        mask = mask.unsqueeze(1).to(x.dtype)
        denom = mask.sum(dim=-1).clamp_min(1.0)
        return (x * mask).sum(dim=-1) / denom

    def _basis_diversity_loss(self):
        bases = F.normalize(self.domain_bases.reshape(-1, self.in_channels), dim=-1)
        gram = torch.matmul(bases, bases.transpose(0, 1))
        eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
        return ((gram - eye) ** 2).mean()

    def forward(self, x, mask, domain_label=None):
        batch_size = x.size(0)
        device = x.device
        domain_label = self._normalize_domain_labels(domain_label, batch_size, device)

        pooled_feat = self._masked_avg(x, mask)
        freq_feat = torch.fft.rfft(x.float(), dim=-1).abs().mean(dim=-1).to(x.dtype)
        freq_feat = self.freq_proj(freq_feat)

        domain_query = F.normalize(freq_feat + self.domain_embed(domain_label), dim=-1)
        domain_bases = self.domain_bases[domain_label]
        attn_logits = torch.einsum("bc,bkc->bk", domain_query, domain_bases) / math.sqrt(self.in_channels)
        attn = torch.softmax(attn_logits, dim=-1)
        domain_factor = torch.einsum("bk,bkc->bc", attn, domain_bases)

        gate = self.gate_proj(domain_factor).unsqueeze(-1)
        domain_component = self.domain_proj(domain_factor).unsqueeze(-1)

        mask_term = 1.0
        if mask is not None:
            mask_term = mask.unsqueeze(1).to(x.dtype)
        if self.use_dad:
            adapted_x = x - gate * domain_component * mask_term
        else:
            adapted_x = x

        dom_logits = self.domain_predictor(freq_feat)
        losses = {
            "dom_loss": self.dom_loss_weight * F.cross_entropy(dom_logits, domain_label),
            "align_loss": self.align_loss_weight
            * (1.0 - F.cosine_similarity(self._masked_avg(adapted_x, mask), pooled_feat, dim=-1).mean()),
            "basis_loss": self.basis_loss_weight * self._basis_diversity_loss(),
        }

        if self.training and batch_size > 1:
            perm = torch.randperm(batch_size, device=device)
            mixed_bases = self.domain_bases[domain_label[perm]]
            aug_factor = torch.einsum("bk,bkc->bc", attn, mixed_bases)
            aug_logits = self.domain_predictor(self.aug_proj(aug_factor))
            losses["aug_loss"] = self.aug_loss_weight * F.kl_div(
                F.log_softmax(aug_logits, dim=-1),
                F.softmax(dom_logits.detach(), dim=-1),
                reduction="batchmean",
            )
        else:
            losses["aug_loss"] = adapted_x.new_tensor(0.0)

        return adapted_x, losses
