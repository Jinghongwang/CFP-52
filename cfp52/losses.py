"""Loss functions used by CAVS-Net (Eqs. 25--29)."""

from __future__ import annotations

from typing import Iterable, List, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class SupervisedContrastiveLoss(nn.Module):
    """Supervised contrastive loss over l2-normalised batch descriptors (Eq. 26).

    Supports both default authenticity-label pairing (``category_aware=False``)
    and category-aware pairing (``category_aware=True``), where positive pairs
    must share both declared product category and authenticity label.
    """

    def __init__(self, temperature: float = 0.10, category_aware: bool = False) -> None:
        super().__init__()
        self.temperature = temperature
        self.category_aware = category_aware

    def forward(
        self,
        features: Tensor,
        labels: Tensor,
        categories: Optional[Tensor] = None,
    ) -> Tensor:
        if features.size(0) <= 1:
            return features.new_zeros(())
        features = F.normalize(features, dim=1)
        labels_col = labels.view(-1, 1)
        mask = torch.eq(labels_col, labels_col.T)
        if self.category_aware and categories is not None:
            cat_col = categories.to(features.device).view(-1, 1)
            mask = mask & torch.eq(cat_col, cat_col.T)
        mask = mask.float().to(features.device)
        logits = torch.matmul(features, features.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        logits_mask = torch.ones_like(mask) - torch.eye(mask.size(0), device=mask.device)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
        positive_count = mask.sum(dim=1).clamp_min(1.0)
        loss = -(mask * log_prob).sum(dim=1) / positive_count
        valid = (mask.sum(dim=1) > 0).float()
        return (loss * valid).sum() / valid.sum().clamp_min(1.0)


def js_divergence(logits_a: Tensor, logits_b: Tensor, temperature: float = 2.0) -> Tensor:
    pa = torch.softmax(logits_a / temperature, dim=1)
    pb = torch.softmax(logits_b / temperature, dim=1)
    m = 0.5 * (pa + pb)
    kl_a = F.kl_div(torch.log(m.clamp_min(1e-12)), pa, reduction="batchmean")
    kl_b = F.kl_div(torch.log(m.clamp_min(1e-12)), pb, reduction="batchmean")
    return 0.5 * (kl_a + kl_b)


def branch_agreement_loss(
    branch_logits: Iterable[Tensor],
    final_logits: Tensor,
    temperature: float = 2.0,
) -> Tensor:
    """Jensen-Shannon alignment between each branch hypothesis and fused posterior (Eq. 27)."""
    losses = [js_divergence(branch, final_logits.detach(), temperature) for branch in branch_logits]
    if not losses:
        return final_logits.new_zeros(())
    return torch.stack(losses).mean()


def branch_diversity_loss(branch_descriptors: Iterable[Tensor], eps: float = 1e-6) -> Tensor:
    """Diversity regulariser on centred pre-classifier branch descriptors (Eq. 28)."""
    descs: List[Tensor] = list(branch_descriptors)
    if len(descs) < 2:
        return descs[0].new_zeros(()) if descs else torch.tensor(0.0)
    stacked = torch.stack(descs, dim=0)  # (3, B, D)
    centred = stacked - stacked.mean(dim=0, keepdim=True)
    losses = []
    num_branches = centred.size(0)
    for b in range(num_branches):
        for q in range(b + 1, num_branches):
            db = centred[b]
            dq = centred[q]
            denom = db.norm(p=2, dim=1) * dq.norm(p=2, dim=1) + eps
            cos = (db * dq).sum(dim=1) / denom
            losses.append(cos.pow(2).mean())
    return torch.stack(losses).mean()


class CAVSLoss(nn.Module):
    """Combined hierarchical training objective for CAVS-Net."""

    def __init__(
        self,
        class_weights: Optional[Tensor] = None,
        lambda_con: float = 0.10,
        lambda_agr: float = 0.20,
        lambda_div: float = 0.05,
        temperature: float = 0.10,
        agreement_temperature: float = 2.0,
        category_aware_supcon: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights if class_weights is not None else None)
        self.lambda_con = lambda_con
        self.lambda_agr = lambda_agr
        self.lambda_div = lambda_div
        self.contrastive = SupervisedContrastiveLoss(
            temperature=temperature,
            category_aware=category_aware_supcon,
        )
        self.agreement_temperature = agreement_temperature

    def forward(
        self,
        logits: Tensor,
        labels: Tensor,
        descriptor: Tensor,
        branch_logits: Iterable[Tensor],
        branch_descriptors: Optional[Iterable[Tensor]] = None,
        categories: Optional[Tensor] = None,
        soft_targets: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        if soft_targets is not None:
            log_probs = F.log_softmax(logits, dim=1)
            if self.class_weights is not None:
                ce = -(soft_targets * log_probs * self.class_weights.unsqueeze(0)).sum(dim=1).mean()
            else:
                ce = -(soft_targets * log_probs).sum(dim=1).mean()
        else:
            ce = F.cross_entropy(logits, labels, weight=self.class_weights)
        con = self.contrastive(descriptor, labels, categories=categories) if self.lambda_con > 0 else ce.new_zeros(())
        agr = (
            branch_agreement_loss(branch_logits, logits, self.agreement_temperature)
            if self.lambda_agr > 0
            else ce.new_zeros(())
        )
        div_inputs = branch_descriptors if branch_descriptors is not None else branch_logits
        div = branch_diversity_loss(div_inputs) if self.lambda_div > 0 else ce.new_zeros(())
        total = ce + self.lambda_con * con + self.lambda_agr * agr + self.lambda_div * div
        return {
            "loss": total,
            "ce": ce.detach(),
            "contrastive": con.detach(),
            "agreement": agr.detach(),
            "diversity": div.detach(),
        }
