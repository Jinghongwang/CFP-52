"""Loss functions used by CAVS-Net."""

from __future__ import annotations

from typing import Iterable, List, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class SupervisedContrastiveLoss(nn.Module):
    """Supervised contrastive loss over batch descriptors."""

    def __init__(self, temperature: float = 0.10) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, features: Tensor, labels: Tensor) -> Tensor:
        if features.size(0) <= 1:
            return features.new_zeros(())
        features = F.normalize(features, dim=1)
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(features.device)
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
    return 0.5 * (kl_a + kl_b) * (temperature**2)


def branch_agreement_loss(
    branch_logits: Iterable[Tensor],
    final_logits: Tensor,
    temperature: float = 2.0,
) -> Tensor:
    losses = [js_divergence(branch, final_logits.detach(), temperature) for branch in branch_logits]
    if not losses:
        return final_logits.new_zeros(())
    return torch.stack(losses).mean()


def branch_diversity_loss(branch_logits: Iterable[Tensor]) -> Tensor:
    descriptors: List[Tensor] = []
    for logits in branch_logits:
        centred = logits - logits.mean(dim=0, keepdim=True)
        descriptors.append(F.normalize(centred, dim=0))
    if len(descriptors) < 2:
        return descriptors[0].new_zeros(()) if descriptors else torch.tensor(0.0)
    losses = []
    for i in range(len(descriptors)):
        for j in range(i + 1, len(descriptors)):
            corr = (descriptors[i] * descriptors[j]).sum(dim=0).mean()
            losses.append(corr.pow(2))
    return torch.stack(losses).mean()


class CAVSLoss(nn.Module):
    """Combined objective from the manuscript."""

    def __init__(
        self,
        class_weights: Optional[Tensor] = None,
        lambda_con: float = 0.10,
        lambda_agr: float = 0.20,
        lambda_div: float = 0.05,
        temperature: float = 0.10,
        agreement_temperature: float = 2.0,
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights if class_weights is not None else None)
        self.lambda_con = lambda_con
        self.lambda_agr = lambda_agr
        self.lambda_div = lambda_div
        self.contrastive = SupervisedContrastiveLoss(temperature)
        self.agreement_temperature = agreement_temperature

    def forward(
        self,
        logits: Tensor,
        labels: Tensor,
        descriptor: Tensor,
        branch_logits: Iterable[Tensor],
    ) -> dict[str, Tensor]:
        ce = F.cross_entropy(logits, labels, weight=self.class_weights)
        con = self.contrastive(descriptor, labels)
        agr = branch_agreement_loss(branch_logits, logits, self.agreement_temperature)
        div = branch_diversity_loss(branch_logits)
        total = ce + self.lambda_con * con + self.lambda_agr * agr + self.lambda_div * div
        return {
            "loss": total,
            "ce": ce.detach(),
            "contrastive": con.detach(),
            "agreement": agr.detach(),
            "diversity": div.detach(),
        }
