"""CAVS-Net for fine-grained counterfeit product recognition.

Core architectural components:

* CCIM aligns shallow forensic detail with deeper product context via spatial
  token attention (STAM), reciprocal cross-level gating, and competitive
  softmax channel arbitration (CAM).
* MSPM preserves complementary receptive fields via Res2Net-inspired parallel
  channel splits with (7, 7, 5, 3) kernels and coordinate-style bidirectional
  axial recalibration (BRAM).
* VSDM converts the fused hierarchy into global and ASPP-style dilated scale
  hypotheses modulated by parameter-free SimAM spatial energy attention.
* The weight-adaptive prediction head performs sample-dependent logit fusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _make_divisible(value: int, divisor: int = 4) -> int:
    return int((value + divisor - 1) // divisor * divisor)


class ConvBNAct(nn.Sequential):
    """Convolution, batch normalisation, and GELU activation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        padding = dilation * (kernel_size // 2)
        layers: List[nn.Module] = [
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            layers.append(nn.GELU())
        super().__init__(*layers)


class SpatialTokenAttention(nn.Module):
    """Spatial token attention (STAM) used inside CCIM (Eqs. 3--4).

    Computes channel-wise average and maximum descriptors, predicts a 7x7
    spatial gate, and applies a residual gated update so subtle evidence is
    preserved even when the initial spatial gate is uncertain.
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        gate = self.spatial_gate(torch.cat([avg_map, max_map], dim=1))
        return x * gate + x


class CCIM(nn.Module):
    """Cross-Contextual Interaction Module (Eqs. 3--9).

    Low- and high-level features are projected to a shared channel width and
    refined by STAM. Reciprocal 1x1 cross-context gates are then inferred from
    the opposite level (Eqs. 5--6), concatenated and compressed via a 3x3
    convolution (Eq. 7), and reweighted by competitive softmax channel
    arbitration (Eqs. 8--9).
    """

    def __init__(self, low_ch: int, high_ch: int, out_ch: int) -> None:
        super().__init__()
        self.low_proj = ConvBNAct(low_ch, out_ch, kernel_size=1)
        self.high_proj = ConvBNAct(high_ch, out_ch, kernel_size=1)
        self.low_stam = SpatialTokenAttention(kernel_size=7)
        self.high_stam = SpatialTokenAttention(kernel_size=7)
        # Reciprocal cross-context gates inferred from the opposite level (Eqs. 5--6)
        self.gate_low = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Sigmoid(),
        )
        self.gate_high = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Sigmoid(),
        )
        self.fuse = ConvBNAct(out_ch * 2, out_ch, kernel_size=3)
        hidden = max(out_ch // 4, 16)
        self.channel_mlp = nn.Sequential(
            nn.Linear(out_ch, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_ch * 2),
        )
        self.out = ConvBNAct(out_ch * 2, out_ch, kernel_size=3, act=False)

    def forward(self, low: Tensor, high: Tensor) -> Tensor:
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        low_tilde = self.low_stam(self.low_proj(low))
        high_tilde = self.high_stam(self.high_proj(high))
        # Eq. (5): deep semantics gate shallow detail; Eq. (6): shallow structure gates deep map
        low_gated = low_tilde * self.gate_low(high_tilde)
        high_gated = high_tilde * self.gate_high(low_tilde)
        fused = self.fuse(torch.cat([low_gated, high_gated], dim=1))
        pooled = F.adaptive_avg_pool2d(fused, 1).flatten(1)
        weights = self.channel_mlp(pooled).view(pooled.size(0), 2, -1, 1, 1)
        weights = torch.softmax(weights, dim=1)
        mixed = torch.cat([weights[:, 0] * low_gated, weights[:, 1] * high_gated], dim=1)
        return self.out(mixed) + fused


class BidirectionalAxialRecalibration(nn.Module):
    """Bidirectional axial recalibration module (BRAM, Eqs. 13--16)."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
        )
        self.to_h = nn.Conv2d(hidden, channels, kernel_size=1)
        self.to_w = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        _, _, h, w = x.shape
        pool_h = x.mean(dim=3, keepdim=True)
        pool_w = x.mean(dim=2, keepdim=True).transpose(2, 3)
        joint = torch.cat([pool_h, pool_w], dim=2)
        joint = self.bottleneck(joint)
        gate_h, gate_w = torch.split(joint, [h, w], dim=2)
        gate_w = gate_w.transpose(2, 3)
        gate_h = torch.sigmoid(self.to_h(gate_h))
        gate_w = torch.sigmoid(self.to_w(gate_w))
        return x * gate_h * gate_w


class MSPM(nn.Module):
    """Multi-Scale Parallel-Split Module (Eqs. 10--16)."""

    def __init__(self, channels: int, kernels: Sequence[int] = (7, 7, 5, 3)) -> None:
        super().__init__()
        channels = _make_divisible(channels, len(kernels))
        split_ch = channels // len(kernels)
        self.branches = nn.ModuleList(
            ConvBNAct(split_ch, split_ch, kernel_size=k) for k in kernels
        )
        self.fuse = ConvBNAct(channels, channels, kernel_size=1)
        self.bram = BidirectionalAxialRecalibration(channels)

    def forward(self, x: Tensor) -> Tensor:
        parts = torch.chunk(x, len(self.branches), dim=1)
        parts = [branch(part) for branch, part in zip(self.branches, parts)]
        y = self.fuse(torch.cat(parts, dim=1))
        return self.bram(y) + x


class EnergyAttention(nn.Module):
    """Parameter-free SimAM spatial energy modulation used in VSDM (Eqs. 20--21)."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        mu = x.mean(dim=(2, 3), keepdim=True)
        var = (x - mu).pow(2).mean(dim=(2, 3), keepdim=True)
        energy = (x - mu).pow(2) / (4.0 * (var + self.eps)) + 0.5
        return x * torch.sigmoid(energy)


class VSDM(nn.Module):
    """View-Scale Discriminant Module and weight-adaptive head (Eqs. 17--24)."""

    def __init__(
        self,
        in_ch: int,
        num_classes: int = 2,
        dilations: Sequence[int] = (6, 12, 18),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        global_ch = in_ch // 2
        scale_ch = in_ch - global_ch
        self.global_ch = global_ch
        self.global_norm = nn.LayerNorm(global_ch)
        self.global_drop = nn.Dropout(dropout)
        self.global_fc = nn.Linear(global_ch, num_classes)

        self.dilated = nn.ModuleList(
            ConvBNAct(scale_ch, scale_ch, kernel_size=3, dilation=d) for d in dilations
        )
        self.scale_fuse = ConvBNAct(scale_ch * len(dilations), scale_ch, kernel_size=1)
        self.energy = EnergyAttention()

        self.avg_norm = nn.LayerNorm(scale_ch)
        self.avg_drop = nn.Dropout(dropout)
        self.avg_fc = nn.Linear(scale_ch, num_classes)

        self.max_norm = nn.LayerNorm(scale_ch)
        self.max_drop = nn.Dropout(dropout)
        self.max_fc = nn.Linear(scale_ch, num_classes)

        self.adaptive_gate = nn.Sequential(
            nn.Linear(in_ch, max(in_ch // 4, 32)),
            nn.GELU(),
            nn.Linear(max(in_ch // 4, 32), 3),
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, List[Tensor], List[Tensor], Tensor, Tensor]:
        global_feat, scale_feat = torch.split(x, [self.global_ch, x.size(1) - self.global_ch], dim=1)
        d1 = self.global_norm(F.adaptive_avg_pool2d(global_feat, 1).flatten(1))
        p1 = self.global_fc(self.global_drop(d1))

        q = torch.cat([branch(scale_feat) for branch in self.dilated], dim=1)
        q = self.energy(self.scale_fuse(q))

        d2 = self.avg_norm(F.adaptive_avg_pool2d(q, 1).flatten(1))
        p2 = self.avg_fc(self.avg_drop(d2))

        d3 = self.max_norm(F.adaptive_max_pool2d(q, 1).flatten(1))
        p3 = self.max_fc(self.max_drop(d3))

        descriptor = F.adaptive_avg_pool2d(x, 1).flatten(1)
        alpha = torch.softmax(self.adaptive_gate(descriptor), dim=1)
        stacked = torch.stack([p1, p2, p3], dim=1)
        logits = (stacked * alpha.unsqueeze(-1)).sum(dim=1)
        return logits, [p1, p2, p3], [d1, d2, d3], alpha, descriptor


class SimpleEncoder(nn.Module):
    """Fallback four-stage residual-style encoder when timm is unavailable."""

    def __init__(self, widths: Sequence[int] = (64, 128, 256, 512)) -> None:
        super().__init__()
        self.out_channels = list(widths)
        in_ch = 3
        stages = []
        for width in widths:
            stages.append(
                nn.Sequential(
                    ConvBNAct(in_ch, width, kernel_size=3, stride=2),
                    ConvBNAct(width, width, kernel_size=3),
                    ConvBNAct(width, width, kernel_size=3),
                )
            )
            in_ch = width
        self.stages = nn.ModuleList(stages)

    def forward(self, x: Tensor) -> List[Tensor]:
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats


def build_encoder(name: str = "resnet50", pretrained: bool = True) -> Tuple[nn.Module, List[int]]:
    try:
        import timm

        encoder = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4))
        channels = list(encoder.feature_info.channels())
        return encoder, channels
    except Exception:
        encoder = SimpleEncoder()
        return encoder, encoder.out_channels


@dataclass
class CAVSOutput:
    logits: Tensor
    branch_logits: List[Tensor]
    branch_descriptors: List[Tensor]
    alpha: Tensor
    descriptor: Tensor


class CAVSNet(nn.Module):
    """Contextual Alignment and View-Scale Discrimination Network."""

    def __init__(
        self,
        num_classes: int = 2,
        backbone: str = "resnet50",
        pretrained: bool = True,
        fusion_ch: int = 128,
        dropout: float = 0.1,
        mspm_kernels: Sequence[int] = (7, 7, 5, 3),
        vsdm_dilations: Sequence[int] = (6, 12, 18),
    ) -> None:
        super().__init__()
        self.encoder, channels = build_encoder(backbone, pretrained)
        self.ccim = nn.ModuleList(
            CCIM(channels[i], channels[i + 1], fusion_ch) for i in range(3)
        )
        self.mspm = nn.ModuleList(MSPM(fusion_ch, kernels=mspm_kernels) for _ in range(3))
        self.stage4 = ConvBNAct(channels[-1], fusion_ch, kernel_size=1)
        self.stage_proj = nn.ModuleList(ConvBNAct(fusion_ch, fusion_ch, kernel_size=1) for _ in range(4))
        self.vsdm = VSDM(
            fusion_ch * 4,
            num_classes=num_classes,
            dilations=vsdm_dilations,
            dropout=dropout,
        )
        self._init_new_modules()

    def _init_new_modules(self) -> None:
        """Initialise only newly introduced modules, preserving pretrained encoder weights."""
        new_blocks = [self.ccim, self.mspm, self.stage4, self.stage_proj, self.vsdm]
        for block in new_blocks:
            for module in block.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.trunc_normal_(module.weight, std=0.02)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Linear):
                    nn.init.trunc_normal_(module.weight, std=0.02)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(self, x: Tensor, return_dict: bool = False):
        feats = self.encoder(x)
        stage_maps: List[Tensor] = []
        for i in range(3):
            aligned = self.ccim[i](feats[i], feats[i + 1])
            stage_maps.append(self.mspm[i](aligned))
        stage_maps.append(self.stage4(feats[-1]))
        target_size = stage_maps[0].shape[-2:]
        projected = []
        for proj, fmap in zip(self.stage_proj, stage_maps):
            fmap = F.interpolate(fmap, size=target_size, mode="bilinear", align_corners=False)
            projected.append(proj(fmap))
        fused = torch.cat(projected, dim=1)
        logits, branch_logits, branch_descriptors, alpha, descriptor = self.vsdm(fused)
        if return_dict:
            return CAVSOutput(logits, branch_logits, branch_descriptors, alpha, descriptor)
        return logits


def build_model(
    num_classes: int = 2,
    backbone: str = "resnet50",
    pretrained: bool = True,
    fusion_ch: int = 128,
    dropout: float = 0.1,
    mspm_kernels: Sequence[int] = (7, 7, 5, 3),
    vsdm_dilations: Sequence[int] = (6, 12, 18),
) -> CAVSNet:
    return CAVSNet(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=pretrained,
        fusion_ch=fusion_ch,
        dropout=dropout,
        mspm_kernels=mspm_kernels,
        vsdm_dilations=vsdm_dilations,
    )


if __name__ == "__main__":
    model = build_model(num_classes=2, pretrained=False, fusion_ch=64)
    sample = torch.randn(2, 3, 224, 224)
    out = model(sample, return_dict=True)
    print(
        out.logits.shape,
        [p.shape for p in out.branch_logits],
        [d.shape for d in out.branch_descriptors],
        out.alpha.shape,
    )
