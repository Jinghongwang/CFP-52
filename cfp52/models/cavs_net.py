"""CAVS-Net for fine-grained counterfeit product recognition.

The implementation follows the manuscript modules:

* CCIM aligns shallow forensic detail with deeper product context.
* MSPM preserves complementary receptive fields with parallel channel splits.
* VSDM converts fused hierarchy features into three view-scale hypotheses.
* The prediction head aggregates hypotheses with sample-adaptive reliability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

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
    """Lightweight spatial token recalibration used inside CCIM.

    The module avoids quadratic token attention at high spatial resolution. A
    depthwise token mixer captures local manufacturing traces, while pooled
    channel descriptors provide the spatial gate used by CCIM.
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.token_mixer = nn.Sequential(
            ConvBNAct(channels, channels, kernel_size=3, groups=channels),
            ConvBNAct(channels, channels, kernel_size=1),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, hidden, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        mixed = self.token_mixer(x)
        avg_map = mixed.mean(dim=1, keepdim=True)
        max_map = mixed.amax(dim=1, keepdim=True)
        gate = self.spatial_gate(torch.cat([avg_map, max_map], dim=1))
        return mixed * gate + x


class CCIM(nn.Module):
    """Cross-Contextual Interaction Module.

    Low- and high-level features are first projected to a common channel width.
    Reciprocal gates then let high-level product semantics select plausible
    shallow detail and shallow spatial evidence preserve precise high-level
    responses.
    """

    def __init__(self, low_ch: int, high_ch: int, out_ch: int) -> None:
        super().__init__()
        self.low_proj = ConvBNAct(low_ch, out_ch, kernel_size=1)
        self.high_proj = ConvBNAct(high_ch, out_ch, kernel_size=1)
        self.low_stam = SpatialTokenAttention(out_ch)
        self.high_stam = SpatialTokenAttention(out_ch)
        self.gate_low = nn.Sequential(
            ConvBNAct(out_ch * 2, out_ch, kernel_size=3),
            nn.Conv2d(out_ch, out_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.gate_high = nn.Sequential(
            ConvBNAct(out_ch * 2, out_ch, kernel_size=3),
            nn.Conv2d(out_ch, out_ch, kernel_size=1),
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
        low = self.low_stam(self.low_proj(low))
        high = self.high_stam(self.high_proj(high))
        pair = torch.cat([low, high], dim=1)
        low_gated = low * self.gate_low(pair)
        high_gated = high * self.gate_high(pair)
        fused = self.fuse(torch.cat([low_gated, high_gated], dim=1))
        pooled = F.adaptive_avg_pool2d(fused, 1).flatten(1)
        weights = self.channel_mlp(pooled).view(pooled.size(0), 2, -1, 1, 1)
        weights = torch.softmax(weights, dim=1)
        mixed = torch.cat([weights[:, 0] * low_gated, weights[:, 1] * high_gated], dim=1)
        return self.out(mixed) + fused


class BidirectionalAxialRecalibration(nn.Module):
    """Coordinate-style recalibration for horizontal and vertical evidence."""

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
    """Multi-Scale Parallel-Split Module."""

    def __init__(self, channels: int, kernels: Sequence[int] = (7, 7, 5, 3)) -> None:
        super().__init__()
        channels = _make_divisible(channels, len(kernels))
        split_ch = channels // len(kernels)
        self.pre = ConvBNAct(channels, channels, kernel_size=1)
        self.branches = nn.ModuleList(
            ConvBNAct(split_ch, split_ch, kernel_size=k) for k in kernels
        )
        self.fuse = ConvBNAct(channels, channels, kernel_size=1)
        self.bram = BidirectionalAxialRecalibration(channels)

    def forward(self, x: Tensor) -> Tensor:
        y = self.pre(x)
        parts = torch.chunk(y, len(self.branches), dim=1)
        parts = [branch(part) for branch, part in zip(self.branches, parts)]
        y = self.fuse(torch.cat(parts, dim=1))
        return self.bram(y) + x


class EnergyAttention(nn.Module):
    """Hyperparameter-free spatial energy attention used in VSDM."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        mu = x.mean(dim=(2, 3), keepdim=True)
        var = (x - mu).pow(2).mean(dim=(2, 3), keepdim=True)
        energy = (x - mu).pow(2) / (4.0 * (var + self.eps)) + 0.5
        return x * torch.sigmoid(energy)


class VSDM(nn.Module):
    """View-Scale Discriminant Module."""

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
        self.global_head = nn.Sequential(
            nn.LayerNorm(global_ch),
            nn.Dropout(dropout),
            nn.Linear(global_ch, num_classes),
        )
        self.dilated = nn.ModuleList(
            ConvBNAct(scale_ch, scale_ch, kernel_size=3, dilation=d) for d in dilations
        )
        self.scale_fuse = ConvBNAct(scale_ch * len(dilations), scale_ch, kernel_size=1)
        self.energy = EnergyAttention()
        self.avg_head = nn.Sequential(
            nn.LayerNorm(scale_ch),
            nn.Dropout(dropout),
            nn.Linear(scale_ch, num_classes),
        )
        self.max_head = nn.Sequential(
            nn.LayerNorm(scale_ch),
            nn.Dropout(dropout),
            nn.Linear(scale_ch, num_classes),
        )
        self.reliability = nn.Sequential(
            nn.Linear(in_ch, max(in_ch // 4, 32)),
            nn.GELU(),
            nn.Linear(max(in_ch // 4, 32), 3),
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, List[Tensor], Tensor, Tensor]:
        global_feat, scale_feat = torch.split(x, [self.global_ch, x.size(1) - self.global_ch], dim=1)
        p1 = self.global_head(F.adaptive_avg_pool2d(global_feat, 1).flatten(1))
        q = torch.cat([branch(scale_feat) for branch in self.dilated], dim=1)
        q = self.energy(self.scale_fuse(q))
        p2 = self.avg_head(F.adaptive_avg_pool2d(q, 1).flatten(1))
        p3 = self.max_head(F.adaptive_max_pool2d(q, 1).flatten(1))
        descriptor = F.adaptive_avg_pool2d(x, 1).flatten(1)
        alpha = torch.softmax(self.reliability(descriptor), dim=1)
        stacked = torch.stack([p1, p2, p3], dim=1)
        logits = (stacked * alpha.unsqueeze(-1)).sum(dim=1)
        return logits, [p1, p2, p3], alpha, descriptor


class SimpleEncoder(nn.Module):
    """Fallback encoder for environments without timm."""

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
    ) -> None:
        super().__init__()
        self.encoder, channels = build_encoder(backbone, pretrained)
        self.ccim = nn.ModuleList(
            CCIM(channels[i], channels[i + 1], fusion_ch) for i in range(3)
        )
        self.mspm = nn.ModuleList(MSPM(fusion_ch) for _ in range(3))
        self.stage4 = ConvBNAct(channels[-1], fusion_ch, kernel_size=1)
        self.stage_proj = nn.ModuleList(ConvBNAct(fusion_ch, fusion_ch, kernel_size=1) for _ in range(4))
        self.vsdm = VSDM(fusion_ch * 4, num_classes=num_classes, dropout=dropout)
        self._init_new_modules()

    def _init_new_modules(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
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
        logits, branch_logits, alpha, descriptor = self.vsdm(fused)
        if return_dict:
            return CAVSOutput(logits, branch_logits, alpha, descriptor)
        return logits


def build_model(
    num_classes: int = 2,
    backbone: str = "resnet50",
    pretrained: bool = True,
    fusion_ch: int = 128,
    dropout: float = 0.1,
) -> CAVSNet:
    return CAVSNet(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=pretrained,
        fusion_ch=fusion_ch,
        dropout=dropout,
    )


if __name__ == "__main__":
    model = build_model(num_classes=2, pretrained=False, fusion_ch=64)
    sample = torch.randn(2, 3, 224, 224)
    out = model(sample, return_dict=True)
    print(out.logits.shape, [p.shape for p in out.branch_logits], out.alpha.shape)
