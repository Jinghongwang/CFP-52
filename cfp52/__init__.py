"""Reference implementation for CFP-52 and CAVS-Net."""

from .models.cavs_net import CAVSNet, build_model

__all__ = ["CAVSNet", "build_model"]
