"""Run single-image inference with a trained CAVS-Net checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from cfp52.data import build_transform
from cfp52.models import build_model
from cfp52.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer genuine/counterfeit probability.")
    parser.add_argument("--config", default="configs/cfp52.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_model(
        num_classes=config["model"]["num_classes"],
        backbone=config["model"]["backbone"],
        pretrained=False,
        fusion_ch=config["model"]["fusion_ch"],
        dropout=config["model"]["dropout"],
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    transform = build_transform(config["data"]["image_size"], train=False)
    with Image.open(Path(args.image)) as img:
        image = transform(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(image)
        prob = torch.softmax(logits, dim=1)[0, 1].item()
    print({"counterfeit_probability": prob, "prediction": "counterfeit" if prob >= 0.5 else "genuine"})


if __name__ == "__main__":
    main()
