"""Evaluate a CAVS-Net checkpoint on a split manifest."""

from __future__ import annotations

import argparse

import torch
from tqdm import tqdm

from cfp52.data import make_loader
from cfp52.metrics import binary_metrics, expected_calibration_error, multiclass_metrics
from cfp52.models import build_model
from cfp52.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint.")
    parser.add_argument("--config", default="configs/cfp52.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split-csv", default=None)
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
    loader = make_loader(
        config["data"]["root"],
        args.split_csv or config["data"]["test_csv"],
        config["data"]["image_size"],
        False,
        config["train"]["batch_size"],
        config["train"]["workers"],
    )
    labels, probs, preds = [], [], []
    with torch.no_grad():
        for images, target, _ in tqdm(loader, desc="test"):
            images = images.to(device, non_blocking=True)
            posterior = torch.softmax(model(images), dim=1).cpu()
            labels.extend(target.numpy().tolist())
            preds.extend(posterior.argmax(dim=1).numpy().tolist())
            if config["model"]["num_classes"] == 2:
                probs.extend(posterior[:, 1].numpy().tolist())
    if config["model"]["num_classes"] == 2:
        metrics = binary_metrics(labels, probs)
        metrics["ece"] = expected_calibration_error(labels, probs)
    else:
        metrics = multiclass_metrics(labels, preds)
    print(metrics)


if __name__ == "__main__":
    main()
