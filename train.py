"""Train CAVS-Net on CFP-52 or a compatible split manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from cfp52.data import make_loader
from cfp52.losses import CAVSLoss
from cfp52.metrics import binary_metrics, expected_calibration_error, multiclass_metrics
from cfp52.models import build_model
from cfp52.utils import load_config, save_checkpoint, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CAVS-Net.")
    parser.add_argument("--config", default="configs/cfp52.yaml")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int) -> dict[str, float]:
    model.eval()
    labels, probs, preds = [], [], []
    for images, target, _ in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        posterior = torch.softmax(logits, dim=1).detach().cpu()
        preds.extend(posterior.argmax(dim=1).numpy().tolist())
        if num_classes == 2:
            probs.extend(posterior[:, 1].numpy().tolist())
        labels.extend(target.numpy().tolist())
    if num_classes == 2:
        metrics = binary_metrics(labels, probs)
        metrics["ece"] = expected_calibration_error(labels, probs)
        return metrics
    return multiclass_metrics(labels, preds)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(config.get("seed", 42))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_loader = make_loader(
        config["data"]["root"],
        config["data"]["train_csv"],
        config["data"]["image_size"],
        True,
        config["train"]["batch_size"],
        config["train"]["workers"],
    )
    val_loader = make_loader(
        config["data"]["root"],
        config["data"]["val_csv"],
        config["data"]["image_size"],
        False,
        config["train"]["batch_size"],
        config["train"]["workers"],
    )
    model = build_model(
        num_classes=config["model"]["num_classes"],
        backbone=config["model"]["backbone"],
        pretrained=config["model"]["pretrained"],
        fusion_ch=config["model"]["fusion_ch"],
        dropout=config["model"]["dropout"],
    ).to(device)
    criterion = CAVSLoss(
        lambda_con=config["loss"]["lambda_con"],
        lambda_agr=config["loss"]["lambda_agr"],
        lambda_div=config["loss"]["lambda_div"],
        temperature=config["loss"]["temperature"],
        agreement_temperature=config["loss"]["agreement_temperature"],
    )
    optimizer = AdamW(
        model.parameters(),
        lr=config["train"]["lr"],
        weight_decay=config["train"]["weight_decay"],
    )
    warmup = LinearLR(optimizer, start_factor=0.05, total_iters=config["train"]["warmup_epochs"])
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=config["train"]["epochs"] - config["train"]["warmup_epochs"],
        eta_min=config["train"]["min_lr"],
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[config["train"]["warmup_epochs"]],
    )
    scaler = GradScaler(enabled=config["train"].get("amp", True) and device.type == "cuda")
    best_f1 = -np.inf
    output_dir = Path(config["train"]["output_dir"])

    for epoch in range(config["train"]["epochs"]):
        model.train()
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}")
        for images, target, _ in progress:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                out = model(images, return_dict=True)
                losses = criterion(out.logits, target, out.descriptor, out.branch_logits)
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["train"]["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            progress.set_postfix(loss=float(losses["loss"].detach().cpu()))
        scheduler.step()
        metrics = evaluate(model, val_loader, device, config["model"]["num_classes"])
        print({"epoch": epoch + 1, **metrics})
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            save_checkpoint(output_dir / "best_cavsnet.pth", model, optimizer, epoch + 1, best_f1, config)


if __name__ == "__main__":
    main()
