"""Train CAVS-Net on CFP-52 or a compatible fine-grained split manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
    parser.add_argument("--seed", type=int, default=None, help="Override config random seed.")
    return parser.parse_args()


def apply_mixup(images: torch.Tensor, target: torch.Tensor, num_classes: int, alpha: float):
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1.0 - lam) * images[index]
    y_a = F.one_hot(target, num_classes=num_classes).float()
    y_b = F.one_hot(target[index], num_classes=num_classes).float()
    soft_targets = lam * y_a + (1.0 - lam) * y_b
    return mixed, soft_targets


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
    seed = args.seed if args.seed is not None else config.get("seed", 42)
    seed_everything(seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    resize_size = config["data"].get("resize_size", 512)
    use_randaugment = config["data"].get("randaugment", True)
    train_loader = make_loader(
        config["data"]["root"],
        config["data"]["train_csv"],
        config["data"]["image_size"],
        True,
        config["train"]["batch_size"],
        config["train"]["workers"],
        resize_size=resize_size,
        use_randaugment=use_randaugment,
    )
    val_loader = make_loader(
        config["data"]["root"],
        config["data"]["val_csv"],
        config["data"]["image_size"],
        False,
        config["train"]["batch_size"],
        config["train"]["workers"],
        resize_size=resize_size,
        use_randaugment=False,
    )

    num_classes = config["model"]["num_classes"]
    model = build_model(
        num_classes=num_classes,
        backbone=config["model"]["backbone"],
        pretrained=config["model"]["pretrained"],
        fusion_ch=config["model"]["fusion_ch"],
        dropout=config["model"]["dropout"],
        mspm_kernels=tuple(config["model"].get("mspm_kernels", (7, 7, 5, 3))),
        vsdm_dilations=tuple(config["model"].get("vsdm_dilations", (6, 12, 18))),
    ).to(device)

    use_class_weights = config["loss"].get("class_balanced", True)
    class_weights = train_loader.dataset.class_weights(num_classes) if use_class_weights else None
    category_aware = config["loss"].get("category_aware_supcon", False)
    criterion = CAVSLoss(
        class_weights=class_weights,
        lambda_con=config["loss"]["lambda_con"],
        lambda_agr=config["loss"]["lambda_agr"],
        lambda_div=config["loss"]["lambda_div"],
        temperature=config["loss"]["temperature"],
        agreement_temperature=config["loss"]["agreement_temperature"],
        category_aware_supcon=category_aware,
    ).to(device)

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
    mixup_alpha = float(config["train"].get("mixup_alpha", 0.2))
    mixup_prob = float(config["train"].get("mixup_prob", 0.5))
    best_f1 = -np.inf
    output_dir = Path(config["train"]["output_dir"])

    for epoch in range(config["train"]["epochs"]):
        model.train()
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}")
        for images, target, meta in progress:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            categories = meta["category_id"].to(device, non_blocking=True) if "category_id" in meta else None

            soft_targets = None
            if mixup_alpha > 0 and np.random.rand() < mixup_prob:
                images, soft_targets = apply_mixup(images, target, num_classes, mixup_alpha)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                out = model(images, return_dict=True)
                losses = criterion(
                    out.logits,
                    target,
                    out.descriptor,
                    out.branch_logits,
                    branch_descriptors=out.branch_descriptors,
                    categories=categories,
                    soft_targets=soft_targets,
                )
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["train"]["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            progress.set_postfix(loss=float(losses["loss"].detach().cpu()))
        scheduler.step()
        metrics = evaluate(model, val_loader, device, num_classes)
        print({"epoch": epoch + 1, **metrics})
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            save_checkpoint(output_dir / "best_cavsnet.pth", model, optimizer, epoch + 1, best_f1, config)


if __name__ == "__main__":
    main()
