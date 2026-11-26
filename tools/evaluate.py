"""Evaluate a CAVS-Net checkpoint with optional item-level bootstrap CIs and alpha diagnostics."""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from cfp52.data import make_loader
from cfp52.metrics import (
    binary_metrics,
    expected_calibration_error,
    item_level_bootstrap_ci,
    multiclass_metrics,
    summarize_alpha_weights,
)
from cfp52.models import build_model
from cfp52.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a CAVS-Net checkpoint.")
    parser.add_argument("--config", default="configs/cfp52.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split-csv", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap replicates (0 to disable).")
    parser.add_argument("--alpha-stats", action="store_true", help="Report adaptive branch-weight diagnostics.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    num_classes = config["model"]["num_classes"]
    model = build_model(
        num_classes=num_classes,
        backbone=config["model"]["backbone"],
        pretrained=False,
        fusion_ch=config["model"]["fusion_ch"],
        dropout=config["model"]["dropout"],
        mspm_kernels=tuple(config["model"].get("mspm_kernels", (7, 7, 5, 3))),
        vsdm_dilations=tuple(config["model"].get("vsdm_dilations", (6, 12, 18))),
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
        resize_size=config["data"].get("resize_size", 512),
        use_randaugment=False,
    )
    labels, probs, preds, item_ids, view_types = [], [], [], [], []
    branch_preds_all, alphas_all = [], []
    with torch.no_grad():
        for images, target, meta in tqdm(loader, desc="test"):
            images = images.to(device, non_blocking=True)
            out = model(images, return_dict=True)
            posterior = torch.softmax(out.logits, dim=1).cpu()
            labels.extend(target.numpy().tolist())
            preds.extend(posterior.argmax(dim=1).numpy().tolist())
            item_ids.extend(meta.get("item_id", [""] * len(target)))
            view_types.extend(meta.get("view_type", [""] * len(target)))
            if num_classes == 2:
                probs.extend(posterior[:, 1].numpy().tolist())
            b_preds = torch.stack([p.argmax(dim=1) for p in out.branch_logits], dim=1).cpu().numpy()
            branch_preds_all.append(b_preds)
            alphas_all.append(out.alpha.cpu().numpy())

    if num_classes == 2:
        metrics = binary_metrics(labels, probs)
        metrics["ece"] = expected_calibration_error(labels, probs)
    else:
        metrics = multiclass_metrics(labels, preds)

    if args.bootstrap > 0:
        has_items = all(bool(i) for i in item_ids)
        unit_ids = item_ids if has_items else [str(i) for i in range(len(labels))]
        metrics["bootstrap_95ci"] = item_level_bootstrap_ci(
            labels, preds, unit_ids, n_replicates=args.bootstrap, seed=config.get("seed", 42)
        )

    # Per-acquisition-stratum accuracy when view_type metadata is available
    grouped = defaultdict(list)
    for lbl, pred, vt in zip(labels, preds, view_types):
        if vt:
            grouped[vt].append(int(lbl == pred))
    if grouped:
        metrics["per_view_acc"] = {k: float(np.mean(v)) for k, v in sorted(grouped.items())}
        metrics["worst_condition_acc"] = float(min(metrics["per_view_acc"].values()))

    if args.alpha_stats:
        bp = np.concatenate(branch_preds_all, axis=0)
        alphas = np.concatenate(alphas_all, axis=0)
        metrics["alpha_diagnostics"] = summarize_alpha_weights(labels, bp, alphas)

    print(metrics)


if __name__ == "__main__":
    main()
