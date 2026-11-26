"""Dataset and split utilities for CFP-52 and public FGVC manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


BINARY_LABEL_MAP = {"genuine": 0, "counterfeit": 1}
METADATA_COLUMNS = (
    "path",
    "category",
    "brand",
    "item_id",
    "view_type",
    "working_distance",
    "illumination",
    "background",
    "device_group",
    "timestamp_bucket",
    "operator_code",
)


def _parse_label(raw_label) -> int:
    if isinstance(raw_label, (int, np.integer)):
        return int(raw_label)
    text = str(raw_label).strip().lower()
    if text in BINARY_LABEL_MAP:
        return BINARY_LABEL_MAP[text]
    try:
        return int(float(text))
    except ValueError as exc:
        raise ValueError(f"Unsupported label value: {raw_label}") from exc


def build_transform(
    image_size: int = 448,
    train: bool = True,
    resize_size: Optional[int] = None,
    use_randaugment: bool = True,
):
    """Build standard preprocessing and augmentation transforms.

    Resizes the shorter side to 512 pixels for 448x448 crops; applies random
    448x448 crop, small-angle rotation, colour jitter, RandAugment, and random
    erasing during training (disabling horizontal flip by default to preserve
    readable packaging text and asymmetric marks).
    """
    short_side = resize_size or int(round(image_size * 512 / 448))
    if train:
        ops = [
            transforms.Resize(short_side),
            transforms.RandomCrop(image_size),
            transforms.RandomRotation(8),
            transforms.RandomApply([transforms.ColorJitter(0.25, 0.25, 0.18, 0.05)], p=0.65),
        ]
        if use_randaugment:
            ops.append(transforms.RandAugment(num_ops=2, magnitude=7))
        ops.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.20, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
            ]
        )
        return transforms.Compose(ops)
    return transforms.Compose(
        [
            transforms.Resize(short_side),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


class CFP52Dataset(Dataset):
    """Read CFP-52 or public FGVC images from a CSV split manifest.

    Required columns are ``path`` and ``label``. Optional metadata columns
    (``category``, ``brand``, ``item_id``, ``view_type``, ``device_group``,
    ``background``, ``timestamp_bucket``, etc.) are preserved for evaluation
    and category-aware contrastive training.
    """

    def __init__(
        self,
        root: str | Path,
        split_csv: str | Path,
        transform: Optional[Callable] = None,
    ) -> None:
        self.root = Path(root)
        self.table = pd.read_csv(split_csv)
        if "path" not in self.table or "label" not in self.table:
            raise ValueError("Split CSV must contain at least 'path' and 'label' columns.")
        self.transform = transform
        self.labels = [_parse_label(v) for v in self.table["label"].tolist()]
        if "category" in self.table:
            unique_cats = sorted(self.table["category"].astype(str).unique().tolist())
            self.category_to_idx = {c: i for i, c in enumerate(unique_cats)}
            self.category_ids = [self.category_to_idx[str(c)] for c in self.table["category"].tolist()]
        else:
            self.category_to_idx = {}
            self.category_ids = [-1] * len(self.table)

    def class_weights(self, num_classes: int) -> torch.Tensor:
        """Compute class-balanced weights w_k = N / (K * N_k) (Eq. 25)."""
        counts = np.bincount(np.asarray(self.labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
        total = float(len(self.labels))
        weights = np.where(counts > 0, total / (num_classes * np.maximum(counts, 1.0)), 1.0)
        return torch.tensor(weights, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int):
        row = self.table.iloc[index]
        image_path = self.root / str(row["path"])
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = self.labels[index]
        meta = {col: str(row.get(col, "")) for col in METADATA_COLUMNS}
        meta["category_id"] = int(self.category_ids[index])
        return image, int(label), meta


def make_loader(
    root: str | Path,
    split_csv: str | Path,
    image_size: int,
    train: bool,
    batch_size: int,
    workers: int,
    resize_size: Optional[int] = None,
    use_randaugment: bool = True,
):
    from torch.utils.data import DataLoader

    dataset = CFP52Dataset(
        root,
        split_csv,
        transform=build_transform(
            image_size=image_size,
            train=train,
            resize_size=resize_size,
            use_randaugment=use_randaugment,
        ),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=True,
        drop_last=train,
    )
