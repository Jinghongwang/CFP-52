"""Dataset and split utilities for CFP-52 style manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


LABEL_MAP = {"genuine": 0, "counterfeit": 1, "0": 0, "1": 1, 0: 0, 1: 1}


def build_transform(image_size: int = 448, train: bool = True):
    if train:
        return transforms.Compose(
            [
                transforms.Resize(image_size + 64),
                transforms.RandomResizedCrop(image_size, scale=(0.72, 1.0), ratio=(0.85, 1.15)),
                transforms.RandomApply([transforms.ColorJitter(0.25, 0.25, 0.18, 0.05)], p=0.65),
                transforms.RandomRotation(8),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.20, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


class CFP52Dataset(Dataset):
    """Read CFP-52 images from a CSV split manifest.

    Required columns are ``path`` and ``label``. Optional columns such as
    ``category``, ``item_id`` and ``view_type`` are returned as metadata.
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

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int):
        row = self.table.iloc[index]
        image_path = self.root / str(row["path"])
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        raw_label = row["label"]
        label = LABEL_MAP.get(raw_label, LABEL_MAP.get(str(raw_label).lower()))
        if label is None:
            raise ValueError(f"Unsupported label value: {raw_label}")
        meta = {
            "path": str(row["path"]),
            "category": str(row.get("category", "")),
            "item_id": str(row.get("item_id", "")),
            "view_type": str(row.get("view_type", "")),
        }
        return image, int(label), meta


def make_loader(
    root: str | Path,
    split_csv: str | Path,
    image_size: int,
    train: bool,
    batch_size: int,
    workers: int,
):
    from torch.utils.data import DataLoader

    dataset = CFP52Dataset(root, split_csv, transform=build_transform(image_size, train))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=True,
        drop_last=train,
    )
