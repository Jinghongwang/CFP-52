"""Create item-disjoint train/validation/test manifests."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build item-disjoint CFP-52 split CSV files.")
    parser.add_argument("--metadata", required=True, help="CSV with path,label,category,item_id columns.")
    parser.add_argument("--out", default="data/CFP-52/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.175)
    parser.add_argument("--test-size", type=float, default=0.175)
    return parser.parse_args()


def item_table(df: pd.DataFrame) -> pd.DataFrame:
    required = {"path", "label", "category", "item_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df.groupby("item_id", as_index=False).agg(label=("label", "first"), category=("category", "first"))


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.metadata)
    items = item_table(df)
    stratify = items["category"].astype(str) + "_" + items["label"].astype(str)
    train_items, temp_items = train_test_split(
        items["item_id"],
        test_size=args.val_size + args.test_size,
        random_state=args.seed,
        stratify=stratify,
    )
    temp = items[items["item_id"].isin(temp_items)]
    temp_stratify = temp["category"].astype(str) + "_" + temp["label"].astype(str)
    val_ratio = args.val_size / (args.val_size + args.test_size)
    val_items, test_items = train_test_split(
        temp["item_id"],
        test_size=1.0 - val_ratio,
        random_state=args.seed,
        stratify=temp_stratify,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, ids in {"train": train_items, "val": val_items, "test": test_items}.items():
        split = df[df["item_id"].isin(set(ids))]
        split.to_csv(out / f"{name}.csv", index=False)
        print(name, len(split), "images", split["item_id"].nunique(), "items")


if __name__ == "__main__":
    main()
