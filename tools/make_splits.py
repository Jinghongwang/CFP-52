"""Create item-disjoint, acquisition-disjoint, brand-disjoint, and category-disjoint splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import KFold, train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build CFP-52 split CSV manifests.")
    parser.add_argument("--metadata", required=True, help="CSV with path,label,category,item_id columns.")
    parser.add_argument("--out", default="data/CFP-52/splits")
    parser.add_argument(
        "--mode",
        default="item_disjoint",
        choices=[
            "item_disjoint",
            "device_disjoint",
            "session_disjoint",
            "background_disjoint",
            "brand_disjoint",
            "category_disjoint",
        ],
        help="Partition protocol for dataset splitting.",
    )
    parser.add_argument("--heldout-group", default=None, help="Group value held out for test in group-disjoint modes.")
    parser.add_argument("--folds", type=int, default=5, help="Number of folds for category_disjoint mode.")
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


def write_splits(df: pd.DataFrame, out: Path, split_map: dict[str, pd.DataFrame]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, subset in split_map.items():
        subset.to_csv(out / f"{name}.csv", index=False)
        n_items = subset["item_id"].nunique() if "item_id" in subset else len(subset)
        print(f"{name}: {len(subset)} images, {n_items} items")


def build_item_disjoint(df: pd.DataFrame, val_size: float, test_size: float, seed: int) -> dict[str, pd.DataFrame]:
    items = item_table(df)
    stratify = items["category"].astype(str) + "_" + items["label"].astype(str)
    train_items, temp_items = train_test_split(
        items["item_id"],
        test_size=val_size + test_size,
        random_state=seed,
        stratify=stratify,
    )
    temp = items[items["item_id"].isin(temp_items)]
    temp_stratify = temp["category"].astype(str) + "_" + temp["label"].astype(str)
    val_ratio = val_size / (val_size + test_size)
    val_items, test_items = train_test_split(
        temp["item_id"],
        test_size=1.0 - val_ratio,
        random_state=seed,
        stratify=temp_stratify,
    )
    return {
        "train": df[df["item_id"].isin(set(train_items))],
        "val": df[df["item_id"].isin(set(val_items))],
        "test": df[df["item_id"].isin(set(test_items))],
    }


def build_group_disjoint(
    df: pd.DataFrame,
    group_col: str,
    heldout_group: str | None,
    val_size: float,
    seed: int,
) -> dict[str, pd.DataFrame]:
    if group_col not in df.columns:
        raise ValueError(f"Column '{group_col}' is required for this split mode.")
    groups = sorted(df[group_col].dropna().astype(str).unique().tolist())
    if len(groups) < 2:
        raise ValueError(f"Need at least 2 unique values in '{group_col}', found {len(groups)}.")
    heldout = str(heldout_group) if heldout_group is not None else groups[-1]
    test_df = df[df[group_col].astype(str) == heldout]
    rem_df = df[df[group_col].astype(str) != heldout]
    # Keep remaining train/val item-disjoint
    rem_items = item_table(rem_df)
    train_items, val_items = train_test_split(
        rem_items["item_id"],
        test_size=val_size,
        random_state=seed,
        stratify=rem_items["label"].astype(str),
    )
    return {
        "train": rem_df[rem_df["item_id"].isin(set(train_items))],
        "val": rem_df[rem_df["item_id"].isin(set(val_items))],
        "test": test_df,
    }


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.metadata)
    out = Path(args.out)

    if args.mode == "item_disjoint":
        splits = build_item_disjoint(df, args.val_size, args.test_size, args.seed)
        write_splits(df, out, splits)
    elif args.mode in {"device_disjoint", "session_disjoint", "background_disjoint", "brand_disjoint"}:
        col_map = {
            "device_disjoint": "device_group",
            "session_disjoint": "timestamp_bucket",
            "background_disjoint": "background",
            "brand_disjoint": "brand",
        }
        splits = build_group_disjoint(df, col_map[args.mode], args.heldout_group, args.val_size, args.seed)
        write_splits(df, out / args.mode, splits)
    elif args.mode == "category_disjoint":
        cats = sorted(df["category"].astype(str).unique().tolist())
        kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        for fold, (train_idx, test_idx) in enumerate(kf.split(cats), start=1):
            test_cats = {cats[i] for i in test_idx}
            test_df = df[df["category"].astype(str).isin(test_cats)]
            rem_df = df[~df["category"].astype(str).isin(test_cats)]
            rem_items = item_table(rem_df)
            train_items, val_items = train_test_split(
                rem_items["item_id"],
                test_size=args.val_size,
                random_state=args.seed + fold,
                stratify=rem_items["label"].astype(str),
            )
            fold_splits = {
                "train": rem_df[rem_df["item_id"].isin(set(train_items))],
                "val": rem_df[rem_df["item_id"].isin(set(val_items))],
                "test": test_df,
            }
            print(f"--- Fold {fold}/{args.folds} ({len(test_cats)} held-out categories) ---")
            write_splits(df, out / f"category_disjoint_fold{fold}", fold_splits)


if __name__ == "__main__":
    main()
