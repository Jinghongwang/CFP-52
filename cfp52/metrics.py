"""Evaluation metrics, calibration, and physical-item-level bootstrap inference."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score


def multiclass_metrics(labels, predictions) -> dict[str, float]:
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
    }


def binary_metrics(labels, probabilities, threshold: float = 0.5) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    preds = (probabilities >= threshold).astype(int)
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    out = {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "nll": float(log_loss(labels, clipped, labels=[0, 1])),
    }
    if len(np.unique(labels)) == 2:
        out["auroc"] = float(roc_auc_score(labels, probabilities))
    return out


def expected_calibration_error(labels, probabilities, bins: int = 15) -> float:
    """Expected calibration error with M equal-width bins (Eq. 32)."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    preds = (probabilities >= 0.5).astype(int)
    conf = np.maximum(probabilities, 1.0 - probabilities)
    correct = (preds == labels).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if not np.any(mask):
            continue
        ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def item_level_bootstrap_ci(
    labels: Sequence[int],
    predictions: Sequence[int],
    item_ids: Sequence[str],
    n_replicates: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Stratified physical-item-level bootstrap 95% confidence interval for accuracy."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    preds_arr = np.asarray(predictions, dtype=np.int64)
    items_arr = np.asarray(item_ids, dtype=object)

    # Group image indices by physical item and stratify by item-level majority label
    unique_items = np.unique(items_arr)
    item_to_indices: Dict[object, np.ndarray] = {}
    stratum_items: Dict[int, list] = {}
    for item in unique_items:
        idx = np.where(items_arr == item)[0]
        item_to_indices[item] = idx
        lbl = int(labels_arr[idx[0]])
        stratum_items.setdefault(lbl, []).append(item)

    rng = np.random.default_rng(seed)
    scores = np.empty(n_replicates, dtype=np.float64)
    for r in range(n_replicates):
        sampled_indices = []
        for lbl, grp in stratum_items.items():
            chosen = rng.choice(grp, size=len(grp), replace=True)
            for it in chosen:
                sampled_indices.append(item_to_indices[it])
        all_idx = np.concatenate(sampled_indices)
        scores[r] = float((preds_arr[all_idx] == labels_arr[all_idx]).mean())

    lo = float(np.quantile(scores, alpha / 2.0))
    hi = float(np.quantile(scores, 1.0 - alpha / 2.0))
    return {"mean": float(scores.mean()), "ci_low": lo, "ci_high": hi}


def paired_item_bootstrap_test(
    labels: Sequence[int],
    preds_a: Sequence[int],
    preds_b: Sequence[int],
    item_ids: Sequence[str],
    n_replicates: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired physical-item-level bootstrap difference CI and two-sided p-value."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    a_arr = np.asarray(preds_a, dtype=np.int64)
    b_arr = np.asarray(preds_b, dtype=np.int64)
    items_arr = np.asarray(item_ids, dtype=object)

    unique_items = np.unique(items_arr)
    item_to_indices = {item: np.where(items_arr == item)[0] for item in unique_items}
    stratum_items: Dict[int, list] = {}
    for item, idx in item_to_indices.items():
        stratum_items.setdefault(int(labels_arr[idx[0]]), []).append(item)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_replicates, dtype=np.float64)
    for r in range(n_replicates):
        sampled_indices = []
        for grp in stratum_items.values():
            chosen = rng.choice(grp, size=len(grp), replace=True)
            for it in chosen:
                sampled_indices.append(item_to_indices[it])
        all_idx = np.concatenate(sampled_indices)
        acc_a = (a_arr[all_idx] == labels_arr[all_idx]).mean()
        acc_b = (b_arr[all_idx] == labels_arr[all_idx]).mean()
        diffs[r] = float(acc_a - acc_b)

    obs_diff = float((a_arr == labels_arr).mean() - (b_arr == labels_arr).mean())
    lo = float(np.quantile(diffs, alpha / 2.0))
    hi = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    p_val = float(2.0 * min((diffs <= 0.0).mean(), (diffs >= 0.0).mean()))
    return {"delta": obs_diff, "ci_low": lo, "ci_high": hi, "p_value": min(1.0, p_val)}


def summarize_alpha_weights(
    labels: Sequence[int],
    branch_preds: Sequence[Sequence[int]],
    alphas: np.ndarray,
) -> dict[str, float]:
    """Summarise mean adaptive weights and highest- vs. lowest-weighted branch accuracy."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    bp = np.asarray(branch_preds, dtype=np.int64)  # (N, 3)
    alphas_arr = np.asarray(alphas, dtype=np.float64)  # (N, 3)
    max_idx = alphas_arr.argmax(axis=1)
    min_idx = alphas_arr.argmin(axis=1)
    rows = np.arange(len(labels_arr))
    return {
        "alpha_1": float(alphas_arr[:, 0].mean()),
        "alpha_2": float(alphas_arr[:, 1].mean()),
        "alpha_3": float(alphas_arr[:, 2].mean()),
        "acc_branch_1": float((bp[:, 0] == labels_arr).mean()),
        "acc_branch_2": float((bp[:, 1] == labels_arr).mean()),
        "acc_branch_3": float((bp[:, 2] == labels_arr).mean()),
        "acc_max_alpha": float((bp[rows, max_idx] == labels_arr).mean()),
        "acc_min_alpha": float((bp[rows, min_idx] == labels_arr).mean()),
    }
