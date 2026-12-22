"""Pixel metrics within the RoI include accuracy, sensitivity, specificity, precision, Dice, IoU, and AUC.

Compute AUC in NumPy via the Mann-Whitney U statistic using average ranks for ties.
"""

import numpy as np


THRESHOLD = 0.5


def binarize(prob):
    """Apply the same decision rule during validation, full-image testing, and visualization."""
    if not np.isfinite(prob).all():
        raise ValueError("Model probabilities contain NaN or infinite values")
    return np.asarray(prob) >= THRESHOLD


def auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute binary AUC for 0/1 labels. Return NaN when only one class is present."""
    y_true = y_true.astype(bool)
    n_pos, n_neg = int(y_true.sum()), int((~y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    # Average ranks for tied scores without looping over individual pixels in Python.
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1, len(order)]
    midranks = (boundaries[:-1] + boundaries[1:] + 1) / 2.0
    ranks = np.repeat(midranks, np.diff(boundaries))
    rank_sum_pos = ranks[y_true[order]].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_metrics(prob, pred, gt, mask=None, with_auc=True) -> dict:
    """Compute metrics from the confusion matrix.

    Args:
        prob: Probabilities of any shape, flattened internally.
        pred: Binary predictions with the same shape as prob.
        gt: Binary ground truth.
        mask: Boolean array selecting pixels to score. None includes all pixels.
    """
    prob = np.asarray(prob).reshape(-1).astype(np.float64)
    pred = np.asarray(pred).reshape(-1) > 0.5
    gt = np.asarray(gt).reshape(-1) > 0.5
    if mask is not None:
        m = np.asarray(mask).reshape(-1).astype(bool)
        prob, pred, gt = prob[m], pred[m], gt[m]

    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum())

    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    se = tp / max(tp + fn, 1)          # sensitivity / recall
    sp = tn / max(tn + fp, 1)          # specificity
    precision = tp / max(tp + fp, 1)
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)

    out = {"acc": acc, "sensitivity": se, "specificity": sp,
           "precision": precision, "dice": dice, "iou": iou}
    if with_auc:
        out["auc"] = auc_score(gt.astype(np.int8), prob)
    return out


def summarize(rows: list) -> dict:
    """Average per-case metrics and skip NaN values."""
    keys = rows[0].keys() if rows else []
    out = {}
    for k in keys:
        if k in ("case", "dataset"):
            continue
        vals = [r[k] for r in rows
                if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)
                and np.isfinite(r[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out
