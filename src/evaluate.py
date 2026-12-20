import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

THRESH_GRID = np.round(np.arange(0.05, 0.7001, 0.001), 4)


def compute_f1_curve_fast(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray = THRESH_GRID,
) -> np.ndarray:
    """Exact vectorized F1 over threshold grid using bin counts (y_pred = probs >= t)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n_grid = len(thresholds)

    # bin b means p satisfies thresholds[0..b-1] (p >= thresholds[j] iff b >= j + 1)
    bins = np.searchsorted(thresholds, p, side="right")
    bin_all = np.bincount(bins, minlength=n_grid + 1)
    bin_pos = np.bincount(bins, weights=y, minlength=n_grid + 1)

    pred_pos = np.cumsum(bin_all[::-1])[::-1][1:]
    tp = np.cumsum(bin_pos[::-1])[::-1][1:]
    total_pos = float(y.sum())

    denom = pred_pos + total_pos
    f1 = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1e-12), 0.0)
    return f1


def best_threshold_on_subset(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray = THRESH_GRID,
) -> tuple[float, float]:
    f1_curve = compute_f1_curve_fast(y_true, probs, thresholds)
    best_f1 = float(np.max(f1_curve))
    best_idxs = np.flatnonzero(np.isclose(f1_curve, best_f1, atol=1e-12))
    best_idx = int(best_idxs[len(best_idxs) // 2])
    return float(thresholds[best_idx]), best_f1


def bootstrap_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray = THRESH_GRID,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, np.ndarray]:
    """
    Exact multinomial bootstrap over (bin, y) joint cells.
    Mathematically identical to drawing N rows with replacement n_boot times.
    Selects the threshold maximizing mean bootstrap F1 across a stable plateau.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y)
    n_grid = len(thresholds)
    n_bins = n_grid + 1

    bins = np.searchsorted(thresholds, p, side="right")
    joint_idx = bins * 2 + y  # 0..2*n_bins - 1
    counts = np.bincount(joint_idx, minlength=2 * n_bins).astype(np.float64)
    cell_probs = counts / float(n)

    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, cell_probs, size=n_boot)  # (n_boot, 2 * n_bins)
    c0 = draws[:, 0::2]  # (n_boot, n_bins)
    c1 = draws[:, 1::2]  # (n_boot, n_bins)
    c_all = c0 + c1

    pred_pos = np.cumsum(c_all[:, ::-1], axis=1)[:, ::-1][:, 1:]
    tp = np.cumsum(c1[:, ::-1], axis=1)[:, ::-1][:, 1:]
    total_pos = c1.sum(axis=1, keepdims=True)

    denom = pred_pos + total_pos
    f1_mat = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1e-12), 0.0)
    mean_f1 = f1_mat.mean(axis=0)

    best_mean_f1 = float(np.max(mean_f1))
    best_idxs = np.flatnonzero(np.isclose(mean_f1, best_mean_f1, atol=1e-12))
    best_idx = int(best_idxs[len(best_idxs) // 2])
    return float(thresholds[best_idx]), best_mean_f1, mean_f1


def evaluate_oof(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    folds: np.ndarray,
    test_probs: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Strict metric-separation evaluation:
    - Primary selection metrics: Binary Log-Loss, PR-AUC, ROC-AUC on probabilities.
    - Hard-class F1 evaluated strictly via nested K-fold threshold optimization.
    - Deployment threshold chosen via exact bootstrap mean F1 maximization.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(oof_probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    f = np.asarray(folds, dtype=np.int64)

    ll = float(log_loss(y, p))
    roc = float(roc_auc_score(y, p))
    pr = float(average_precision_score(y, p))
    f1_05 = float(f1_score(y, (p >= 0.5).astype(np.int64), zero_division=0))
    _, oof_f1_global = best_threshold_on_subset(y, p)

    unique_folds = np.unique(f)
    nested_preds = np.zeros_like(y)
    fold_f1s = []
    fold_thresholds = []
    for k in unique_folds:
        tr_mask = f != k
        va_mask = f == k
        t_k, _ = best_threshold_on_subset(y[tr_mask], p[tr_mask])
        va_pred = (p[va_mask] >= t_k).astype(np.int64)
        nested_preds[va_mask] = va_pred
        fold_thresholds.append(t_k)
        fold_f1s.append(float(f1_score(y[va_mask], va_pred, zero_division=0)))

    nested_f1 = float(f1_score(y, nested_preds, zero_division=0))
    nested_prec = float(precision_score(y, nested_preds, zero_division=0))
    nested_rec = float(recall_score(y, nested_preds, zero_division=0))
    nested_acc = float(accuracy_score(y, nested_preds))
    oof_pos_rate = float(nested_preds.mean())

    boot_t, boot_f1_mean, _ = bootstrap_threshold(y, p, n_boot=n_boot, seed=seed)
    test_pos_rate = float((np.asarray(test_probs) >= boot_t).mean()) if test_probs is not None else np.nan

    return {
        "log_loss": ll,
        "roc_auc": roc,
        "pr_auc": pr,
        "f1_at_05": f1_05,
        "oof_f1_global": oof_f1_global,
        "nested_oof_f1": nested_f1,
        "nested_f1_std": float(np.std(fold_f1s, ddof=1)) if len(fold_f1s) > 1 else 0.0,
        "nested_thresh_mean": float(np.mean(fold_thresholds)),
        "nested_thresh_std": float(np.std(fold_thresholds, ddof=1)) if len(fold_thresholds) > 1 else 0.0,
        "bootstrap_thresh": boot_t,
        "bootstrap_f1_mean": boot_f1_mean,
        "precision_nested": nested_prec,
        "recall_nested": nested_rec,
        "accuracy_nested": nested_acc,
        "oof_pos_rate": oof_pos_rate,
        "test_pos_rate": test_pos_rate,
        "fold_thresholds": fold_thresholds,
        "fold_f1s": fold_f1s,
    }


def _self_test() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=5000)
    p = rng.uniform(0, 1, size=5000)
    curve = compute_f1_curve_fast(y, p)
    for idx in (0, 100, 250, 450, len(THRESH_GRID) - 1):
        t = THRESH_GRID[idx]
        ref = f1_score(y, (p >= t).astype(int), zero_division=0)
        assert abs(curve[idx] - ref) < 1e-12, f"Mismatch at {t}: {curve[idx]} vs {ref}"
    print("evaluate.py self-test PASSED (bit-exact vs sklearn f1_score).")


if __name__ == "__main__":
    _self_test()
