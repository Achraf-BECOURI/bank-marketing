from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from evaluate import THRESH_GRID, best_threshold_on_subset, evaluate_oof
from feature_engineering import build_fold_features
from utils import (
    OOF_DIR,
    OUTPUTS_DIR,
    SEED,
    TARGET_COL,
    TEST_PRED_DIR,
    ensure_dirs,
    load_data,
    load_folds,
    log_validation_result,
    save_json,
    save_predictions,
    set_global_seed,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

CLIP_EPS = 1e-6
ENSEMBLE_PREFIXES = ("ensemble_", "ens_", "full100_")


def clip_probs(p: np.ndarray, eps: float = CLIP_EPS) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def safe_logit(p: np.ndarray, eps: float = CLIP_EPS) -> np.ndarray:
    pc = clip_probs(p, eps=eps)
    return np.log(pc / (1.0 - pc))


def safe_sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def compute_threshold_rules_summary(y: np.ndarray, probs: np.ndarray, folds: np.ndarray) -> dict:
    """Compute nested CV F1 and 3 threshold rules (t_cv, t_pi, t_avg) quickly."""
    t_cv_full, f1_full = best_threshold_on_subset(y, probs)
    t_pi_full = float(f1_full / 2.0)
    t_avg_full = float(0.5 * (t_cv_full + t_pi_full))
    return {
        "t_cv": round(t_cv_full, 4),
        "t_pi": round(t_pi_full, 4),
        "t_avg": round(t_avg_full, 4),
    }


def inventory_models(y: np.ndarray, folds: np.ndarray) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Step 1: Inventory every saved model pair (models/oof/<name>.npy & models/test/<name>.npy),
    verify shapes (50000 / 20000), check NaNs/infs, and rebuild a clean CV summary.
    """
    oof_files = {p.stem: p for p in sorted(OOF_DIR.glob("*.npy")) if not p.stem.startswith(ENSEMBLE_PREFIXES)}
    test_files = {p.stem: p for p in sorted(TEST_PRED_DIR.glob("*.npy")) if not p.stem.startswith(ENSEMBLE_PREFIXES)}

    only_oof = sorted(set(oof_files) - set(test_files))
    only_test = sorted(set(test_files) - set(oof_files))
    if only_oof:
        print(f"WARNING: OOF files without matching test files: {only_oof}")
    if only_test:
        print(f"WARNING: Test files without matching OOF files: {only_test}")

    # Load existing metadata from validation_results.csv if available
    meta_map: dict[str, dict] = {}
    val_csv = OUTPUTS_DIR / "validation_results.csv"
    if val_csv.exists():
        vdf = pd.read_csv(val_csv)
        for _, r in vdf.iterrows():
            meta_map[str(r["run_name"])] = {
                "phase": str(r.get("phase", "")),
                "model_family": str(r.get("model_family", "")),
                "feature_set": str(r.get("feature_set", "")),
                "n_features": int(r["n_features"]) if pd.notna(r.get("n_features")) else -1,
                "notes": str(r.get("notes", "")),
            }

    common_names = sorted(set(oof_files) & set(test_files))
    rows = []
    oof_dict: dict[str, np.ndarray] = {}
    test_dict: dict[str, np.ndarray] = {}
    base_rate = float(y.mean())

    for name in common_names:
        oof = np.load(oof_files[name])
        tst = np.load(test_files[name])

        ok_shape = (oof.shape == (50000,)) and (tst.shape == (20000,))
        ok_finite = bool(np.all(np.isfinite(oof)) and np.all(np.isfinite(tst)))
        ok_range = bool((oof.min() >= 0.0) and (oof.max() <= 1.0) and (tst.min() >= 0.0) and (tst.max() <= 1.0))

        if not (ok_shape and ok_finite and ok_range):
            print(
                f"INVALID MODEL PAIR [{name}]: shape=({oof.shape}, {tst.shape}), "
                f"finite={ok_finite}, range=[{oof.min():.4f},{oof.max():.4f}] / [{tst.min():.4f},{tst.max():.4f}]"
            )
            continue

        oof = oof.astype(np.float64)
        tst = tst.astype(np.float64)
        oof_dict[name] = oof
        test_dict[name] = tst

        ev = evaluate_oof(y, oof, folds, test_probs=tst, n_boot=200, seed=SEED)
        brier = float(brier_score_loss(y, clip_probs(oof)))
        ece = expected_calibration_error(y, oof, n_bins=15)
        rules = compute_threshold_rules_summary(y, oof, folds)
        meta = meta_map.get(name, {})

        rows.append(
            {
                "run_name": name,
                "phase": meta.get("phase", "unknown"),
                "model_family": meta.get("model_family", "unknown"),
                "feature_set": meta.get("feature_set", "unknown"),
                "n_features": meta.get("n_features", -1),
                "log_loss": round(ev["log_loss"], 6),
                "brier_score": round(brier, 6),
                "pr_auc": round(ev["pr_auc"], 6),
                "roc_auc": round(ev["roc_auc"], 6),
                "f1_at_05": round(ev["f1_at_05"], 6),
                "oof_f1_global": round(ev["oof_f1_global"], 6),
                "nested_oof_f1": round(ev["nested_oof_f1"], 6),
                "nested_f1_std": round(ev["nested_f1_std"], 6),
                "t_cv": rules["t_cv"],
                "t_pi": rules["t_pi"],
                "t_avg": rules["t_avg"],
                "mean_oof_prob": round(float(oof.mean()), 6),
                "mean_prob_diff": round(float(oof.mean() - base_rate), 6),
                "mean_test_prob": round(float(tst.mean()), 6),
                "ece_15": round(ece, 6),
                "notes": meta.get("notes", ""),
            }
        )

    inv_df = pd.DataFrame(rows).sort_values("log_loss", ascending=True).reset_index(drop=True)
    return inv_df, oof_dict, test_dict


def plot_correlation_heatmaps(
    spearman_df: pd.DataFrame,
    pearson_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save side-by-side Spearman & Pearson OOF correlation heatmaps (dpi=150, Agg)."""
    labels = list(spearman_df.columns)
    n = len(labels)
    fig_w = max(14.0, 0.95 * n + 6.0)
    fig_h = max(6.8, 0.48 * n + 2.5)
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h), dpi=150)

    vmin = min(float(spearman_df.values.min()), float(pearson_df.values.min()), 0.85)
    vmin = max(0.70, np.floor(vmin * 20.0) / 20.0)

    for ax, mat_df, title in [
        (axes[0], spearman_df, "OOF Probability Spearman Correlation"),
        (axes[1], pearson_df, "OOF Probability Pearson Correlation"),
    ]:
        vals = mat_df.values
        im = ax.imshow(vals, cmap="YlGnBu", vmin=vmin, vmax=1.0, aspect="auto")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

        mid = vmin + 0.58 * (1.0 - vmin)
        font_sz = 7.0 if n <= 16 else 6.0
        for i in range(n):
            for j in range(n):
                v = vals[i, j]
                color = "white" if v >= mid else "#111111"
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", color=color, fontsize=font_sz)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "Phase 5 Diversity Audit: OOF Prediction Correlation Matrix (Sorted by CV Log-Loss)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fit_slsqp_simplex(
    X_mat: np.ndarray,
    y: np.ndarray,
    mode: str = "prob",
) -> np.ndarray:
    """
    Convex SLSQP optimization with exact analytical gradient:
      - mode='prob':  minimize log_loss(y, X_mat @ w)
      - mode='logit': minimize log_loss(y, sigmoid(X_mat @ w))
    subject to w >= 0, sum(w) = 1.
    """
    n, m = X_mat.shape
    y_f = y.astype(np.float64)

    if mode == "prob":
        def obj_and_grad(w: np.ndarray):
            p = np.clip(X_mat @ w, 1e-12, 1.0 - 1e-12)
            loss = -float(np.mean(y_f * np.log(p) + (1.0 - y_f) * np.log(1.0 - p)))
            dL_dp = (p - y_f) / (n * p * (1.0 - p))
            grad = X_mat.T @ dL_dp
            return loss, grad
    elif mode == "logit":
        def obj_and_grad(w: np.ndarray):
            z = np.clip(X_mat @ w, -40.0, 40.0)
            loss = float(np.mean(np.logaddexp(0.0, z) - y_f * z))
            p = safe_sigmoid(z)
            grad = (X_mat.T @ (p - y_f)) / float(n)
            return loss, grad
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Evaluate individual losses for smart warm start
    indiv_losses = [obj_and_grad(np.eye(m)[j])[0] for j in range(m)]
    best_j = int(np.argmin(indiv_losses))

    starts = [np.full(m, 1.0 / m, dtype=np.float64)]
    w_warm = np.full(m, 0.25 / max(m - 1, 1), dtype=np.float64)
    w_warm[best_j] = 0.75 if m > 1 else 1.0
    starts.append(w_warm)

    bounds = [(0.0, 1.0)] * m
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(m)}]

    best_res = None
    for w0 in starts:
        res = minimize(
            obj_and_grad,
            w0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    w_opt = np.clip(best_res.x, 0.0, 1.0)
    w_opt = w_opt / np.sum(w_opt)
    return w_opt


def nested_cv_prob_blend(
    names: list[str],
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
) -> dict:
    P_oof = np.column_stack([clip_probs(oof_dict[n]) for n in names])
    P_test = np.column_stack([clip_probs(test_dict[n]) for n in names])

    oof_ens = np.zeros(len(y), dtype=np.float64)
    fold_weights = []
    for k in range(5):
        tr = folds != k
        va = folds == k
        w_k = fit_slsqp_simplex(P_oof[tr], y[tr], mode="prob")
        oof_ens[va] = P_oof[va] @ w_k
        fold_weights.append(w_k)

    fold_weights_arr = np.asarray(fold_weights, dtype=np.float64)
    w_mean = fold_weights_arr.mean(axis=0)
    w_mean = w_mean / w_mean.sum()
    test_ens = P_test @ w_mean

    return {
        "strategy": "prob_slsqp",
        "models": list(names),
        "oof": oof_ens,
        "test": test_ens,
        "weights_mean": w_mean.tolist(),
        "weights_std": fold_weights_arr.std(axis=0, ddof=1).tolist(),
        "fold_weights": fold_weights_arr.tolist(),
    }


def nested_cv_logit_blend(
    names: list[str],
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
) -> dict:
    Z_oof = np.column_stack([safe_logit(oof_dict[n]) for n in names])
    Z_test = np.column_stack([safe_logit(test_dict[n]) for n in names])

    oof_ens = np.zeros(len(y), dtype=np.float64)
    fold_weights = []
    for k in range(5):
        tr = folds != k
        va = folds == k
        w_k = fit_slsqp_simplex(Z_oof[tr], y[tr], mode="logit")
        oof_ens[va] = safe_sigmoid(Z_oof[va] @ w_k)
        fold_weights.append(w_k)

    fold_weights_arr = np.asarray(fold_weights, dtype=np.float64)
    w_mean = fold_weights_arr.mean(axis=0)
    w_mean = w_mean / w_mean.sum()
    test_ens = safe_sigmoid(Z_test @ w_mean)

    return {
        "strategy": "logit_slsqp",
        "models": list(names),
        "oof": oof_ens,
        "test": test_ens,
        "weights_mean": w_mean.tolist(),
        "weights_std": fold_weights_arr.std(axis=0, ddof=1).tolist(),
        "fold_weights": fold_weights_arr.tolist(),
    }


def nested_cv_equal_blend(
    names: list[str],
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray],
    strategy_name: str = "equal_prob",
) -> dict:
    P_oof = np.column_stack([clip_probs(oof_dict[n]) for n in names])
    P_test = np.column_stack([clip_probs(test_dict[n]) for n in names])
    w = np.full(len(names), 1.0 / len(names), dtype=np.float64)
    return {
        "strategy": strategy_name,
        "models": list(names),
        "oof": P_oof @ w,
        "test": P_test @ w,
        "weights_mean": w.tolist(),
        "weights_std": [0.0] * len(names),
        "fold_weights": [w.tolist()] * 5,
    }


def _build_meta_features(
    names: list[str],
    pred_dict: dict[str, np.ndarray],
    add_disagreement: bool = True,
) -> tuple[np.ndarray, list[str]]:
    P = np.column_stack([clip_probs(pred_dict[n]) for n in names])
    Z = np.column_stack([safe_logit(pred_dict[n]) for n in names])
    feat_names = [f"logit_{n}" for n in names]
    if add_disagreement:
        p_std = np.std(P, axis=1, keepdims=True)
        p_rng = np.max(P, axis=1, keepdims=True) - np.min(P, axis=1, keepdims=True)
        X = np.hstack([Z, p_std, p_rng])
        feat_names.extend(["prob_std", "prob_range"])
    else:
        X = Z
    return X, feat_names


def nested_cv_meta_lr_stacker(
    names: list[str],
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
    add_disagreement: bool = True,
    strategy_name: str = "meta_lr_stacker",
) -> dict:
    """
    Level-2 regularized Logistic Regression meta-stacker trained strictly via nested CV:
    - For outer fold k, tune C via inner 4-fold StratifiedKFold on folds != k minimizing log-loss.
    - Fit StandardScaler + LogisticRegression(C=best_C) on folds != k, predict folds == k.
    - Average fold model linear weights (in raw meta-feature space) for test inference.
    """
    X_oof, feat_names = _build_meta_features(names, oof_dict, add_disagreement=add_disagreement)
    X_test, _ = _build_meta_features(names, test_dict, add_disagreement=add_disagreement)
    c_grid = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]

    oof_ens = np.zeros(len(y), dtype=np.float64)
    test_preds_folds = np.zeros(len(X_test), dtype=np.float64)
    chosen_cs = []
    raw_coefs = []
    raw_intercepts = []

    for k in range(5):
        tr = folds != k
        va = folds == k
        X_tr, y_tr = X_oof[tr], y[tr]
        X_va = X_oof[va]

        inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED + 100 + k)
        inner_splits = list(inner_skf.split(X_tr, y_tr))

        best_c = c_grid[0]
        best_inner_ll = float("inf")
        for c_val in c_grid:
            in_oof = np.zeros(len(y_tr), dtype=np.float64)
            for itr, iva in inner_splits:
                sc_in = StandardScaler()
                X_itr = sc_in.fit_transform(X_tr[itr])
                X_iva = sc_in.transform(X_tr[iva])
                lr_in = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs", random_state=SEED + k)
                lr_in.fit(X_itr, y_tr[itr])
                in_oof[iva] = lr_in.predict_proba(X_iva)[:, 1]
            ll_in = float(log_loss(y_tr, clip_probs(in_oof)))
            if ll_in < best_inner_ll:
                best_inner_ll = ll_in
                best_c = c_val

        chosen_cs.append(best_c)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_va_s = sc.transform(X_va)
        X_te_s = sc.transform(X_test)

        lr = LogisticRegression(C=best_c, max_iter=1000, solver="lbfgs", random_state=SEED + k)
        lr.fit(X_tr_s, y_tr)
        oof_ens[va] = lr.predict_proba(X_va_s)[:, 1]
        test_preds_folds += lr.predict_proba(X_te_s)[:, 1] / 5.0

        # Convert standardized weights back to unscaled meta-feature space
        w_raw = lr.coef_[0] / sc.scale_
        b_raw = float(lr.intercept_[0] - np.dot(w_raw, sc.mean_))
        raw_coefs.append(w_raw)
        raw_intercepts.append(b_raw)

    raw_coefs_arr = np.asarray(raw_coefs, dtype=np.float64)
    w_raw_mean = raw_coefs_arr.mean(axis=0)
    b_raw_mean = float(np.mean(raw_intercepts))
    test_from_avg_weights = safe_sigmoid(X_test @ w_raw_mean + b_raw_mean)

    return {
        "strategy": strategy_name,
        "models": list(names),
        "meta_features": feat_names,
        "add_disagreement": add_disagreement,
        "oof": oof_ens,
        "test": test_from_avg_weights,
        "test_fold_prob_avg": test_preds_folds,
        "chosen_C_per_fold": chosen_cs,
        "raw_coefs_mean": w_raw_mean.tolist(),
        "raw_coefs_std": raw_coefs_arr.std(axis=0, ddof=1).tolist(),
        "raw_intercept_mean": b_raw_mean,
        "weights_mean": w_raw_mean[: len(names)].tolist(),
    }


def make_subsplit_10folds(folds5: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Construct a 10-fold StratifiedKFold partition by splitting each of the 5 locked folds
    into 2 stratified halves (never modifies models/folds.npy).
    """
    folds10 = np.full_like(folds5, -1)
    for k in range(5):
        idx_k = np.flatnonzero(folds5 == k)
        y_k = y[idx_k]
        skf2 = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED + 100 + k)
        for half, (_, sub_va) in enumerate(skf2.split(idx_k, y_k)):
            folds10[idx_k[sub_va]] = 2 * k + half
    assert (folds10 >= 0).all() and len(np.unique(folds10)) == 10
    return folds10


def run_10fold_3seed_upgrade(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds5: np.ndarray,
    y: np.ndarray,
) -> dict:
    """
    Optional Phase 5.4 upgrade: Train top 3 tuned GBDTs (LightGBM-ET, LightGBM, XGBoost)
    with 10-fold StratifiedKFold x 3 seeds, compare against 5-fold single-seed CV Log-Loss,
    and save as NEW models/oof/p5_10f3s_*.npy (never overwriting Phase 3-4 files).
    """
    p4_path = OUTPUTS_DIR / "phase4_best_params.json"
    assert p4_path.exists(), "Missing outputs/phase4_best_params.json!"
    p4 = json.loads(p4_path.read_text(encoding="utf-8"))
    val_df = pd.read_csv(OUTPUTS_DIR / "validation_results.csv")
    base_row = val_df[val_df["run_name"] == "baseline_raw"].iloc[0]
    baseline_ll = float(base_row["log_loss"])
    baseline_f1 = float(base_row["nested_oof_f1"])

    print("\n" + "=" * 115)
    print("PHASE 5 OPTIONAL UPGRADE: TOP-3 TUNED ARCHITECTURES -> 10-FOLD STRATIFIED CV x 3 SEEDS")
    print("=" * 115)

    folds10 = make_subsplit_10folds(folds5, y)
    groups = list(p4["lightgbm"]["groups"])  # All top-3 tuned GBDTs share G3+G5+G1 (43 features)
    assert groups == list(p4["lightgbm_et"]["groups"]) == list(p4["xgboost"]["groups"])

    # Pre-build the 10 leak-free fold datasets once
    fold10_data = []
    for f10 in range(10):
        tr_mask = folds10 != f10
        va_mask = folds10 == f10
        X_tr, X_va, X_te, cat_cols = build_fold_features(
            tr_raw=train.iloc[tr_mask].reset_index(drop=True),
            va_raw=train.iloc[va_mask].reset_index(drop=True),
            te_raw=test,
            y_tr=y[tr_mask],
            groups=groups,
            outer_fold=f10,
            cat_as_str=False,
            te_smoothing=20.0,
        )
        fold10_data.append(
            {
                "fold": f10,
                "va_mask": va_mask,
                "X_tr": X_tr,
                "y_tr": y[tr_mask],
                "X_va": X_va,
                "y_va": y[va_mask],
                "X_te": X_te,
            }
        )

    upgrade_specs = [
        (
            "p5_10f3s_lgb_et",
            "p4_tuned_lgb_et",
            "LightGBM-ET",
            "lightgbm",
            dict(p4["lightgbm_et"]["best_params"], objective="binary", subsample_freq=1, extra_trees=True),
        ),
        (
            "p5_10f3s_lgb",
            "p4_tuned_lgb",
            "LightGBM",
            "lightgbm",
            dict(p4["lightgbm"]["best_params"], objective="binary", subsample_freq=1, extra_trees=False),
        ),
        (
            "p5_10f3s_xgb",
            "p4_tuned_xgb",
            "XGBoost",
            "xgboost",
            dict(
                p4["xgboost"]["best_params"],
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                enable_categorical=True,
            ),
        ),
    ]

    meta_out = {}
    seed_offsets = [0, 1009, 2027]

    for new_name, ref_name, display_fam, engine, params in upgrade_specs:
        oof_path = OOF_DIR / f"{new_name}.npy"
        test_path = TEST_PRED_DIR / f"{new_name}.npy"
        if oof_path.exists() and test_path.exists():
            oof_10 = np.load(oof_path)
            test_10 = np.load(test_path)
            ev10 = evaluate_oof(y, oof_10, folds5, test_probs=test_10, n_boot=200, seed=SEED)
            ref_oof = np.load(OOF_DIR / f"{ref_name}.npy")
            ref_ll = float(log_loss(y, clip_probs(ref_oof)))
            delta_vs_5f = ev10["log_loss"] - ref_ll
            v_match = val_df[val_df["run_name"] == new_name]
            mean_iter = 250.0
            if len(v_match) > 0:
                import re as _re
                m_it = _re.search(r"iter=([0-9.]+)", str(v_match.iloc[0]["notes"]))
                if m_it:
                    mean_iter = float(m_it.group(1))
            print(
                f"  [{new_name:<18s}] RESUMED from disk | vs {ref_name:<16s}: LL {ref_ll:.6f} -> {ev10['log_loss']:.6f} "
                f"({delta_vs_5f:+.6f}) | PR={ev10['pr_auc']:.6f} | iter={mean_iter:.1f}"
            )
            meta_out[new_name] = {
                "family": engine,
                "display_family": display_fam,
                "ref_5fold": ref_name,
                "groups": groups,
                "params": params,
                "mean_best_iter": round(mean_iter, 2),
                "log_loss_10f3s": round(ev10["log_loss"], 6),
                "log_loss_5f": round(ref_ll, 6),
                "delta_ll": round(delta_vs_5f, 6),
                "improved": bool(ev10["log_loss"] < ref_ll - 1e-6),
            }
            continue

        t0 = time.time()
        ckpt_path = OOF_DIR.parent / f"_tmp_ckpt_{new_name}.npz"
        oof_10 = np.zeros(len(y), dtype=np.float64)
        test_10 = np.zeros(len(test), dtype=np.float64)
        best_iters = []
        done_folds: set[int] = set()
        if ckpt_path.exists():
            ck = np.load(ckpt_path)
            oof_10 = ck["oof"].copy()
            test_10 = ck["test"].copy()
            best_iters = ck["iters"].tolist()
            done_folds = set(ck["done_folds"].tolist())
            print(f"    [{new_name}] Resuming checkpoint with {len(done_folds)}/10 folds complete...")

        for fd in fold10_data:
            f10 = fd["fold"]
            if f10 in done_folds:
                continue
            tf = time.time()
            fold_va = np.zeros(len(fd["y_va"]), dtype=np.float64)
            fold_te = np.zeros(len(test), dtype=np.float64)
            for s_off in seed_offsets:
                seed_run = SEED + f10 * 31 + s_off
                if engine == "lightgbm":
                    mdl = lgb.LGBMClassifier(
                        n_estimators=5000,
                        random_state=seed_run,
                        n_jobs=-1,
                        verbose=-1,
                        **params,
                    )
                    mdl.fit(
                        fd["X_tr"],
                        fd["y_tr"],
                        eval_X=fd["X_va"],
                        eval_y=fd["y_va"],
                        eval_metric="binary_logloss",
                        callbacks=[lgb.early_stopping(100, verbose=False)],
                    )
                    fold_va += mdl.predict_proba(fd["X_va"])[:, 1] / len(seed_offsets)
                    fold_te += mdl.predict_proba(fd["X_te"])[:, 1] / len(seed_offsets)
                    best_iters.append(int(mdl.best_iteration_))
                else:
                    mdl = XGBClassifier(
                        n_estimators=5000,
                        early_stopping_rounds=80,
                        random_state=seed_run,
                        n_jobs=-1,
                        **params,
                    )
                    mdl.fit(
                        fd["X_tr"],
                        fd["y_tr"],
                        eval_set=[(fd["X_va"], fd["y_va"])],
                        verbose=False,
                    )
                    fold_va += mdl.predict_proba(fd["X_va"])[:, 1] / len(seed_offsets)
                    fold_te += mdl.predict_proba(fd["X_te"])[:, 1] / len(seed_offsets)
                    best_iters.append(int(mdl.best_iteration))

            oof_10[fd["va_mask"]] = fold_va
            test_10 += fold_te / 10.0
            done_folds.add(f10)
            np.savez(
                ckpt_path,
                oof=oof_10,
                test=test_10,
                iters=np.array(best_iters, dtype=np.int64),
                done_folds=np.array(sorted(done_folds), dtype=np.int64),
            )
            if engine == "xgboost":
                print(f"    [{new_name}] Fold {f10 + 1}/10 complete ({time.time() - tf:.1f}s)")

        elapsed = time.time() - t0
        save_predictions(new_name, oof_10, test_10)
        if ckpt_path.exists():
            ckpt_path.unlink()

        ev10 = evaluate_oof(y, oof_10, folds5, test_probs=test_10, n_boot=1000, seed=SEED)
        ref_oof = np.load(OOF_DIR / f"{ref_name}.npy")
        ref_ll = float(log_loss(y, clip_probs(ref_oof)))
        delta_vs_5f = ev10["log_loss"] - ref_ll
        mean_iter = float(np.mean(best_iters))

        feat_str = "raw_11+" + "+".join(groups)
        row = {
            "run_name": new_name,
            "phase": "phase5_10f3s",
            "model_family": display_fam,
            "feature_set": feat_str,
            "n_features": fold10_data[0]["X_tr"].shape[1],
            "log_loss": round(ev10["log_loss"], 6),
            "roc_auc": round(ev10["roc_auc"], 6),
            "pr_auc": round(ev10["pr_auc"], 6),
            "f1_at_05": round(ev10["f1_at_05"], 6),
            "oof_f1_global": round(ev10["oof_f1_global"], 6),
            "nested_oof_f1": round(ev10["nested_oof_f1"], 6),
            "nested_f1_std": round(ev10["nested_f1_std"], 6),
            "nested_thresh_mean": round(ev10["nested_thresh_mean"], 4),
            "nested_thresh_std": round(ev10["nested_thresh_std"], 4),
            "bootstrap_thresh": round(ev10["bootstrap_thresh"], 4),
            "bootstrap_f1_mean": round(ev10["bootstrap_f1_mean"], 6),
            "precision_nested": round(ev10["precision_nested"], 6),
            "recall_nested": round(ev10["recall_nested"], 6),
            "accuracy_nested": round(ev10["accuracy_nested"], 6),
            "oof_pos_rate": round(ev10["oof_pos_rate"], 6),
            "test_pos_rate": round(ev10["test_pos_rate"], 6),
            "delta_log_loss": round(ev10["log_loss"] - baseline_ll, 6),
            "delta_nested_f1": round(ev10["nested_oof_f1"] - baseline_f1, 6),
            "notes": f"10f_3seeds; iter={mean_iter:.1f}; vs_{ref_name}={delta_vs_5f:+.6f}; {elapsed:.1f}s",
        }
        log_validation_result(row)
        print(
            f"  [{new_name:<18s}] vs {ref_name:<16s}: LL {ref_ll:.6f} -> {ev10['log_loss']:.6f} "
            f"({delta_vs_5f:+.6f}) | PR={ev10['pr_auc']:.6f} | ROC={ev10['roc_auc']:.6f} | "
            f"NestF1={ev10['nested_oof_f1']:.6f} | iter={mean_iter:.1f} | {elapsed:.1f}s"
        )
        meta_out[new_name] = {
            "family": engine,
            "display_family": display_fam,
            "ref_5fold": ref_name,
            "groups": groups,
            "params": params,
            "mean_best_iter": round(mean_iter, 2),
            "log_loss_10f3s": round(ev10["log_loss"], 6),
            "log_loss_5f": round(ref_ll, 6),
            "delta_ll": round(delta_vs_5f, 6),
            "improved": bool(ev10["log_loss"] < ref_ll - 1e-6),
        }

    save_json(meta_out, OUTPUTS_DIR / "phase5_10fold_meta.json")
    print(f"Saved 10-fold x 3-seed metadata to {OUTPUTS_DIR / 'phase5_10fold_meta.json'}")
    return meta_out


def select_diverse_candidate_pool(
    inv_df: pd.DataFrame,
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
) -> tuple[list[str], list[str], list[dict]]:
    """
    Step 3: Select a diverse candidate pool from Phase 3/4/5 models:
      - Exclude intermediate Phase 2 ablations & raw baseline.
      - Exclude broken / uncalibrated models (|mean_oof - base_rate| > 0.015).
      - Exclude dominated models sharing identical (model_family, feature_set) or near-duplicates (>0.995)
        unless keeping both strictly improves nested CV Log-Loss.
      - Also form the clean Champion-per-Family Diverse Pool (1 top representative per strong diverse family),
        then test adding extra distinct-feature/diverse models only if they improve nested CV Log-Loss.
    """
    exclusions = []
    base_rate = float(y.mean())

    pool = []
    for _, row in inv_df.iterrows():
        name = str(row["run_name"])
        if name.startswith("p2_") or name == "baseline_raw":
            exclusions.append({"model": name, "reason": "phase1_or_phase2_ablation_superseded"})
            continue
        if abs(float(row["mean_oof_prob"]) - base_rate) > 0.015:
            exclusions.append(
                {
                    "model": name,
                    "reason": f"miscalibrated_mean_prob={row['mean_oof_prob']:.5f}_vs_base={base_rate:.5f}_LL={row['log_loss']:.6f}",
                }
            )
            continue
        pool.append(name)

    pool_df = pd.DataFrame({n: oof_dict[n] for n in pool})
    spear = pool_df.corr(method="spearman")
    pears = pool_df.corr(method="pearson")

    ll_map = {str(r["run_name"]): float(r["log_loss"]) for _, r in inv_df.iterrows()}
    fam_map = {str(r["run_name"]): str(r["model_family"]) for _, r in inv_df.iterrows()}
    fset_map = {str(r["run_name"]): str(r["feature_set"]) for _, r in inv_df.iterrows()}
    pool = sorted(pool, key=lambda n: ll_map[n])

    # Pass 1: Drop dominated models sharing identical (model_family, feature_set) first,
    # so each (family, feature_set) keeps its strongest champion (e.g. 10f3s over 5f tuned over untuned)
    # unless keeping both strictly improves nested CV Log-Loss.
    dropped_dups = set()
    for i in range(len(pool)):
        a = pool[i]
        if a in dropped_dups:
            continue
        for j in range(i + 1, len(pool)):
            b = pool[j]
            if b in dropped_dups:
                continue
            same_fam_fset = (fam_map[a] == fam_map[b]) and (fset_map[a] == fset_map[b])
            if same_fam_fset:
                r_s = float(spear.loc[a, b])
                r_p = float(pears.loc[a, b])
                curr = [m for m in pool if m not in dropped_dups]
                without_b = [m for m in curr if m != b]
                ll_with = float(log_loss(y, clip_probs(nested_cv_logit_blend(curr, oof_dict, test_dict, y, folds)["oof"])))
                ll_without = float(
                    log_loss(y, clip_probs(nested_cv_logit_blend(without_b, oof_dict, test_dict, y, folds)["oof"]))
                )
                if ll_with < ll_without - 1e-6:
                    print(
                        f"  [same_family_features] ({a}, {b}) corr=({r_s:.4f}/{r_p:.4f}) -> "
                        f"KEPT both (nested LL improves {ll_without:.6f} -> {ll_with:.6f})"
                    )
                else:
                    dropped_dups.add(b)
                    exclusions.append(
                        {
                            "model": b,
                            "reason": f"same_family_features_dominated_by_{a}_corr_s={r_s:.4f}_p={r_p:.4f}_no_CV_LL_gain",
                        }
                    )
                    print(
                        f"  [same_family_features] ({a}, {b}) corr=({r_s:.4f}/{r_p:.4f}) -> "
                        f"DROPPED {b} (nested LL without={ll_without:.6f} vs with={ll_with:.6f})"
                    )

    # Pass 2: Check near-duplicate pairs (Spearman > 0.995, or same-family Pearson > 0.995)
    # preserving distinct model families (e.g. XGBoost vs LightGBM with Spearman < 0.995)
    rem_pool = [m for m in pool if m not in dropped_dups]
    for i in range(len(rem_pool)):
        a = rem_pool[i]
        if a in dropped_dups:
            continue
        for j in range(i + 1, len(rem_pool)):
            b = rem_pool[j]
            if b in dropped_dups:
                continue
            r_s = float(spear.loc[a, b])
            r_p = float(pears.loc[a, b])
            is_near_dup = (r_s > 0.995) or (fam_map[a] == fam_map[b] and r_p > 0.995)
            if is_near_dup:
                curr = [m for m in pool if m not in dropped_dups]
                without_b = [m for m in curr if m != b]
                ll_with = float(log_loss(y, clip_probs(nested_cv_logit_blend(curr, oof_dict, test_dict, y, folds)["oof"])))
                ll_without = float(
                    log_loss(y, clip_probs(nested_cv_logit_blend(without_b, oof_dict, test_dict, y, folds)["oof"]))
                )
                if ll_with < ll_without - 1e-6:
                    print(
                        f"  [near_dup>0.995] ({a}, {b}) corr=({r_s:.4f}/{r_p:.4f}) -> "
                        f"KEPT both (nested LL improves {ll_without:.6f} -> {ll_with:.6f})"
                    )
                else:
                    dropped_dups.add(b)
                    exclusions.append(
                        {
                            "model": b,
                            "reason": f"near_dup>0.995_dominated_by_{a}_corr_s={r_s:.4f}_p={r_p:.4f}_no_CV_LL_gain",
                        }
                    )
                    print(
                        f"  [near_dup>0.995] ({a}, {b}) corr=({r_s:.4f}/{r_p:.4f}) -> "
                        f"DROPPED {b} (nested LL without={ll_without:.6f} vs with={ll_with:.6f})"
                    )

    broad_pool = [m for m in pool if m not in dropped_dups]

    # Build compact Family-Champion Diverse Pool: best single representative per distinct model_family
    # within +0.0025 LL of best single model (captures LightGBM-ET, LightGBM, XGBoost, CatBoost, ResNet, HistGB)
    best_ll = ll_map[broad_pool[0]]
    fam_seen = set()
    core_diverse = []
    for m in broad_pool:
        fam = fam_map[m]
        if fam not in fam_seen and ll_map[m] <= best_ll + 0.0025:
            fam_seen.add(fam)
            core_diverse.append(m)

    # Forward-check remaining models in broad_pool (e.g. G6c TE variants, SplineLR, ET, RF):
    # Add an extra model to core_diverse ONLY if it strictly improves nested CV prob-SLSQP Log-Loss!
    curr_ll = float(log_loss(y, clip_probs(nested_cv_prob_blend(core_diverse, oof_dict, test_dict, y, folds)["oof"])))
    print(f"\n  Core Family-Champion Diverse Pool ({len(core_diverse)} models): {core_diverse}")
    print(f"    Initial nested Prob-SLSQP Log-Loss = {curr_ll:.6f}")
    for cand in [m for m in broad_pool if m not in core_diverse]:
        trial_pool = core_diverse + [cand]
        trial_ll = float(log_loss(y, clip_probs(nested_cv_prob_blend(trial_pool, oof_dict, test_dict, y, folds)["oof"])))
        if trial_ll < curr_ll - 5e-6:
            print(f"    + ADD {cand} (nested LL improves {curr_ll:.6f} -> {trial_ll:.6f})")
            core_diverse.append(cand)
            curr_ll = trial_ll
        else:
            exclusions.append({"model": cand, "reason": f"no_nested_LL_gain_over_core_diverse ({trial_ll:.6f} vs {curr_ll:.6f})"})

    return core_diverse, broad_pool, exclusions


def evaluate_post_calibration(
    oof_raw: np.ndarray,
    test_raw: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
) -> dict:
    """
    Step 6: Strictly nested CV post-ensemble probability calibration comparison:
      - None
      - Platt scaling: sigmoid(a * logit(p) + b)
      - Isotonic regression
      - Temperature scaling: sigmoid(logit(p) / T)
    Keep calibration ONLY if it improves BOTH nested CV Log-Loss AND Brier score over None.
    """
    p_oof = clip_probs(oof_raw)
    p_tst = clip_probs(test_raw)
    z_oof = safe_logit(p_oof)
    z_tst = safe_logit(p_tst)

    results = {}

    # 1. None
    results["none"] = {
        "oof": p_oof.copy(),
        "test": p_tst.copy(),
        "params": {},
    }

    # 2. Platt scaling (sigmoid on logit, exact MLE via BFGS)
    oof_platt = np.zeros(len(y), dtype=np.float64)
    platt_params = []
    for k in range(5):
        tr = folds != k
        va = folds == k
        z_tr, y_tr = z_oof[tr], y[tr].astype(np.float64)

        def platt_obj(theta):
            a, b = theta[0], theta[1]
            z = np.clip(a * z_tr + b, -40.0, 40.0)
            loss = float(np.mean(np.logaddexp(0.0, z) - y_tr * z))
            p = safe_sigmoid(z)
            diff = (p - y_tr) / float(len(y_tr))
            return loss, np.array([float(np.dot(diff, z_tr)), float(np.sum(diff))])

        res = minimize(platt_obj, np.array([1.0, 0.0]), method="BFGS", jac=True)
        a_k, b_k = float(res.x[0]), float(res.x[1])
        platt_params.append((a_k, b_k))
        oof_platt[va] = safe_sigmoid(a_k * z_oof[va] + b_k)

    a_mean = float(np.mean([ab[0] for ab in platt_params]))
    b_mean = float(np.mean([ab[1] for ab in platt_params]))
    test_platt = safe_sigmoid(a_mean * z_tst + b_mean)
    results["platt"] = {
        "oof": oof_platt,
        "test": test_platt,
        "params": {
            "a_mean": a_mean,
            "b_mean": b_mean,
            "fold_params": platt_params,
        },
    }

    # 3. Isotonic Regression
    oof_iso = np.zeros(len(y), dtype=np.float64)
    test_iso = np.zeros(len(p_tst), dtype=np.float64)
    iso_folds = []
    for k in range(5):
        tr = folds != k
        va = folds == k
        iso = IsotonicRegression(y_min=CLIP_EPS, y_max=1.0 - CLIP_EPS, out_of_bounds="clip")
        iso.fit(p_oof[tr], y[tr])
        oof_iso[va] = iso.transform(p_oof[va])
        test_iso += iso.transform(p_tst) / 5.0
        iso_folds.append(
            {
                "x": iso.X_thresholds_.tolist(),
                "y": iso.y_thresholds_.tolist(),
            }
        )
    results["isotonic"] = {
        "oof": oof_iso,
        "test": test_iso,
        "params": {"method": "fold_averaged_isotonic", "fold_curves": iso_folds},
    }

    # 4. Temperature scaling: sigmoid(logit(p) / T)
    oof_temp = np.zeros(len(y), dtype=np.float64)
    temps = []
    for k in range(5):
        tr = folds != k
        va = folds == k
        z_tr, y_tr = z_oof[tr], y[tr].astype(np.float64)

        def temp_obj(T: float) -> float:
            z = np.clip(z_tr / T, -40.0, 40.0)
            return float(np.mean(np.logaddexp(0.0, z) - y_tr * z))

        res = minimize_scalar(temp_obj, bounds=(0.25, 4.0), method="bounded")
        T_k = float(res.x)
        temps.append(T_k)
        oof_temp[va] = safe_sigmoid(z_oof[va] / T_k)

    T_mean = float(np.mean(temps))
    test_temp = safe_sigmoid(z_tst / T_mean)
    results["temperature"] = {
        "oof": oof_temp,
        "test": test_temp,
        "params": {
            "T_mean": T_mean,
            "T_std": float(np.std(temps, ddof=1)),
            "fold_T": temps,
        },
    }

    # Score every calibration variant
    summary_rows = []
    for cname, cdata in results.items():
        p_c = clip_probs(cdata["oof"])
        ll = float(log_loss(y, p_c))
        brier = float(brier_score_loss(y, p_c))
        pr = float(average_precision_score(y, p_c))
        roc = float(roc_auc_score(y, p_c))
        ece = expected_calibration_error(y, p_c, n_bins=15)
        ev = evaluate_oof(y, p_c, folds, test_probs=cdata["test"], n_boot=500, seed=SEED)
        rules = compute_threshold_rules_summary(y, p_c, folds)
        cdata["metrics"] = {
            "log_loss": ll,
            "brier_score": brier,
            "pr_auc": pr,
            "roc_auc": roc,
            "ece_15": ece,
            "mean_oof_prob": float(p_c.mean()),
            "nested_oof_f1": ev["nested_oof_f1"],
            "nested_f1_std": ev["nested_f1_std"],
            "nested_thresh_mean": ev["nested_thresh_mean"],
            "nested_thresh_std": ev["nested_thresh_std"],
            "bootstrap_thresh": ev["bootstrap_thresh"],
            "bootstrap_f1_mean": ev["bootstrap_f1_mean"],
            "precision_nested": ev["precision_nested"],
            "recall_nested": ev["recall_nested"],
            "accuracy_nested": ev["accuracy_nested"],
            "oof_pos_rate": ev["oof_pos_rate"],
            "test_pos_rate": ev["test_pos_rate"],
            "oof_f1_global": ev["oof_f1_global"],
            "f1_at_05": ev["f1_at_05"],
            "t_cv": rules["t_cv"],
            "t_pi": rules["t_pi"],
            "t_avg": rules["t_avg"],
        }
        summary_rows.append(
            {
                "calibrator": cname,
                "log_loss": round(ll, 6),
                "brier_score": round(brier, 6),
                "pr_auc": round(pr, 6),
                "roc_auc": round(roc, 6),
                "ece_15": round(ece, 6),
                "mean_oof_prob": round(float(p_c.mean()), 6),
                "f1_at_05": round(ev["f1_at_05"], 6),
                "oof_f1_global": round(ev["oof_f1_global"], 6),
                "nested_oof_f1": round(ev["nested_oof_f1"], 6),
                "nested_f1_std": round(ev["nested_f1_std"], 6),
                "nested_thresh_mean": round(ev["nested_thresh_mean"], 4),
                "nested_thresh_std": round(ev["nested_thresh_std"], 4),
                "bootstrap_thresh": round(ev["bootstrap_thresh"], 4),
                "bootstrap_f1_mean": round(ev["bootstrap_f1_mean"], 6),
                "precision_nested": round(ev["precision_nested"], 6),
                "recall_nested": round(ev["recall_nested"], 6),
                "accuracy_nested": round(ev["accuracy_nested"], 6),
                "oof_pos_rate": round(ev["oof_pos_rate"], 6),
                "test_pos_rate": round(ev["test_pos_rate"], 6),
                "t_cv": rules["t_cv"],
                "t_pi": rules["t_pi"],
                "t_avg": rules["t_avg"],
            }
        )

    none_ll = results["none"]["metrics"]["log_loss"]
    none_brier = results["none"]["metrics"]["brier_score"]

    # Keep calibration ONLY if it improves BOTH nested CV Log-Loss AND Brier score
    best_cal = "none"
    best_ll = none_ll
    for cname in ("platt", "temperature", "isotonic"):
        m = results[cname]["metrics"]
        if (m["log_loss"] < best_ll - 1e-6) and (m["brier_score"] < none_brier - 1e-7):
            best_ll = m["log_loss"]
            best_cal = cname

    return {
        "chosen_calibrator": best_cal,
        "summary_table": summary_rows,
        "variants": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: Diversity Audit, Ensembling & Calibration Check")
    parser.add_argument("--upgrade-10fold", action="store_true", help="Run optional 10-fold x 3-seed upgrade for top-3 tuned GBDTs")
    parser.add_argument("--no-pruned-check", action="store_true", help="Skip pruned weight>0.01 refit check")
    args = parser.parse_args()

    set_global_seed(SEED)
    ensure_dirs()
    train, test = load_data()
    folds = load_folds()
    y = train[TARGET_COL].values.astype(np.int64)
    base_rate = float(y.mean())

    print("=" * 115)
    print("PHASE 5: DIVERSITY AUDIT, NESTED CV ENSEMBLING & POST-ENSEMBLE CALIBRATION CHECK")
    print("=" * 115)

    upgrade_10f_meta = None
    if args.upgrade_10fold:
        upgrade_10f_meta = run_10fold_3seed_upgrade(train, test, folds, y)
    elif (OUTPUTS_DIR / "phase5_10fold_meta.json").exists():
        upgrade_10f_meta = json.loads((OUTPUTS_DIR / "phase5_10fold_meta.json").read_text(encoding="utf-8"))

    # 1. Full model inventory & integrity check
    inv_df, oof_dict, test_dict = inventory_models(y, folds)
    inv_df.to_csv(OUTPUTS_DIR / "phase5_model_inventory.csv", index=False)

    print(f"\n[Step 5.1] Validated {len(inv_df)} model pairs (all OOF=(50000,), Test=(20000,), finite, in [0,1]).")
    print("\nTop 20 Models Sorted by CV Binary Log-Loss:")
    disp_cols = [
        "run_name",
        "phase",
        "model_family",
        "n_features",
        "log_loss",
        "brier_score",
        "pr_auc",
        "roc_auc",
        "nested_oof_f1",
        "mean_oof_prob",
    ]
    print(inv_df[disp_cols].head(20).to_string(index=False))

    print("\nTop 15 Models Sorted by CV PR-AUC:")
    print(inv_df.sort_values("pr_auc", ascending=False)[disp_cols].head(15).to_string(index=False))

    # Flag any miscalibrated models explicitly
    miscal = inv_df[inv_df["mean_prob_diff"].abs() > 0.01]
    if len(miscal) > 0:
        print("\n[Calibration Warning] Models with |mean(oof_prob) - 0.11616| > 0.01:")
        print(miscal[["run_name", "model_family", "log_loss", "mean_oof_prob", "mean_prob_diff"]].to_string(index=False))

    # 2. Correlation matrices (Spearman & Pearson) + heatmap
    print("\n" + "=" * 115)
    print("[Step 5.2] OOF Probability Correlation Audit (Spearman & Pearson)")
    print("=" * 115)

    # All models correlations saved to CSV
    all_oof_df = pd.DataFrame({n: oof_dict[n] for n in inv_df["run_name"]})
    all_oof_df.corr(method="spearman").to_csv(OUTPUTS_DIR / "phase5_all_spearman_corr.csv")
    all_oof_df.corr(method="pearson").to_csv(OUTPUTS_DIR / "phase5_all_pearson_corr.csv")

    # Focused heatmap models: Phase 3, Phase 4, Phase 5 (plus p2_selected_best & baseline_raw as references)
    heatmap_models = [
        n
        for n in inv_df["run_name"].tolist()
        if (not n.startswith("p2_")) or (n == "p2_selected_best")
    ]
    # Exclude severely broken CW model from heatmap only? Actually keeping it shows why it's different,
    # or keep all Phase 3/4 models + baseline_raw + p2_selected_best (usually ~18-20 models).
    hm_oof_df = pd.DataFrame({n: oof_dict[n] for n in heatmap_models})
    spear_hm = hm_oof_df.corr(method="spearman")
    pears_hm = hm_oof_df.corr(method="pearson")
    spear_hm.to_csv(OUTPUTS_DIR / "phase5_oof_spearman_corr.csv")
    pears_hm.to_csv(OUTPUTS_DIR / "phase5_oof_pearson_corr.csv")

    print("\nSpearman Correlation Matrix (Phase 3-5 Models + References):")
    print(spear_hm.round(4).to_string())
    print("\nPearson Correlation Matrix (Phase 3-5 Models + References):")
    print(pears_hm.round(4).to_string())

    heatmap_path = OUTPUTS_DIR / "oof_correlation_heatmap.png"
    plot_correlation_heatmaps(spear_hm, pears_hm, heatmap_path)
    print(f"\nSaved correlation heatmap to {heatmap_path}")

    # 3. Diverse candidate pool selection
    print("\n" + "=" * 115)
    print("[Step 5.3] Selecting Diverse Candidate Pool")
    print("=" * 115)
    cand_pool, broad_pool, exclusions = select_diverse_candidate_pool(inv_df, oof_dict, test_dict, y, folds)
    print(f"\nFinal Selected Diverse Candidate Pool ({len(cand_pool)} models): {cand_pool}")
    print(f"Broad Deduplicated Pool ({len(broad_pool)} models): {broad_pool}")
    print(f"Excluded {len(exclusions)} models (phase 1/2 ablations, miscalibrated, dominated, or redundant).")
    for ex in exclusions:
        if not ex["reason"].startswith("phase1_or_phase2"):
            print(f"  Excluded {ex['model']}: {ex['reason']}")

    # Identify best single model on CV Log-Loss
    best_single_name = str(inv_df.iloc[0]["run_name"])
    best_single_oof = oof_dict[best_single_name]
    best_single_test = test_dict[best_single_name]
    best_single_ev = evaluate_oof(y, best_single_oof, folds, test_probs=best_single_test, n_boot=500, seed=SEED)
    best_single_ll = best_single_ev["log_loss"]
    best_single_fold_lls = [
        float(log_loss(y[folds == k], clip_probs(best_single_oof[folds == k]))) for k in range(5)
    ]

    print(
        f"\nBest single model: {best_single_name} | "
        f"CV LL={best_single_ll:.6f} | PR-AUC={best_single_ev['pr_auc']:.6f} | "
        f"ROC-AUC={best_single_ev['roc_auc']:.6f} | Nested F1={best_single_ev['nested_oof_f1']:.6f}"
    )

    # 4. Evaluate all ensemble strategies strictly via nested OOF CV
    print("\n" + "=" * 115)
    print("[Step 5.4] Nested 5-Fold CV Evaluation of Ensemble Strategies")
    print("=" * 115)

    strategies = []
    # Core required strategies on the Selected Diverse Candidate Pool
    strategies.append(nested_cv_equal_blend(cand_pool, oof_dict, test_dict, strategy_name="ens_equal_diverse"))
    prob_res = nested_cv_prob_blend(cand_pool, oof_dict, test_dict, y, folds)
    prob_res["strategy"] = "ens_prob_slsqp"
    strategies.append(prob_res)

    logit_res = nested_cv_logit_blend(cand_pool, oof_dict, test_dict, y, folds)
    logit_res["strategy"] = "ens_logit_slsqp"
    strategies.append(logit_res)

    meta_dis_res = nested_cv_meta_lr_stacker(
        cand_pool, oof_dict, test_dict, y, folds, add_disagreement=True, strategy_name="ens_meta_lr_disagree"
    )
    strategies.append(meta_dis_res)

    meta_pure_res = nested_cv_meta_lr_stacker(
        cand_pool, oof_dict, test_dict, y, folds, add_disagreement=False, strategy_name="ens_meta_lr_logits"
    )
    strategies.append(meta_pure_res)

    # Reference benchmarks on the broader deduplicated pool (if larger than cand_pool)
    if len(broad_pool) > len(cand_pool):
        strategies.append(nested_cv_equal_blend(broad_pool, oof_dict, test_dict, strategy_name="ens_equal_broad_pool"))
        b_prob = nested_cv_prob_blend(broad_pool, oof_dict, test_dict, y, folds)
        b_prob["strategy"] = "ens_prob_slsqp_broad"
        strategies.append(b_prob)
        b_logit = nested_cv_logit_blend(broad_pool, oof_dict, test_dict, y, folds)
        b_logit["strategy"] = "ens_logit_slsqp_broad"
        strategies.append(b_logit)

    # Also test a pruned active-weight subset (models with >1% weight in logit or prob SLSQP)
    # strictly via nested CV inside each fold!
    if not args.no_pruned_check:
        # Honest nested pruned logit & prob blends: on each outer fold k, fit SLSQP on tr,
        # zero weights < 0.01, refit SLSQP on active models on tr, evaluate on va.
        for mode_label, mode_name in [("ens_prob_slsqp_pruned", "prob"), ("ens_logit_slsqp_pruned", "logit")]:
            M_oof = (
                np.column_stack([clip_probs(oof_dict[n]) for n in cand_pool])
                if mode_name == "prob"
                else np.column_stack([safe_logit(oof_dict[n]) for n in cand_pool])
            )
            M_test = (
                np.column_stack([clip_probs(test_dict[n]) for n in cand_pool])
                if mode_name == "prob"
                else np.column_stack([safe_logit(test_dict[n]) for n in cand_pool])
            )
            oof_p = np.zeros(len(y), dtype=np.float64)
            f_weights = []
            for k in range(5):
                tr = folds != k
                va = folds == k
                w0 = fit_slsqp_simplex(M_oof[tr], y[tr], mode=mode_name)
                active = w0 >= 0.01
                if not np.any(active):
                    active[int(np.argmax(w0))] = True
                w_sub = fit_slsqp_simplex(M_oof[tr][:, active], y[tr], mode=mode_name)
                w_full = np.zeros(len(cand_pool), dtype=np.float64)
                w_full[active] = w_sub
                f_weights.append(w_full)
                pred_va = M_oof[va] @ w_full
                oof_p[va] = pred_va if mode_name == "prob" else safe_sigmoid(pred_va)

            fw_arr = np.asarray(f_weights, dtype=np.float64)
            w_m = fw_arr.mean(axis=0)
            # Zero any tiny averaged weights < 0.01 and renormalize for clean deployment
            w_m = np.where(w_m >= 0.01, w_m, 0.0)
            w_m = w_m / w_m.sum()
            pred_te = M_test @ w_m
            test_p = pred_te if mode_name == "prob" else safe_sigmoid(pred_te)
            strategies.append(
                {
                    "strategy": mode_label,
                    "models": list(cand_pool),
                    "oof": oof_p,
                    "test": test_p,
                    "weights_mean": w_m.tolist(),
                    "weights_std": fw_arr.std(axis=0, ddof=1).tolist(),
                    "fold_weights": fw_arr.tolist(),
                }
            )

    # Evaluate every strategy & compare against best single model
    strat_rows = []
    for s in strategies:
        p_oof = clip_probs(s["oof"])
        p_tst = clip_probs(s["test"])
        ev = evaluate_oof(y, p_oof, folds, test_probs=p_tst, n_boot=500, seed=SEED)
        brier = float(brier_score_loss(y, p_oof))
        ece = expected_calibration_error(y, p_oof, n_bins=15)
        fold_lls = [float(log_loss(y[folds == k], p_oof[folds == k])) for k in range(5)]
        fold_wins = sum(1 for k in range(5) if fold_lls[k] < best_single_fold_lls[k])
        rules = compute_threshold_rules_summary(y, p_oof, folds)

        s["metrics"] = {
            "log_loss": ev["log_loss"],
            "brier_score": brier,
            "pr_auc": ev["pr_auc"],
            "roc_auc": ev["roc_auc"],
            "f1_at_05": ev["f1_at_05"],
            "oof_f1_global": ev["oof_f1_global"],
            "nested_oof_f1": ev["nested_oof_f1"],
            "nested_f1_std": ev["nested_f1_std"],
            "nested_thresh_mean": ev["nested_thresh_mean"],
            "nested_thresh_std": ev["nested_thresh_std"],
            "bootstrap_thresh": ev["bootstrap_thresh"],
            "bootstrap_f1_mean": ev["bootstrap_f1_mean"],
            "precision_nested": ev["precision_nested"],
            "recall_nested": ev["recall_nested"],
            "accuracy_nested": ev["accuracy_nested"],
            "oof_pos_rate": ev["oof_pos_rate"],
            "test_pos_rate": ev["test_pos_rate"],
            "ece_15": ece,
            "mean_oof_prob": float(p_oof.mean()),
            "fold_log_losses": fold_lls,
            "fold_wins_vs_best_single": int(fold_wins),
            "t_cv": rules["t_cv"],
            "t_pi": rules["t_pi"],
            "t_avg": rules["t_avg"],
        }
        strat_rows.append(
            {
                "strategy": s["strategy"],
                "n_models": len(s["models"]),
                "log_loss": round(ev["log_loss"], 6),
                "delta_vs_best_single": round(ev["log_loss"] - best_single_ll, 6),
                "fold_wins": f"{fold_wins}/5",
                "brier": round(brier, 6),
                "pr_auc": round(ev["pr_auc"], 6),
                "roc_auc": round(ev["roc_auc"], 6),
                "nested_oof_f1": round(ev["nested_oof_f1"], 6),
                "mean_oof_prob": round(float(p_oof.mean()), 6),
            }
        )

    strat_df = pd.DataFrame(strat_rows).sort_values("log_loss", ascending=True).reset_index(drop=True)
    print("\nEnsemble Strategy Comparison (Strictly Nested 5-Fold CV):")
    print(strat_df.to_string(index=False))

    # 5. Select winning ensemble (ONLY if it beats best single model consistently on nested CV Log-Loss)
    best_strat = min(strategies, key=lambda s: s["metrics"]["log_loss"])
    ens_beats_single = (
        best_strat["metrics"]["log_loss"] < best_single_ll - 1e-5
        and best_strat["metrics"]["fold_wins_vs_best_single"] >= 4
    )

    print("\n" + "=" * 115)
    print("[Step 5.5] Ensemble Selection Verdict & Learned Weights")
    print("=" * 115)

    if ens_beats_single:
        winner = best_strat
        print(
            f"KEEP ENSEMBLE: {winner['strategy']} beats best single ({best_single_name}) "
            f"on CV Log-Loss: {best_single_ll:.6f} -> {winner['metrics']['log_loss']:.6f} "
            f"(delta={winner['metrics']['log_loss'] - best_single_ll:+.6f}, "
            f"wins {winner['metrics']['fold_wins_vs_best_single']}/5 folds) | "
            f"PR-AUC: {best_single_ev['pr_auc']:.6f} -> {winner['metrics']['pr_auc']:.6f} | "
            f"Nested F1: {best_single_ev['nested_oof_f1']:.6f} -> {winner['metrics']['nested_oof_f1']:.6f}"
        )
    else:
        print(
            f"WARNING: Best ensemble ({best_strat['strategy']}, LL={best_strat['metrics']['log_loss']:.6f}, "
            f"wins={best_strat['metrics']['fold_wins_vs_best_single']}/5) did not beat {best_single_name} "
            f"(LL={best_single_ll:.6f}) consistently. Falling back to best single model."
        )
        winner = {
            "strategy": f"single_{best_single_name}",
            "models": [best_single_name],
            "oof": best_single_oof.copy(),
            "test": best_single_test.copy(),
            "weights_mean": [1.0],
            "weights_std": [0.0],
            "fold_weights": [[1.0]] * 5,
            "metrics": {
                "log_loss": best_single_ll,
                "brier_score": float(brier_score_loss(y, clip_probs(best_single_oof))),
                "pr_auc": best_single_ev["pr_auc"],
                "roc_auc": best_single_ev["roc_auc"],
                "nested_oof_f1": best_single_ev["nested_oof_f1"],
                "nested_f1_std": best_single_ev["nested_f1_std"],
                "fold_wins_vs_best_single": 0,
            },
        }

    # Print exact weights for top strategies (prob_slsqp, logit_slsqp, and winner)
    for label_s in (prob_res, logit_res, winner):
        if "weights_mean" in label_s and label_s["strategy"].startswith(("ens_prob", "ens_logit", "ens_equal", "single_")):
            print(f"\nLearned Fold-Averaged Weights — {label_s['strategy']}:")
            w_pairs = sorted(
                zip(label_s["models"], label_s["weights_mean"], label_s.get("weights_std", [0.0] * len(label_s["models"]))),
                key=lambda x: -abs(x[1]),
            )
            for m_name, w_val, w_sd in w_pairs:
                if abs(w_val) >= 0.001 or label_s is winner:
                    marker = " [ACTIVE > 0.01]" if abs(w_val) > 0.01 else ""
                    print(f"  {m_name:<30s}: {w_val:8.5f} +/- {w_sd:.5f}{marker}")
        elif label_s is winner and "meta_features" in label_s:
            print(f"\nLearned Meta-LR Coefficients (unscaled feature space) — {label_s['strategy']}:")
            print(f"  Chosen C per fold: {label_s['chosen_C_per_fold']} | Intercept: {label_s['raw_intercept_mean']:.5f}")
            for fn, c_m, c_s in zip(label_s["meta_features"], label_s["raw_coefs_mean"], label_s["raw_coefs_std"]):
                print(f"  {fn:<34s}: {c_m:+8.5f} +/- {c_s:.5f}")

    # 6. Post-ensemble probability calibration strictly inside nested CV
    print("\n" + "=" * 115)
    print("[Step 5.6] Post-Ensemble Probability Calibration Check (Strictly Nested 5-Fold CV)")
    print("=" * 115)
    cal_out = evaluate_post_calibration(winner["oof"], winner["test"], y, folds)
    cal_df = pd.DataFrame(cal_out["summary_table"])
    cal_disp = ["calibrator", "log_loss", "brier_score", "pr_auc", "roc_auc", "ece_15", "mean_oof_prob", "nested_oof_f1"]
    print(cal_df[cal_disp].to_string(index=False))

    chosen_cal = cal_out["chosen_calibrator"]
    final_oof = cal_out["variants"][chosen_cal]["oof"]
    final_test = cal_out["variants"][chosen_cal]["test"]
    final_cal_metrics = cal_out["variants"][chosen_cal]["metrics"]

    if chosen_cal == "none":
        print(
            "\nCalibration verdict: KEEP 'none' (no calibrator improved BOTH nested CV Log-Loss and Brier score; "
            f"mean(oof_prob)={final_oof.mean():.5f} vs base_rate={base_rate:.5f})."
        )
    else:
        print(
            f"\nCalibration verdict: KEEP '{chosen_cal}' "
            f"(LL: {cal_out['variants']['none']['metrics']['log_loss']:.6f} -> {final_cal_metrics['log_loss']:.6f}, "
            f"Brier: {cal_out['variants']['none']['metrics']['brier_score']:.6f} -> {final_cal_metrics['brier_score']:.6f})."
        )

    # Save winning ensemble OOF & K-fold test predictions
    save_predictions("ensemble_kfold", final_oof, final_test)
    print(f"\nSaved winning K-fold ensemble predictions:")
    print(f"  OOF:  {OOF_DIR / 'ensemble_kfold.npy'} (shape={final_oof.shape}, mean={final_oof.mean():.6f})")
    print(f"  Test: {TEST_PRED_DIR / 'ensemble_kfold.npy'} (shape={final_test.shape}, mean={final_test.mean():.6f})")

    # Build active model weight table for Phase 6B
    if winner["strategy"].startswith("ens_meta_lr"):
        active_models = [
            {"model": m, "coef": float(c)}
            for m, c in zip(winner["models"], winner["raw_coefs_mean"][: len(winner["models"])])
            if abs(c) > 0.01
        ]
    else:
        active_models = [
            {"model": m, "weight": float(w), "weight_std": float(ws)}
            for m, w, ws in zip(
                winner["models"],
                winner["weights_mean"],
                winner.get("weights_std", [0.0] * len(winner["models"])),
            )
            if w > 0.01
        ]

    # Save comprehensive Phase 5 summary JSON for Phase 6 & Phase 7
    p5_summary = {
        "n_valid_models_inventoried": int(len(inv_df)),
        "base_rate": base_rate,
        "best_single_model": {
            "name": best_single_name,
            "log_loss": float(best_single_ll),
            "pr_auc": float(best_single_ev["pr_auc"]),
            "roc_auc": float(best_single_ev["roc_auc"]),
            "nested_oof_f1": float(best_single_ev["nested_oof_f1"]),
            "fold_log_losses": best_single_fold_lls,
        },
        "candidate_pool": cand_pool,
        "broad_dedup_pool": broad_pool,
        "upgrade_10fold_3seed": upgrade_10f_meta,
        "exclusions": exclusions,
        "strategy_comparison": [
            {
                "strategy": s["strategy"],
                "models": s["models"],
                "weights_mean": s.get("weights_mean"),
                "weights_std": s.get("weights_std"),
                "metrics": s["metrics"],
                "meta_features": s.get("meta_features"),
                "raw_coefs_mean": s.get("raw_coefs_mean"),
                "raw_intercept_mean": s.get("raw_intercept_mean"),
                "chosen_C_per_fold": s.get("chosen_C_per_fold"),
            }
            for s in strategies
        ],
        "ensemble_beats_single": bool(ens_beats_single),
        "winner": {
            "strategy": winner["strategy"],
            "models": winner["models"],
            "weights_mean": winner.get("weights_mean"),
            "weights_std": winner.get("weights_std"),
            "fold_weights": winner.get("fold_weights"),
            "meta_features": winner.get("meta_features"),
            "add_disagreement": winner.get("add_disagreement"),
            "raw_coefs_mean": winner.get("raw_coefs_mean"),
            "raw_intercept_mean": winner.get("raw_intercept_mean"),
            "chosen_C_per_fold": winner.get("chosen_C_per_fold"),
            "active_models_gt_001": active_models,
            "raw_metrics": winner["metrics"],
        },
        "calibration": {
            "chosen_calibrator": chosen_cal,
            "summary_table": cal_out["summary_table"],
            "chosen_params": cal_out["variants"][chosen_cal]["params"],
            "final_metrics": final_cal_metrics,
        },
        "heatmap_models": heatmap_models,
    }
    save_json(p5_summary, OUTPUTS_DIR / "phase5_ensemble_summary.json")
    print(f"Saved Phase 5 summary JSON to {OUTPUTS_DIR / 'phase5_ensemble_summary.json'}")


if __name__ == "__main__":
    main()
