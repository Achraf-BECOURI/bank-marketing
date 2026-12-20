from __future__ import annotations

import json
import re
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from evaluate import THRESH_GRID, best_threshold_on_subset, compute_f1_curve_fast
from feature_engineering import (
    ALL_FEATURE_GROUPS,
    CORE_FEATURE_GROUPS,
    _add_freq_encoding,
    _add_group_aggs,
    _add_nested_target_encoding,
    _add_stateless_groups,
)
from phase3_nn import TabularResNet
from phase5_ensemble import (
    CLIP_EPS,
    clip_probs,
    expected_calibration_error,
    safe_logit,
    safe_sigmoid,
)
from utils import (
    ID_COL,
    OOF_DIR,
    OUTPUTS_DIR,
    SEED,
    TARGET_COL,
    TEST_PRED_DIR,
    ensure_dirs,
    load_data,
    load_folds,
    save_json,
    set_global_seed,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

REFIT_SEEDS = [42, 1042, 2042, 3042, 4042]


# ---------------------------------------------------------------------------
# Part A: Calibration Audit & Multi-Rule Nested CV Threshold Optimization
# ---------------------------------------------------------------------------

def run_bootstrap_analysis(
    y: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray = THRESH_GRID,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict:
    """
    Exact 1,000-sample multinomial bootstrap over (bin, y) cells.
    Returns mean F1 curve, 95% CI bands, per-draw argmax distribution, and +/-0.001 plateau intervals.
    """
    y_i = np.asarray(y, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y_i)
    n_grid = len(thresholds)
    n_bins = n_grid + 1

    bins = np.searchsorted(thresholds, p, side="right")
    joint_idx = bins * 2 + y_i
    counts = np.bincount(joint_idx, minlength=2 * n_bins).astype(np.float64)
    cell_probs = counts / float(n)

    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, cell_probs, size=n_boot)
    c0 = draws[:, 0::2]
    c1 = draws[:, 1::2]
    c_all = c0 + c1

    pred_pos = np.cumsum(c_all[:, ::-1], axis=1)[:, ::-1][:, 1:]
    tp = np.cumsum(c1[:, ::-1], axis=1)[:, ::-1][:, 1:]
    total_pos = c1.sum(axis=1, keepdims=True)

    denom = pred_pos + total_pos
    f1_mat = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1e-12), 0.0)

    boot_mean_f1 = f1_mat.mean(axis=0)
    boot_std_f1 = f1_mat.std(axis=0, ddof=1)
    boot_ci_lo = np.percentile(f1_mat, 2.5, axis=0)
    boot_ci_hi = np.percentile(f1_mat, 97.5, axis=0)

    # Per-bootstrap-sample argmax thresholds (midpoint of ties)
    draw_max = f1_mat.max(axis=1, keepdims=True)
    draw_arg_t = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idxs = np.flatnonzero(np.isclose(f1_mat[b], draw_max[b, 0], atol=1e-12))
        draw_arg_t[b] = thresholds[int(idxs[len(idxs) // 2])]

    # Empirical full-OOF curves (F1, Precision, Recall)
    bin_all = np.bincount(bins, minlength=n_bins)
    bin_pos = np.bincount(bins, weights=y_i, minlength=n_bins)
    emp_pred_pos = np.cumsum(bin_all[::-1])[::-1][1:]
    emp_tp = np.cumsum(bin_pos[::-1])[::-1][1:]
    emp_tot_pos = float(y_i.sum())
    emp_f1 = np.where(emp_pred_pos + emp_tot_pos > 0, (2.0 * emp_tp) / np.maximum(emp_pred_pos + emp_tot_pos, 1e-12), 0.0)
    emp_prec = np.where(emp_pred_pos > 0, emp_tp / np.maximum(emp_pred_pos, 1e-12), 0.0)
    emp_rec = emp_tp / max(emp_tot_pos, 1e-12)

    emp_max = float(emp_f1.max())
    emp_plat_idxs = np.flatnonzero(emp_f1 >= emp_max - 0.001)
    emp_plateau = [float(thresholds[emp_plat_idxs[0]]), float(thresholds[emp_plat_idxs[-1]])]

    boot_max = float(boot_mean_f1.max())
    boot_best_idxs = np.flatnonzero(np.isclose(boot_mean_f1, boot_max, atol=1e-12))
    boot_best_t = float(thresholds[int(boot_best_idxs[len(boot_best_idxs) // 2])])
    boot_plat_idxs = np.flatnonzero(boot_mean_f1 >= boot_max - 0.001)
    boot_plateau = [float(thresholds[boot_plat_idxs[0]]), float(thresholds[boot_plat_idxs[-1]])]

    curves_df = pd.DataFrame(
        {
            "threshold": thresholds,
            "emp_f1": emp_f1,
            "emp_precision": emp_prec,
            "emp_recall": emp_rec,
            "boot_f1_mean": boot_mean_f1,
            "boot_f1_std": boot_std_f1,
            "boot_f1_ci_lo": boot_ci_lo,
            "boot_f1_ci_hi": boot_ci_hi,
        }
    )

    return {
        "n_boot": int(n_boot),
        "emp_f1_max": emp_max,
        "emp_plateau_001": emp_plateau,
        "emp_plateau_width": round(emp_plateau[1] - emp_plateau[0], 4),
        "boot_best_thresh": boot_best_t,
        "boot_f1_max": boot_max,
        "boot_plateau_001": boot_plateau,
        "boot_plateau_width": round(boot_plateau[1] - boot_plateau[0], 4),
        "boot_argmax_mean": float(draw_arg_t.mean()),
        "boot_argmax_median": float(np.median(draw_arg_t)),
        "boot_argmax_std": float(draw_arg_t.std(ddof=1)),
        "boot_argmax_ci95": [float(np.percentile(draw_arg_t, 2.5)), float(np.percentile(draw_arg_t, 97.5))],
        "curves_df": curves_df,
    }


def optimize_thresholds_nested(y: np.ndarray, oof_probs: np.ndarray, folds: np.ndarray) -> dict:
    """
    Phase 6A: Compare 3 threshold rules strictly via nested 5-fold CV:
      - Rule 1 (t_cv):  Raw argmax maximizing empirical F1 on K-1 folds
      - Rule 2 (t_pi):  Calibrated plug-in rule F1*/2 (Lipton et al., 2014)
      - Rule 3 (t_avg): Equal-weight average 0.5 * (t_cv + t_pi)
    """
    p = clip_probs(oof_probs)
    base_rate = float(y.mean())
    mean_p = float(p.mean())
    is_calibrated = abs(mean_p - base_rate) < 0.005

    rule_names = ["t_cv", "t_pi", "t_avg"]
    preds_by_rule = {r: np.zeros_like(y) for r in rule_names}
    thresh_by_rule = {r: [] for r in rule_names}
    f1_by_rule = {r: [] for r in rule_names}

    for k in range(5):
        tr = folds != k
        va = folds == k
        t_cv_k, f1_star_k = best_threshold_on_subset(y[tr], p[tr], THRESH_GRID)
        t_pi_k = float(f1_star_k / 2.0)
        t_avg_k = float(0.5 * (t_cv_k + t_pi_k))

        fold_map = {"t_cv": t_cv_k, "t_pi": t_pi_k, "t_avg": t_avg_k}
        for r, t_k in fold_map.items():
            va_pred = (p[va] >= t_k).astype(np.int64)
            preds_by_rule[r][va] = va_pred
            thresh_by_rule[r].append(round(t_k, 6))
            f1_by_rule[r].append(float(f1_score(y[va], va_pred, zero_division=0)))

    # Full-OOF lock threshold under each rule
    t_cv_full, f1_star_full = best_threshold_on_subset(y, p, THRESH_GRID)
    t_pi_full = float(f1_star_full / 2.0)
    t_avg_full = float(0.5 * (t_cv_full + t_pi_full))
    full_t_map = {"t_cv": t_cv_full, "t_pi": t_pi_full, "t_avg": t_avg_full}

    rule_results = {}
    for r in rule_names:
        pr = preds_by_rule[r]
        ts = np.asarray(thresh_by_rule[r], dtype=np.float64)
        fs = np.asarray(f1_by_rule[r], dtype=np.float64)
        t_lock = round(full_t_map[r], 4)
        lock_pred = (p >= t_lock).astype(np.int64)
        rule_results[r] = {
            "rule": r,
            "nested_oof_f1": float(f1_score(y, pr, zero_division=0)),
            "fold_f1_mean": float(fs.mean()),
            "fold_f1_std": float(fs.std(ddof=1)),
            "fold_f1s": [round(float(x), 6) for x in fs],
            "fold_thresh_mean": float(ts.mean()),
            "fold_thresh_std": float(ts.std(ddof=1)),
            "fold_thresholds": [round(float(x), 5) for x in ts],
            "precision_nested": float(precision_score(y, pr, zero_division=0)),
            "recall_nested": float(recall_score(y, pr, zero_division=0)),
            "accuracy_nested": float(accuracy_score(y, pr)),
            "oof_pos_rate_nested": float(pr.mean()),
            "full_oof_lock_thresh": t_lock,
            "full_oof_f1_at_lock": float(f1_score(y, lock_pred, zero_division=0)),
            "full_oof_prec_at_lock": float(precision_score(y, lock_pred, zero_division=0)),
            "full_oof_rec_at_lock": float(recall_score(y, lock_pred, zero_division=0)),
            "full_oof_acc_at_lock": float(accuracy_score(y, lock_pred)),
            "full_oof_pos_rate_at_lock": float(lock_pred.mean()),
        }

    # Select rule with best nested CV F1 and lowest threshold variance:
    # Consider only eligible rules (t_pi & t_avg require calibrated probabilities).
    eligible = rule_names if is_calibrated else ["t_cv"]
    best_f1 = max(rule_results[r]["nested_oof_f1"] for r in eligible)
    # Within 0.0005 of best nested CV F1, prefer lowest fold_thresh_std for stability
    near_best = [r for r in eligible if rule_results[r]["nested_oof_f1"] >= best_f1 - 0.0005]
    chosen_rule = min(near_best, key=lambda r: (rule_results[r]["fold_thresh_std"], -rule_results[r]["nested_oof_f1"]))
    t_final = float(rule_results[chosen_rule]["full_oof_lock_thresh"])

    boot = run_bootstrap_analysis(y, p, THRESH_GRID, n_boot=1000, seed=SEED)
    boot["curves_df"].to_csv(OUTPUTS_DIR / "phase6_threshold_curves.csv", index=False)

    return {
        "is_calibrated": is_calibrated,
        "mean_oof_prob": mean_p,
        "train_base_rate": base_rate,
        "mean_prob_diff": mean_p - base_rate,
        "brier_score": float(brier_score_loss(y, p)),
        "ece_15": expected_calibration_error(y, p, n_bins=15),
        "rules": rule_results,
        "chosen_rule": chosen_rule,
        "t_final": t_final,
        "bootstrap": {k: v for k, v in boot.items() if k != "curves_df"},
    }


# ---------------------------------------------------------------------------
# Part B: Leak-Free 100% Feature Pipeline & Multi-Seed Refit Engine
# ---------------------------------------------------------------------------

def build_full100_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: np.ndarray,
    groups: list[str] | set[str],
    cat_as_str: bool = False,
    te_smoothing: float = 20.0,
    inner_splits: int = 5,
    inner_seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Build leak-free (X_train_100, X_test) on all 50,000 rows:
      - Stateless groups: computed directly.
      - G5_group_aggs & G6a_freq: fit on all 50,000 train rows, applied to train & test.
      - G6c_nested_te: train rows encoded strictly via internal K-fold OOF on 50,000 rows
        (zero direct leakage); test rows mapped via smoothed stats fit on all 50,000 rows.
    """
    group_set = set(groups)
    unknown = group_set - set(ALL_FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown feature groups: {unknown}")

    X_tr, cat_cols = _add_stateless_groups(train, group_set)
    X_te, _ = _add_stateless_groups(test, group_set)
    # Dummy 1-row validation frame solely to reuse the verified feature_engineering helpers
    va_dummy_raw = train.iloc[:1].reset_index(drop=True)
    X_va_dummy, _ = _add_stateless_groups(va_dummy_raw, group_set)

    if "G5_group_aggs" in group_set:
        _add_group_aggs(train, va_dummy_raw, test, X_tr, X_va_dummy, X_te)

    if "G6a_freq" in group_set:
        _add_freq_encoding(train, va_dummy_raw, test, X_tr, X_va_dummy, X_te)

    if "G6c_nested_te" in group_set:
        _add_nested_target_encoding(
            train,
            va_dummy_raw,
            test,
            y_tr=y,
            X_tr=X_tr,
            X_va=X_va_dummy,
            X_te=X_te,
            smoothing=te_smoothing,
            inner_splits=inner_splits,
            inner_seed=inner_seed,
        )

    cat_cols = list(dict.fromkeys(cat_cols))
    if cat_as_str:
        for c in cat_cols:
            X_tr[c] = X_tr[c].astype(str)
            X_te[c] = X_te[c].astype(str)
    else:
        for c in cat_cols:
            tr_str = X_tr[c].astype(str)
            cats = sorted(tr_str.unique().tolist())
            dtype = pd.CategoricalDtype(categories=cats)
            X_tr[c] = tr_str.astype(dtype)
            X_te[c] = X_te[c].astype(str).astype(dtype)

    assert ID_COL not in X_tr.columns and TARGET_COL not in X_tr.columns
    assert list(X_tr.columns) == list(X_te.columns)
    return X_tr, X_te, cat_cols


def parse_iter_from_notes(notes: str) -> float | None:
    if not isinstance(notes, str):
        return None
    for pat in (r"mean_best_iter=([0-9.]+)", r"iter=([0-9.]+)", r"median_ep=([0-9.]+)", r"mean_ep=([0-9.]+)"):
        m = re.search(pat, notes)
        if m:
            return float(m.group(1))
    return None


def resolve_model_spec(
    model_name: str,
    val_df: pd.DataFrame,
    p4_params: dict,
    p5_10f_meta: dict,
) -> dict:
    """Resolve exact model family, feature groups, hyperparameters, and recovered CV iteration/epoch count."""
    row_sub = val_df[val_df["run_name"] == model_name]
    notes = str(row_sub.iloc[0]["notes"]) if len(row_sub) > 0 else ""
    mean_iter = parse_iter_from_notes(notes)

    # Check optional Phase 5 10-fold upgraded models first
    if model_name in p5_10f_meta:
        m = p5_10f_meta[model_name]
        return dict(m)

    # Phase 4 tuned models
    if model_name == "p4_tuned_lgb":
        cfg = p4_params["lightgbm"]
        return {
            "family": "lightgbm",
            "groups": list(cfg["groups"]),
            "params": dict(cfg["best_params"], objective="binary", subsample_freq=1, extra_trees=False),
            "mean_best_iter": mean_iter,
        }
    if model_name == "p4_tuned_lgb_et":
        cfg = p4_params["lightgbm_et"]
        return {
            "family": "lightgbm",
            "groups": list(cfg["groups"]),
            "params": dict(cfg["best_params"], objective="binary", subsample_freq=1, extra_trees=True),
            "mean_best_iter": mean_iter,
        }
    if model_name == "p4_tuned_xgb":
        cfg = p4_params["xgboost"]
        return {
            "family": "xgboost",
            "groups": list(cfg["groups"]),
            "params": dict(
                cfg["best_params"],
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                enable_categorical=True,
            ),
            "mean_best_iter": mean_iter,
        }
    if model_name == "p4_tuned_catboost":
        cfg = p4_params["catboost"]
        return {
            "family": "catboost",
            "groups": list(cfg["groups"]),
            "params": dict(cfg["best_params"], loss_function="Logloss", eval_metric="Logloss"),
            "mean_best_iter": mean_iter,
        }

    # Phase 3 models (exact specs from src/phase3_models.py and src/phase3_nn.py)
    p3_lgb_base = dict(
        objective="binary",
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=0.5,
        reg_lambda=2.0,
        extra_trees=False,
    )
    p3_xgb_base = dict(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        enable_categorical=True,
        max_cat_to_onehot=4,
        learning_rate=0.03,
        max_depth=5,
        min_child_weight=10.0,
        colsample_bytree=0.7,
        subsample=0.8,
        reg_alpha=0.5,
        reg_lambda=5.0,
    )
    p3_cb_base = dict(
        loss_function="Logloss",
        eval_metric="Logloss",
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=5.0,
        random_strength=1.0,
        bagging_temperature=0.5,
    )

    p3_registry = {
        "p3_catboost_core": ("catboost", list(CORE_FEATURE_GROUPS), p3_cb_base),
        "p3_catboost_core_G6b": ("catboost", list(CORE_FEATURE_GROUPS) + ["G6b_num_as_cat"], p3_cb_base),
        "p3_catboost_core_G6b_G1": (
            "catboost",
            list(CORE_FEATURE_GROUPS) + ["G6b_num_as_cat", "G1_recency_waves"],
            p3_cb_base,
        ),
        "p3_lgb_reg_core": ("lightgbm", list(CORE_FEATURE_GROUPS), p3_lgb_base),
        "p3_lgb_reg_core_G1": ("lightgbm", list(CORE_FEATURE_GROUPS) + ["G1_recency_waves"], p3_lgb_base),
        "p3_lgb_reg_core_G6c": ("lightgbm", list(CORE_FEATURE_GROUPS) + ["G6c_nested_te"], p3_lgb_base),
        "p3_lgb_extratrees": (
            "lightgbm",
            list(CORE_FEATURE_GROUPS) + ["G1_recency_waves"],
            dict(p3_lgb_base, extra_trees=True),
        ),
        "p3_xgb_reg_core": ("xgboost", list(CORE_FEATURE_GROUPS), p3_xgb_base),
        "p3_xgb_reg_core_G1": ("xgboost", list(CORE_FEATURE_GROUPS) + ["G1_recency_waves"], p3_xgb_base),
        "p3_xgb_reg_core_G6c": ("xgboost", list(CORE_FEATURE_GROUPS) + ["G6c_nested_te"], p3_xgb_base),
        "p3_hgb_core": (
            "histgb",
            list(CORE_FEATURE_GROUPS),
            dict(
                loss="log_loss",
                learning_rate=0.04,
                max_leaf_nodes=31,
                min_samples_leaf=40,
                l2_regularization=3.0,
                categorical_features="from_dtype",
            ),
        ),
        "p3_spline_lr": (
            "spline_lr",
            list(CORE_FEATURE_GROUPS) + ["G1_recency_waves", "G6c_nested_te", "G_poutcome_housing"],
            dict(C=0.15, n_knots=6, degree=3),
        ),
        "p3_rf_core": (
            "rf",
            list(CORE_FEATURE_GROUPS),
            dict(n_estimators=300, max_depth=14, min_samples_leaf=10, max_features="sqrt"),
        ),
        "p3_et_core": (
            "et",
            list(CORE_FEATURE_GROUPS),
            dict(n_estimators=300, max_depth=16, min_samples_leaf=10, max_features="sqrt"),
        ),
        "p3_pytorch_resnet": (
            "pytorch_resnet",
            list(CORE_FEATURE_GROUPS) + ["G1_recency_waves", "G6c_nested_te", "G_poutcome_housing"],
            dict(hidden_dim=192, n_blocks=2, dropout=0.25, emb_dropout=0.10, lr=1.5e-3, weight_decay=3e-4, batch_size=512, t_max=35),
        ),
    }

    if model_name in p3_registry:
        fam, grps, prm = p3_registry[model_name]
        return {
            "family": fam,
            "groups": grps,
            "params": dict(prm),
            "mean_best_iter": mean_iter,
        }

    raise KeyError(f"No 100%-refit recipe found for model '{model_name}'.")


def refit_model_full100(
    model_name: str,
    spec: dict,
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: np.ndarray,
    seeds: list[int] = REFIT_SEEDS,
) -> tuple[np.ndarray, dict, pd.DataFrame | None]:
    """
    Refit a single ensemble member on 100% of train.csv (50,000 rows) across `seeds`
    and return (avg_test_probs, refit_metadata, optional_feature_importance_df).
    """
    t0 = time.time()
    fam = spec["family"]
    groups = spec["groups"]
    params = dict(spec["params"])
    mean_iter = spec.get("mean_best_iter")
    uses_te = "G6c_nested_te" in set(groups)

    cat_as_str = fam in ("catboost", "spline_lr", "rf", "et", "pytorch_resnet")
    test_preds = np.zeros(len(test), dtype=np.float64)
    seed_means = []
    imp_accum: np.ndarray | None = None
    feat_names: list[str] | None = None
    fixed_budget = None

    # Pre-build features once if no random inner TE is used; if G6c_nested_te is used,
    # rebuild per seed with seed-specific internal 5-fold OOF splits for extra variance reduction!
    cached_X = None
    if not uses_te:
        cached_X = build_full100_features(train, test, y, groups, cat_as_str=cat_as_str)

    if fam == "lightgbm":
        assert mean_iter is not None and mean_iter > 0, f"Missing mean_best_iter for {model_name}"
        fixed_budget = max(10, int(round(mean_iter * 1.10)))
        print(
            f"  [Refit 100%] {model_name:<26s} | LightGBM | mean_iter={mean_iter:.1f} -> "
            f"n_estimators={fixed_budget} (no early stopping) | {len(seeds)} seeds | TE={uses_te}"
        )
        for s_idx, s in enumerate(seeds):
            if uses_te:
                X_tr, X_te, _ = build_full100_features(
                    train, test, y, groups, cat_as_str=False, inner_splits=5, inner_seed=s
                )
            else:
                X_tr, X_te, _ = cached_X
            mdl = lgb.LGBMClassifier(
                n_estimators=fixed_budget,
                random_state=s,
                n_jobs=-1,
                verbose=-1,
                **params,
            )
            mdl.fit(X_tr, y)
            p_s = mdl.predict_proba(X_te)[:, 1].astype(np.float64)
            test_preds += p_s / len(seeds)
            seed_means.append(float(p_s.mean()))
            gains = mdl.booster_.feature_importance(importance_type="gain").astype(np.float64)
            if imp_accum is None:
                imp_accum = gains / len(seeds)
                feat_names = list(X_tr.columns)
            else:
                imp_accum += gains / len(seeds)

    elif fam == "xgboost":
        assert mean_iter is not None and mean_iter > 0, f"Missing mean_best_iter for {model_name}"
        fixed_budget = max(10, int(round(mean_iter * 1.10)))
        print(
            f"  [Refit 100%] {model_name:<26s} | XGBoost  | mean_iter={mean_iter:.1f} -> "
            f"n_estimators={fixed_budget} (no early stopping) | {len(seeds)} seeds | TE={uses_te}"
        )
        for s in seeds:
            if uses_te:
                X_tr, X_te, _ = build_full100_features(
                    train, test, y, groups, cat_as_str=False, inner_splits=5, inner_seed=s
                )
            else:
                X_tr, X_te, _ = cached_X
            mdl = XGBClassifier(
                n_estimators=fixed_budget,
                random_state=s,
                n_jobs=-1,
                **params,
            )
            mdl.fit(X_tr, y, verbose=False)
            p_s = mdl.predict_proba(X_te)[:, 1].astype(np.float64)
            test_preds += p_s / len(seeds)
            seed_means.append(float(p_s.mean()))
            score_dict = mdl.get_booster().get_score(importance_type="total_gain")
            gains = np.array([float(score_dict.get(c, 0.0)) for c in X_tr.columns], dtype=np.float64)
            if imp_accum is None:
                imp_accum = gains / len(seeds)
                feat_names = list(X_tr.columns)
            else:
                imp_accum += gains / len(seeds)

    elif fam == "catboost":
        assert mean_iter is not None and mean_iter > 0, f"Missing mean_best_iter for {model_name}"
        fixed_budget = max(10, int(round(mean_iter * 1.10)))
        print(
            f"  [Refit 100%] {model_name:<26s} | CatBoost | mean_iter={mean_iter:.1f} -> "
            f"iterations={fixed_budget} (use_best_model=False) | {len(seeds)} seeds | TE={uses_te}"
        )
        for s in seeds:
            if uses_te:
                X_tr, X_te, cat_cols = build_full100_features(
                    train, test, y, groups, cat_as_str=True, inner_splits=5, inner_seed=s
                )
            else:
                X_tr, X_te, cat_cols = cached_X
            mdl = CatBoostClassifier(
                iterations=fixed_budget,
                random_seed=s,
                thread_count=-1,
                verbose=0,
                **params,
            )
            mdl.fit(X_tr, y, cat_features=cat_cols, use_best_model=False)
            p_s = mdl.predict_proba(X_te)[:, 1].astype(np.float64)
            test_preds += p_s / len(seeds)
            seed_means.append(float(p_s.mean()))
            gains = np.asarray(mdl.get_feature_importance(type="PredictionValuesChange"), dtype=np.float64)
            if imp_accum is None:
                imp_accum = gains / len(seeds)
                feat_names = list(X_tr.columns)
            else:
                imp_accum += gains / len(seeds)

    elif fam == "histgb":
        assert mean_iter is not None and mean_iter > 0, f"Missing mean_best_iter for {model_name}"
        fixed_budget = max(10, int(round(mean_iter * 1.10)))
        print(
            f"  [Refit 100%] {model_name:<26s} | HistGB   | mean_iter={mean_iter:.1f} -> "
            f"max_iter={fixed_budget} (early_stopping=False) | {len(seeds)} seeds"
        )
        X_tr, X_te, _ = cached_X
        for s in seeds:
            mdl = HistGradientBoostingClassifier(
                max_iter=fixed_budget,
                early_stopping=False,
                random_state=s,
                **params,
            )
            mdl.fit(X_tr, y)
            p_s = mdl.predict_proba(X_te)[:, 1].astype(np.float64)
            test_preds += p_s / len(seeds)
            seed_means.append(float(p_s.mean()))

    elif fam == "spline_lr":
        print(f"  [Refit 100%] {model_name:<26s} | SplineLR | exact pipeline + poutcome_housing | {len(seeds)} seeds")
        for s in seeds:
            X_tr, X_te, cat_cols = build_full100_features(
                train, test, y, groups, cat_as_str=True, inner_splits=5, inner_seed=s
            )
            num_cols = [c for c in X_tr.columns if c not in cat_cols]
            bin_cols = [c for c in num_cols if X_tr[c].nunique(dropna=True) <= 2]
            cont_cols = [c for c in num_cols if c not in bin_cols]

            cont_pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("qt", QuantileTransformer(n_quantiles=500, output_distribution="uniform", random_state=s)),
                    ("spline", SplineTransformer(n_knots=params["n_knots"], degree=params["degree"], include_bias=False)),
                    ("sc", StandardScaler()),
                ]
            )
            bin_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent"))])
            cat_pipe = OneHotEncoder(handle_unknown="ignore", min_frequency=15, sparse_output=False)
            pre = ColumnTransformer(
                [("cont", cont_pipe, cont_cols), ("bin", bin_pipe, bin_cols), ("cat", cat_pipe, cat_cols)],
                remainder="drop",
            )
            clf = Pipeline(
                [
                    ("pre", pre),
                    ("lr", LogisticRegression(C=params["C"], max_iter=1000, solver="lbfgs", random_state=s)),
                ]
            )
            clf.fit(X_tr, y)
            p_s = clf.predict_proba(X_te)[:, 1].astype(np.float64)
            test_preds += p_s / len(seeds)
            seed_means.append(float(p_s.mean()))

    elif fam in ("rf", "et"):
        cls = RandomForestClassifier if fam == "rf" else ExtraTreesClassifier
        print(f"  [Refit 100%] {model_name:<26s} | {fam.upper():<8s} | 300 trees | {len(seeds)} seeds")
        X_tr, X_te, cat_cols = cached_X
        num_cols = [c for c in X_tr.columns if c not in cat_cols]
        for s in seeds:
            pre = ColumnTransformer(
                [
                    ("num", SimpleImputer(strategy="median"), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ]
            )
            pipe = Pipeline([("pre", pre), ("clf", cls(n_jobs=-1, random_state=s, **params))])
            pipe.fit(X_tr, y)
            p_s = pipe.predict_proba(X_te)[:, 1].astype(np.float64)
            test_preds += p_s / len(seeds)
            seed_means.append(float(p_s.mean()))

    elif fam == "pytorch_resnet":
        base_ep = mean_iter if (mean_iter is not None and mean_iter > 0) else 9.0
        fixed_budget = max(5, int(round(base_ep * 1.05)))
        nn_seeds = seeds[:5]
        torch.set_num_threads(min(8, torch.get_num_threads()))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(
            f"  [Refit 100%] {model_name:<26s} | ResNet   | base_ep={base_ep:.1f} -> "
            f"epochs={fixed_budget} (T_max={params['t_max']}) | {len(nn_seeds)} seeds | device={device}"
        )
        for s in nn_seeds:
            X_tr, X_te, cat_cols = build_full100_features(
                train, test, y, groups, cat_as_str=True, inner_splits=5, inner_seed=s
            )
            num_cols = [c for c in X_tr.columns if c not in cat_cols]
            imp = SimpleImputer(strategy="median")
            qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=s)
            sc = StandardScaler()
            tr_num = np.clip(sc.fit_transform(qt.fit_transform(imp.fit_transform(X_tr[num_cols]))), -5.0, 5.0).astype(
                np.float32
            )
            te_num = np.clip(sc.transform(qt.transform(imp.transform(X_te[num_cols]))), -5.0, 5.0).astype(np.float32)

            tr_cat_list, te_cat_list, cards = [], [], []
            for c in cat_cols:
                uniq = sorted(X_tr[c].astype(str).unique().tolist())
                mapping = {v: i + 1 for i, v in enumerate(uniq)}
                cards.append(len(uniq))
                tr_cat_list.append(X_tr[c].astype(str).map(mapping).fillna(0).to_numpy(dtype=np.int64))
                te_cat_list.append(X_te[c].astype(str).map(mapping).fillna(0).to_numpy(dtype=np.int64))
            tr_cat = np.stack(tr_cat_list, axis=1)
            te_cat = np.stack(te_cat_list, axis=1)

            torch.manual_seed(s)
            np.random.seed(s)
            model = TabularResNet(
                num_dim=tr_num.shape[1],
                cat_cardinalities=cards,
                hidden_dim=params["hidden_dim"],
                n_blocks=params["n_blocks"],
                dropout=params["dropout"],
                emb_dropout=params["emb_dropout"],
            ).to(device)

            ds_tr = TensorDataset(
                torch.from_numpy(tr_num),
                torch.from_numpy(tr_cat),
                torch.from_numpy(y.astype(np.float32)),
            )
            gen = torch.Generator()
            gen.manual_seed(s)
            loader = DataLoader(ds_tr, batch_size=params["batch_size"], shuffle=True, generator=gen, drop_last=False)
            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=params["t_max"], eta_min=1e-5)

            for _ in range(fixed_budget):
                model.train()
                for bx_num, bx_cat, by in loader:
                    bx_num, bx_cat, by = bx_num.to(device), bx_cat.to(device), by.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(bx_num, bx_cat), by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                scheduler.step()

            model.eval()
            with torch.no_grad():
                p_s = (
                    torch.sigmoid(model(torch.from_numpy(te_num).to(device), torch.from_numpy(te_cat).to(device)))
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            test_preds += p_s / len(nn_seeds)
            seed_means.append(float(p_s.mean()))
    else:
        raise ValueError(f"Unsupported model family: {fam}")

    assert test_preds.shape == (len(test),) and np.all(np.isfinite(test_preds))
    np.save(TEST_PRED_DIR / f"full100_{model_name}.npy", test_preds)
    elapsed = time.time() - t0

    kfold_test_path = TEST_PRED_DIR / f"{model_name}.npy"
    kfold_corr = float(np.corrcoef(test_preds, np.load(kfold_test_path))[0, 1]) if kfold_test_path.exists() else np.nan
    kfold_mean = float(np.load(kfold_test_path).mean()) if kfold_test_path.exists() else np.nan
    print(
        f"    -> Saved models/test/full100_{model_name}.npy | mean={test_preds.mean():.5f} "
        f"(kfold mean={kfold_mean:.5f}, r={kfold_corr:.5f}) | {elapsed:.1f}s"
    )

    imp_df = None
    if imp_accum is not None and feat_names is not None:
        imp_df = pd.DataFrame({"feature": feat_names, "importance": imp_accum}).sort_values(
            "importance", ascending=False
        ).reset_index(drop=True)

    meta = {
        "model": model_name,
        "family": fam,
        "groups": groups,
        "mean_best_iter_cv": mean_iter,
        "refit_fixed_budget": fixed_budget,
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "full100_test_mean": float(test_preds.mean()),
        "kfold_test_mean": kfold_mean,
        "corr_with_kfold_test": kfold_corr,
        "seed_means": seed_means,
        "elapsed_sec": round(elapsed, 2),
    }
    return test_preds, meta, imp_df


def apply_ensemble_to_preds(winner: dict, pred_map: dict[str, np.ndarray]) -> np.ndarray:
    """Apply exact winning ensemble weights/stacker to a dictionary of test predictions."""
    strat = winner["strategy"]
    models = winner["models"]

    if strat.startswith("ens_meta_lr"):
        P = np.column_stack([clip_probs(pred_map[m]) for m in models])
        Z = np.column_stack([safe_logit(pred_map[m]) for m in models])
        if winner.get("add_disagreement", False):
            X = np.hstack([Z, np.std(P, axis=1, keepdims=True), (np.max(P, axis=1) - np.min(P, axis=1))[:, None]])
        else:
            X = Z
        w = np.asarray(winner["raw_coefs_mean"], dtype=np.float64)
        b = float(winner["raw_intercept_mean"])
        return safe_sigmoid(X @ w + b)

    weights = np.asarray(winner["weights_mean"], dtype=np.float64)
    active_idx = [i for i, w in enumerate(weights) if w > 0.01]
    w_act = weights[active_idx]
    w_act = w_act / w_act.sum()
    act_models = [models[i] for i in active_idx]

    if "logit" in strat:
        Z = np.column_stack([safe_logit(pred_map[m]) for m in act_models])
        return safe_sigmoid(Z @ w_act)
    else:
        P = np.column_stack([clip_probs(pred_map[m]) for m in act_models])
        return P @ w_act


def apply_calibrator(probs: np.ndarray, cal_info: dict) -> np.ndarray:
    cname = cal_info["chosen_calibrator"]
    p = clip_probs(probs)
    if cname == "none":
        return p
    params = cal_info["chosen_params"]
    if cname == "platt":
        return safe_sigmoid(float(params["a_mean"]) * safe_logit(p) + float(params["b_mean"]))
    if cname == "temperature":
        return safe_sigmoid(safe_logit(p) / float(params["T_mean"]))
    if cname == "isotonic":
        out = np.zeros_like(p)
        curves = params["fold_curves"]
        for c in curves:
            out += np.interp(p, np.asarray(c["x"]), np.asarray(c["y"])) / len(curves)
        return clip_probs(out)
    raise ValueError(f"Unknown calibrator: {cname}")


def summarize_distribution(name: str, probs: np.ndarray, threshold: float) -> dict:
    p = np.asarray(probs, dtype=np.float64)
    preds = (p >= threshold).astype(np.int64)
    return {
        "source": name,
        "n": int(len(p)),
        "mean": round(float(p.mean()), 6),
        "std": round(float(p.std()), 6),
        "p50": round(float(np.percentile(p, 50)), 6),
        "p80": round(float(np.percentile(p, 80)), 6),
        "p90": round(float(np.percentile(p, 90)), 6),
        "p95": round(float(np.percentile(p, 95)), 6),
        "pos_count": int(preds.sum()),
        "pos_rate": round(float(preds.mean()), 6),
    }


def main() -> None:
    set_global_seed(SEED)
    ensure_dirs()
    train, test = load_data()
    folds = load_folds()
    y = train[TARGET_COL].values.astype(np.int64)

    p5_path = OUTPUTS_DIR / "phase5_ensemble_summary.json"
    assert p5_path.exists(), "Run src/phase5_ensemble.py first!"
    p5_summary = json.loads(p5_path.read_text(encoding="utf-8"))

    p4_params_path = OUTPUTS_DIR / "phase4_best_params.json"
    p4_params = json.loads(p4_params_path.read_text(encoding="utf-8")) if p4_params_path.exists() else {}
    p5_10f_path = OUTPUTS_DIR / "phase5_10fold_meta.json"
    p5_10f_meta = json.loads(p5_10f_path.read_text(encoding="utf-8")) if p5_10f_path.exists() else {}
    val_df = pd.read_csv(OUTPUTS_DIR / "validation_results.csv")
    inv_df = pd.read_csv(OUTPUTS_DIR / "phase5_model_inventory.csv")

    oof_ens = np.load(OOF_DIR / "ensemble_kfold.npy")
    test_kfold = np.load(TEST_PRED_DIR / "ensemble_kfold.npy")

    print("=" * 115)
    print("PHASE 6A: CALIBRATION VERIFICATION & MULTI-RULE NESTED CV THRESHOLD OPTIMIZATION")
    print("=" * 115)

    # Explicit audit of any uncalibrated/class-weighted model in Phase 3-4
    miscal = inv_df[inv_df["mean_prob_diff"].abs() > 0.01]
    if len(miscal) > 0:
        print("\nExplicit Note — Uncalibrated / Class-Weighted Models Detected in Phase 3-4:")
        for _, r in miscal.iterrows():
            print(
                f"  * {r['run_name']} ({r['model_family']}): mean(oof_prob)={r['mean_oof_prob']:.5f} vs "
                f"base_rate={y.mean():.5f} (diff={r['mean_prob_diff']:+.5f}), LL={r['log_loss']:.6f} -> EXCLUDED from ensemble."
            )

    th_res = optimize_thresholds_nested(y, oof_ens, folds)
    print(
        f"\nWinning Ensemble OOF Calibration Check:\n"
        f"  mean(oof_prob) = {th_res['mean_oof_prob']:.6f} vs train base_rate = {th_res['train_base_rate']:.6f} "
        f"(diff = {th_res['mean_prob_diff']:+.6f})\n"
        f"  Brier score = {th_res['brier_score']:.6f} | ECE (15 bins) = {th_res['ece_15']:.6f} | "
        f"Calibrated (<0.005 diff): {th_res['is_calibrated']}"
    )

    print("\n3-Rule Nested 5-Fold CV Threshold Comparison (Scan 0.05..0.70, step 0.001):")
    rule_rows = []
    for rname in ("t_cv", "t_pi", "t_avg"):
        rr = th_res["rules"][rname]
        rule_rows.append(
            {
                "rule": rname,
                "nested_oof_f1": round(rr["nested_oof_f1"], 6),
                "fold_f1_std": round(rr["fold_f1_std"], 6),
                "fold_t_mean": round(rr["fold_thresh_mean"], 4),
                "fold_t_std": round(rr["fold_thresh_std"], 5),
                "lock_t_full": rr["full_oof_lock_thresh"],
                "precision": round(rr["precision_nested"], 5),
                "recall": round(rr["recall_nested"], 5),
                "accuracy": round(rr["accuracy_nested"], 5),
                "oof_pos_rate": round(rr["oof_pos_rate_nested"], 5),
            }
        )
    print(pd.DataFrame(rule_rows).to_string(index=False))

    b = th_res["bootstrap"]
    print(
        f"\n1,000-Sample Bootstrap Plateau Audit:\n"
        f"  Empirical OOF max F1 = {b['emp_f1_max']:.6f} | +/-0.001 plateau = "
        f"[{b['emp_plateau_001'][0]:.4f}, {b['emp_plateau_001'][1]:.4f}] (width={b['emp_plateau_width']:.4f})\n"
        f"  Bootstrap mean max F1 = {b['boot_f1_max']:.6f} at t={b['boot_best_thresh']:.4f} | "
        f"+/-0.001 plateau = [{b['boot_plateau_001'][0]:.4f}, {b['boot_plateau_001'][1]:.4f}] "
        f"(width={b['boot_plateau_width']:.4f})\n"
        f"  Bootstrap argmax t distribution: mean={b['boot_argmax_mean']:.4f}, median={b['boot_argmax_median']:.4f}, "
        f"std={b['boot_argmax_std']:.4f}, 95% CI=[{b['boot_argmax_ci95'][0]:.4f}, {b['boot_argmax_ci95'][1]:.4f}]"
    )

    chosen_rule = th_res["chosen_rule"]
    t_final = th_res["t_final"]
    in_plateau = b["boot_plateau_001"][0] <= t_final <= b["boot_plateau_001"][1]
    print(
        f"\nLOCKED THRESHOLD: rule='{chosen_rule}' -> t_final = {t_final:.4f} "
        f"(inside +/-0.001 bootstrap plateau: {in_plateau})"
    )

    # -----------------------------------------------------------------------
    # Part B: Safe Multi-Seed Refit on 100% of data/train.csv (50,000 rows)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 115)
    print("PHASE 6B: SAFE 100% MULTI-SEED REFIT (50,000 ROWS x 5 SEEDS, ZERO EARLY STOPPING)")
    print("=" * 115)

    winner = p5_summary["winner"]
    strat = winner["strategy"]
    if strat.startswith("ens_meta_lr"):
        models_to_refit = list(winner["models"])
    else:
        models_to_refit = [
            m for m, w in zip(winner["models"], winner["weights_mean"]) if float(w) > 0.01
        ]
    print(f"Winning strategy: {strat} | Models with weight > 0.01 to refit ({len(models_to_refit)}): {models_to_refit}")

    # Identify strongest GBDT in the winning ensemble (by lowest CV Log-Loss) for Phase 7 feature importance plot
    inv_ll = inv_df.set_index("run_name")["log_loss"].to_dict()
    gbdt_fams = {"lightgbm", "xgboost", "catboost"}

    full100_preds: dict[str, np.ndarray] = {}
    refit_logs = []
    gbdt_imps: dict[str, pd.DataFrame] = {}

    for m_name in models_to_refit:
        spec = resolve_model_spec(m_name, val_df, p4_params, p5_10f_meta)
        preds_100, meta, imp_df = refit_model_full100(m_name, spec, train, test, y, seeds=REFIT_SEEDS)
        full100_preds[m_name] = preds_100
        refit_logs.append(meta)
        if imp_df is not None and spec["family"] in gbdt_fams:
            gbdt_imps[m_name] = imp_df

    # Save top GBDT feature importances for Phase 7 plot
    top_gbdt_name = None
    if gbdt_imps:
        top_gbdt_name = min(gbdt_imps.keys(), key=lambda m: inv_ll.get(m, 999.0))
        top_imp_df = gbdt_imps[top_gbdt_name]
        top_imp_df.to_csv(OUTPUTS_DIR / "phase6_top_gbdt_importances.csv", index=False)
        print(f"\nSaved top-GBDT ({top_gbdt_name}) feature importances to outputs/phase6_top_gbdt_importances.csv")

    # Combine full100_<name>.npy using exact same ensemble weights + calibrator (if kept)
    raw_full100_ens = apply_ensemble_to_preds(winner, full100_preds)
    test_full100 = apply_calibrator(raw_full100_ens, p5_summary["calibration"])
    np.save(TEST_PRED_DIR / "ensemble_full100.npy", test_full100)

    # Hybrid blend: 0.5 * K-fold + 0.5 * full100
    test_hybrid = 0.5 * test_kfold + 0.5 * test_full100
    np.save(TEST_PRED_DIR / "ensemble_hybrid.npy", test_hybrid)

    print(f"\nSaved models/test/ensemble_full100.npy (mean={test_full100.mean():.6f})")
    print(f"Saved models/test/ensemble_hybrid.npy  (mean={test_hybrid.mean():.6f})")

    # -----------------------------------------------------------------------
    # Part C: Calibration & Drift Audit Before Selecting Final Test Array
    # -----------------------------------------------------------------------
    print("\n" + "=" * 115)
    print("PHASE 6C: CALIBRATION & DRIFT AUDIT (OOF vs K-FOLD vs FULL-100% vs HYBRID)")
    print("=" * 115)

    audit_rows = [
        summarize_distribution("OOF (ensemble_kfold)", oof_ens, t_final),
        summarize_distribution("(A) K-fold test (ensemble_kfold)", test_kfold, t_final),
        summarize_distribution("(B) Full-100% 5-seed (ensemble_full100)", test_full100, t_final),
        summarize_distribution("(C) Hybrid 50/50 (ensemble_hybrid)", test_hybrid, t_final),
    ]
    audit_df = pd.DataFrame(audit_rows)
    print(audit_df.to_string(index=False))

    oof_pr = audit_rows[0]["pos_rate"]
    a_pr = audit_rows[1]["pos_rate"]
    b_pr = audit_rows[2]["pos_rate"]
    c_pr = audit_rows[3]["pos_rate"]

    drift_b_vs_a_pp = (b_pr - a_pr) * 100.0
    drift_b_vs_oof_pp = (b_pr - oof_pr) * 100.0
    max_drift_pp = max(abs(drift_b_vs_a_pp), abs(drift_b_vs_oof_pp))
    corr_a_b = float(np.corrcoef(test_kfold, test_full100)[0, 1])
    mad_a_b = float(np.mean(np.abs(test_kfold - test_full100)))

    drift_flagged = max_drift_pp > 1.0
    if drift_flagged:
        selected_test_name = "ensemble_hybrid"
        selected_reason = (
            f"FLAGGED: Full-100% (B) drifted {max_drift_pp:.3f} pp (> 1.0 pp threshold; "
            f"vs K-fold: {drift_b_vs_a_pp:+.3f} pp, vs OOF: {drift_b_vs_oof_pp:+.3f} pp). "
            f"Automatically selected (C) Hybrid 50/50 (pos_rate={c_pr:.4%})."
        )
    else:
        selected_test_name = "ensemble_full100"
        selected_reason = (
            f"PASS: Full-100% (B) is tightly aligned within <= 1.0 pp "
            f"(vs K-fold: {drift_b_vs_a_pp:+.3f} pp, vs OOF: {drift_b_vs_oof_pp:+.3f} pp; "
            f"Pearson r(A,B)={corr_a_b:.6f}, MAD={mad_a_b:.6f}). "
            f"Selected (B) Full-100% 5-seed refit (pos_rate={b_pr:.4%})."
        )

    print(f"\nDrift Check -> (B) vs (A): {drift_b_vs_a_pp:+.3f} pp | (B) vs OOF: {drift_b_vs_oof_pp:+.3f} pp | r(A,B)={corr_a_b:.6f}")
    print(f"FINAL SELECTION: {selected_test_name} — {selected_reason}")

    p6_summary = {
        "threshold_optimization": th_res,
        "refit_models": refit_logs,
        "top_gbdt_for_importance": top_gbdt_name,
        "drift_audit": {
            "table": audit_rows,
            "drift_b_vs_a_pp": round(drift_b_vs_a_pp, 4),
            "drift_b_vs_oof_pp": round(drift_b_vs_oof_pp, 4),
            "max_drift_pp": round(max_drift_pp, 4),
            "drift_flagged_gt_1pp": bool(drift_flagged),
            "corr_kfold_vs_full100": round(corr_a_b, 6),
            "mad_kfold_vs_full100": round(mad_a_b, 6),
            "selected_test_array": selected_test_name,
            "selection_reason": selected_reason,
        },
        "t_final": t_final,
    }
    save_json(p6_summary, OUTPUTS_DIR / "phase6_refit_summary.json")
    print(f"Saved Phase 6 summary JSON to {OUTPUTS_DIR / 'phase6_refit_summary.json'}")


if __name__ == "__main__":
    main()
