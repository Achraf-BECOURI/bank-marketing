from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler
from xgboost import XGBClassifier

from evaluate import evaluate_oof
from feature_engineering import CORE_FEATURE_GROUPS, build_fold_features
from utils import (
    OUTPUTS_DIR,
    SEED,
    TARGET_COL,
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


def get_baseline_refs() -> tuple[float, float]:
    val_df = pd.read_csv(OUTPUTS_DIR / "validation_results.csv")
    base = val_df[val_df["run_name"] == "baseline_raw"].iloc[0]
    return float(base["log_loss"]), float(base["nested_oof_f1"])


def build_all_folds(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    groups: list[str],
    cat_as_str: bool = False,
    te_smoothing: float = 20.0,
) -> list[dict]:
    y = train[TARGET_COL].values.astype(np.int64)
    fold_data = []
    for fold in range(5):
        tr_mask = folds != fold
        va_mask = folds == fold
        tr_raw = train.iloc[tr_mask].reset_index(drop=True)
        va_raw = train.iloc[va_mask].reset_index(drop=True)
        y_tr = y[tr_mask]
        y_va = y[va_mask]
        X_tr, X_va, X_te, cat_cols = build_fold_features(
            tr_raw=tr_raw,
            va_raw=va_raw,
            te_raw=test,
            y_tr=y_tr,
            groups=groups,
            outer_fold=fold,
            cat_as_str=cat_as_str,
            te_smoothing=te_smoothing,
        )
        fold_data.append(
            {
                "fold": fold,
                "va_mask": va_mask,
                "X_tr": X_tr,
                "y_tr": y_tr,
                "X_va": X_va,
                "y_va": y_va,
                "X_te": X_te,
                "cat_cols": cat_cols,
            }
        )
    return fold_data


def finalize_run(
    run_name: str,
    model_family: str,
    groups: list[str],
    n_features: int,
    oof: np.ndarray,
    test_preds: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    baseline_ll: float,
    baseline_f1: float,
    notes: str,
    phase: str = "phase3_models",
) -> dict:
    save_predictions(run_name, oof, test_preds)
    metrics = evaluate_oof(y, oof, folds, test_probs=test_preds, n_boot=1000, seed=SEED)
    delta_ll = metrics["log_loss"] - baseline_ll
    delta_f1 = metrics["nested_oof_f1"] - baseline_f1
    feat_str = "raw_11+" + "+".join(groups) if groups else "raw_11"

    row = {
        "run_name": run_name,
        "phase": phase,
        "model_family": model_family,
        "feature_set": feat_str,
        "n_features": n_features,
        "log_loss": round(metrics["log_loss"], 6),
        "roc_auc": round(metrics["roc_auc"], 6),
        "pr_auc": round(metrics["pr_auc"], 6),
        "f1_at_05": round(metrics["f1_at_05"], 6),
        "oof_f1_global": round(metrics["oof_f1_global"], 6),
        "nested_oof_f1": round(metrics["nested_oof_f1"], 6),
        "nested_f1_std": round(metrics["nested_f1_std"], 6),
        "nested_thresh_mean": round(metrics["nested_thresh_mean"], 4),
        "nested_thresh_std": round(metrics["nested_thresh_std"], 4),
        "bootstrap_thresh": round(metrics["bootstrap_thresh"], 4),
        "bootstrap_f1_mean": round(metrics["bootstrap_f1_mean"], 6),
        "precision_nested": round(metrics["precision_nested"], 6),
        "recall_nested": round(metrics["recall_nested"], 6),
        "accuracy_nested": round(metrics["accuracy_nested"], 6),
        "oof_pos_rate": round(metrics["oof_pos_rate"], 6),
        "test_pos_rate": round(metrics["test_pos_rate"], 6),
        "delta_log_loss": round(delta_ll, 6),
        "delta_nested_f1": round(delta_f1, 6),
        "notes": notes,
    }
    log_validation_result(row)
    print(
        f"[{run_name:<28s}] {model_family:<14s} f={n_features:2d} | "
        f"LL={metrics['log_loss']:.6f} ({delta_ll:+.6f}) | "
        f"PR={metrics['pr_auc']:.6f} | ROC={metrics['roc_auc']:.6f} | "
        f"NestF1={metrics['nested_oof_f1']:.6f} ({delta_f1:+.6f}) | {notes}"
    )
    return {"run_name": run_name, "groups": list(groups), "metrics": metrics}


def run_catboost_cv(
    run_name: str,
    groups: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    baseline_ll: float,
    baseline_f1: float,
) -> dict:
    t0 = time.time()
    fold_data = build_all_folds(train, test, folds, groups, cat_as_str=True)
    y = train[TARGET_COL].values.astype(np.int64)
    oof = np.zeros(len(train), dtype=np.float64)
    test_preds = np.zeros(len(test), dtype=np.float64)
    best_iters = []

    for fd in fold_data:
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            iterations=4000,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=5.0,
            random_strength=1.0,
            bagging_temperature=0.5,
            early_stopping_rounds=100,
            random_seed=SEED + fd["fold"],
            thread_count=-1,
            verbose=0,
        )
        model.fit(
            fd["X_tr"],
            fd["y_tr"],
            cat_features=fd["cat_cols"],
            eval_set=(fd["X_va"], fd["y_va"]),
            use_best_model=True,
        )
        oof[fd["va_mask"]] = model.predict_proba(fd["X_va"])[:, 1]
        test_preds += model.predict_proba(fd["X_te"])[:, 1] / 5.0
        best_iters.append(int(model.get_best_iteration()))

    elapsed = time.time() - t0
    return finalize_run(
        run_name=run_name,
        model_family="CatBoost",
        groups=groups,
        n_features=fold_data[0]["X_tr"].shape[1],
        oof=oof,
        test_preds=test_preds,
        y=y,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        notes=f"iter={np.mean(best_iters):.0f}; {elapsed:.1f}s",
    )


def run_lgb_cv(
    run_name: str,
    groups: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    baseline_ll: float,
    baseline_f1: float,
    extra_trees: bool = False,
) -> dict:
    t0 = time.time()
    fold_data = build_all_folds(train, test, folds, groups, cat_as_str=False, te_smoothing=20.0)
    y = train[TARGET_COL].values.astype(np.int64)
    oof = np.zeros(len(train), dtype=np.float64)
    test_preds = np.zeros(len(test), dtype=np.float64)
    best_iters = []

    for fd in fold_data:
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=4000,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=0.5,
            reg_lambda=2.0,
            extra_trees=extra_trees,
            random_state=SEED + fd["fold"],
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            fd["X_tr"],
            fd["y_tr"],
            eval_X=fd["X_va"],
            eval_y=fd["y_va"],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        oof[fd["va_mask"]] = model.predict_proba(fd["X_va"])[:, 1]
        test_preds += model.predict_proba(fd["X_te"])[:, 1] / 5.0
        best_iters.append(int(model.best_iteration_))

    elapsed = time.time() - t0
    fam = "LightGBM-ET" if extra_trees else "LightGBM"
    return finalize_run(
        run_name=run_name,
        model_family=fam,
        groups=groups,
        n_features=fold_data[0]["X_tr"].shape[1],
        oof=oof,
        test_preds=test_preds,
        y=y,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        notes=f"iter={np.mean(best_iters):.0f}; extra_trees={extra_trees}; {elapsed:.1f}s",
    )


def run_xgb_cv(
    run_name: str,
    groups: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    baseline_ll: float,
    baseline_f1: float,
) -> dict:
    t0 = time.time()
    fold_data = build_all_folds(train, test, folds, groups, cat_as_str=False, te_smoothing=20.0)
    y = train[TARGET_COL].values.astype(np.int64)
    oof = np.zeros(len(train), dtype=np.float64)
    test_preds = np.zeros(len(test), dtype=np.float64)
    best_iters = []

    for fd in fold_data:
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=4,
            n_estimators=4000,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=10.0,
            colsample_bytree=0.7,
            subsample=0.8,
            reg_alpha=0.5,
            reg_lambda=5.0,
            early_stopping_rounds=80,
            random_state=SEED + fd["fold"],
            n_jobs=-1,
        )
        model.fit(
            fd["X_tr"],
            fd["y_tr"],
            eval_set=[(fd["X_va"], fd["y_va"])],
            verbose=False,
        )
        oof[fd["va_mask"]] = model.predict_proba(fd["X_va"])[:, 1]
        test_preds += model.predict_proba(fd["X_te"])[:, 1] / 5.0
        best_iters.append(int(model.best_iteration))

    elapsed = time.time() - t0
    return finalize_run(
        run_name=run_name,
        model_family="XGBoost",
        groups=groups,
        n_features=fold_data[0]["X_tr"].shape[1],
        oof=oof,
        test_preds=test_preds,
        y=y,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        notes=f"iter={np.mean(best_iters):.0f}; {elapsed:.1f}s",
    )


def run_hgb_cv(
    run_name: str,
    groups: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    baseline_ll: float,
    baseline_f1: float,
) -> dict:
    t0 = time.time()
    fold_data = build_all_folds(train, test, folds, groups, cat_as_str=False)
    y = train[TARGET_COL].values.astype(np.int64)
    oof = np.zeros(len(train), dtype=np.float64)
    test_preds = np.zeros(len(test), dtype=np.float64)
    best_iters = []

    for fd in fold_data:
        model = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.04,
            max_iter=1500,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=3.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50,
            categorical_features="from_dtype",
            random_state=SEED + fd["fold"],
        )
        model.fit(fd["X_tr"], fd["y_tr"])
        oof[fd["va_mask"]] = model.predict_proba(fd["X_va"])[:, 1]
        test_preds += model.predict_proba(fd["X_te"])[:, 1] / 5.0
        best_iters.append(int(model.n_iter_))

    elapsed = time.time() - t0
    return finalize_run(
        run_name=run_name,
        model_family="HistGB",
        groups=groups,
        n_features=fold_data[0]["X_tr"].shape[1],
        oof=oof,
        test_preds=test_preds,
        y=y,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        notes=f"iter={np.mean(best_iters):.0f}; {elapsed:.1f}s",
    )


def run_spline_lr_cv(
    run_name: str,
    groups: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    baseline_ll: float,
    baseline_f1: float,
) -> dict:
    t0 = time.time()
    fold_data = build_all_folds(train, test, folds, groups, cat_as_str=True, te_smoothing=20.0)
    y = train[TARGET_COL].values.astype(np.int64)
    oof = np.zeros(len(train), dtype=np.float64)
    test_preds = np.zeros(len(test), dtype=np.float64)

    for fd in fold_data:
        X_tr, X_va, X_te = fd["X_tr"], fd["X_va"], fd["X_te"]
        cat_cols = fd["cat_cols"]
        num_cols = [c for c in X_tr.columns if c not in cat_cols]
        bin_cols = [c for c in num_cols if X_tr[c].nunique(dropna=True) <= 2]
        cont_cols = [c for c in num_cols if c not in bin_cols]

        cont_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "qt",
                    QuantileTransformer(
                        n_quantiles=500,
                        output_distribution="uniform",
                        random_state=SEED + fd["fold"],
                    ),
                ),
                ("spline", SplineTransformer(n_knots=6, degree=3, include_bias=False)),
                ("sc", StandardScaler()),
            ]
        )
        bin_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent"))])
        cat_pipe = OneHotEncoder(handle_unknown="ignore", min_frequency=15, sparse_output=False)

        pre = ColumnTransformer(
            [
                ("cont", cont_pipe, cont_cols),
                ("bin", bin_pipe, bin_cols),
                ("cat", cat_pipe, cat_cols),
            ],
            remainder="drop",
        )
        clf = Pipeline(
            [
                ("pre", pre),
                ("lr", LogisticRegression(C=0.15, max_iter=1000, solver="lbfgs", random_state=SEED + fd["fold"])),
            ]
        )
        clf.fit(X_tr, fd["y_tr"])
        oof[fd["va_mask"]] = clf.predict_proba(X_va)[:, 1]
        test_preds += clf.predict_proba(X_te)[:, 1] / 5.0

    elapsed = time.time() - t0
    return finalize_run(
        run_name=run_name,
        model_family="SplineLR",
        groups=groups,
        n_features=fold_data[0]["X_tr"].shape[1],
        oof=oof,
        test_preds=test_preds,
        y=y,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        notes=f"C=0.15; knots=6; {elapsed:.1f}s",
    )


def run_rf_et_cv(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    baseline_ll: float,
    baseline_f1: float,
) -> list[dict]:
    groups = list(CORE_FEATURE_GROUPS)
    fold_data = build_all_folds(train, test, folds, groups, cat_as_str=True)
    y = train[TARGET_COL].values.astype(np.int64)
    results = []

    for run_name, fam, make_clf in [
        (
            "p3_rf_core",
            "RandomForest",
            lambda s: RandomForestClassifier(
                n_estimators=300,
                max_depth=14,
                min_samples_leaf=10,
                max_features="sqrt",
                n_jobs=-1,
                random_state=s,
            ),
        ),
        (
            "p3_et_core",
            "ExtraTrees",
            lambda s: ExtraTreesClassifier(
                n_estimators=300,
                max_depth=16,
                min_samples_leaf=10,
                max_features="sqrt",
                n_jobs=-1,
                random_state=s,
            ),
        ),
    ]:
        t0 = time.time()
        oof = np.zeros(len(train), dtype=np.float64)
        test_preds = np.zeros(len(test), dtype=np.float64)
        for fd in fold_data:
            cat_cols = fd["cat_cols"]
            num_cols = [c for c in fd["X_tr"].columns if c not in cat_cols]
            pre = ColumnTransformer(
                [
                    ("num", SimpleImputer(strategy="median"), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ]
            )
            pipe = Pipeline([("pre", pre), ("clf", make_clf(SEED + fd["fold"]))])
            pipe.fit(fd["X_tr"], fd["y_tr"])
            oof[fd["va_mask"]] = pipe.predict_proba(fd["X_va"])[:, 1]
            test_preds += pipe.predict_proba(fd["X_te"])[:, 1] / 5.0
        elapsed = time.time() - t0
        results.append(
            finalize_run(
                run_name=run_name,
                model_family=fam,
                groups=groups,
                n_features=fold_data[0]["X_tr"].shape[1],
                oof=oof,
                test_preds=test_preds,
                y=y,
                folds=folds,
                baseline_ll=baseline_ll,
                baseline_f1=baseline_f1,
                notes=f"untuned_300trees; {elapsed:.1f}s",
            )
        )
    return results


def main() -> None:
    set_global_seed(SEED)
    ensure_dirs()
    train, test = load_data()
    folds = load_folds()
    baseline_ll, baseline_f1 = get_baseline_refs()

    print("=" * 105)
    print("PHASE 3: DIVERSE MODEL FAMILIES & FAMILY-SPECIFIC FEATURE ABLATIONS (LOCKED 5 FOLDS)")
    print(f"Core feature groups locked: {CORE_FEATURE_GROUPS}")
    print("=" * 105)

    # 1. CatBoost controlled feature ablations
    print("\n--- 3.1 CatBoost Controlled Feature Ablations ---")
    cb_runs = [
        run_catboost_cv("p3_catboost_core", list(CORE_FEATURE_GROUPS), train, test, folds, baseline_ll, baseline_f1),
        run_catboost_cv(
            "p3_catboost_core_G6b",
            list(CORE_FEATURE_GROUPS) + ["G6b_num_as_cat"],
            train,
            test,
            folds,
            baseline_ll,
            baseline_f1,
        ),
        run_catboost_cv(
            "p3_catboost_core_G6b_G1",
            list(CORE_FEATURE_GROUPS) + ["G6b_num_as_cat", "G1_recency_waves"],
            train,
            test,
            folds,
            baseline_ll,
            baseline_f1,
        ),
    ]
    best_cb = min(cb_runs, key=lambda r: r["metrics"]["log_loss"])
    print(f"  -> Best CatBoost feature set: {best_cb['run_name']} (LL={best_cb['metrics']['log_loss']:.6f})")

    # 2. LightGBM regularized controlled feature ablations + extra_trees diversity
    print("\n--- 3.2 LightGBM Regularized Ablations & Extra-Trees Diversity ---")
    lgb_runs = [
        run_lgb_cv("p3_lgb_reg_core", list(CORE_FEATURE_GROUPS), train, test, folds, baseline_ll, baseline_f1),
        run_lgb_cv(
            "p3_lgb_reg_core_G1",
            list(CORE_FEATURE_GROUPS) + ["G1_recency_waves"],
            train,
            test,
            folds,
            baseline_ll,
            baseline_f1,
        ),
        run_lgb_cv(
            "p3_lgb_reg_core_G6c",
            list(CORE_FEATURE_GROUPS) + ["G6c_nested_te"],
            train,
            test,
            folds,
            baseline_ll,
            baseline_f1,
        ),
    ]
    best_lgb = min(lgb_runs, key=lambda r: r["metrics"]["log_loss"])
    print(f"  -> Best LightGBM feature set: {best_lgb['run_name']} (LL={best_lgb['metrics']['log_loss']:.6f})")
    lgb_et = run_lgb_cv(
        "p3_lgb_extratrees",
        best_lgb["groups"],
        train,
        test,
        folds,
        baseline_ll,
        baseline_f1,
        extra_trees=True,
    )

    # 3. XGBoost regularized controlled feature ablations
    print("\n--- 3.3 XGBoost Regularized Feature Ablations ---")
    xgb_runs = [
        run_xgb_cv("p3_xgb_reg_core", list(CORE_FEATURE_GROUPS), train, test, folds, baseline_ll, baseline_f1),
        run_xgb_cv(
            "p3_xgb_reg_core_G1",
            list(CORE_FEATURE_GROUPS) + ["G1_recency_waves"],
            train,
            test,
            folds,
            baseline_ll,
            baseline_f1,
        ),
        run_xgb_cv(
            "p3_xgb_reg_core_G6c",
            list(CORE_FEATURE_GROUPS) + ["G6c_nested_te"],
            train,
            test,
            folds,
            baseline_ll,
            baseline_f1,
        ),
    ]
    best_xgb = min(xgb_runs, key=lambda r: r["metrics"]["log_loss"])
    print(f"  -> Best XGBoost feature set: {best_xgb['run_name']} (LL={best_xgb['metrics']['log_loss']:.6f})")

    # 4. HistGradientBoosting benchmark
    print("\n--- 3.4 HistGradientBoosting Benchmark ---")
    hgb_res = run_hgb_cv("p3_hgb_core", list(CORE_FEATURE_GROUPS), train, test, folds, baseline_ll, baseline_f1)

    # 5. Spline Logistic Regression (with explicit poutcome x housing interaction)
    print("\n--- 3.5 Spline Logistic Regression ---")
    spline_groups = list(CORE_FEATURE_GROUPS) + ["G1_recency_waves", "G6c_nested_te", "G_poutcome_housing"]
    spline_res = run_spline_lr_cv(
        "p3_spline_lr", spline_groups, train, test, folds, baseline_ll, baseline_f1
    )

    # 6. Quick untuned RF & ExtraTrees benchmarks
    print("\n--- 3.6 Untuned Random Forest & Extra Trees Checks ---")
    rf_et_runs = run_rf_et_cv(train, test, folds, baseline_ll, baseline_f1)

    winners = {
        "catboost": {
            "best_run": best_cb["run_name"],
            "groups": best_cb["groups"],
            "log_loss": best_cb["metrics"]["log_loss"],
            "pr_auc": best_cb["metrics"]["pr_auc"],
            "nested_oof_f1": best_cb["metrics"]["nested_oof_f1"],
        },
        "lightgbm": {
            "best_run": best_lgb["run_name"],
            "groups": best_lgb["groups"],
            "log_loss": best_lgb["metrics"]["log_loss"],
            "pr_auc": best_lgb["metrics"]["pr_auc"],
            "nested_oof_f1": best_lgb["metrics"]["nested_oof_f1"],
        },
        "lgb_extratrees": {
            "best_run": lgb_et["run_name"],
            "groups": lgb_et["groups"],
            "log_loss": lgb_et["metrics"]["log_loss"],
            "pr_auc": lgb_et["metrics"]["pr_auc"],
            "nested_oof_f1": lgb_et["metrics"]["nested_oof_f1"],
        },
        "xgboost": {
            "best_run": best_xgb["run_name"],
            "groups": best_xgb["groups"],
            "log_loss": best_xgb["metrics"]["log_loss"],
            "pr_auc": best_xgb["metrics"]["pr_auc"],
            "nested_oof_f1": best_xgb["metrics"]["nested_oof_f1"],
        },
        "histgb": {
            "best_run": hgb_res["run_name"],
            "groups": hgb_res["groups"],
            "log_loss": hgb_res["metrics"]["log_loss"],
            "pr_auc": hgb_res["metrics"]["pr_auc"],
            "nested_oof_f1": hgb_res["metrics"]["nested_oof_f1"],
        },
        "spline_lr": {
            "best_run": spline_res["run_name"],
            "groups": spline_res["groups"],
            "log_loss": spline_res["metrics"]["log_loss"],
            "pr_auc": spline_res["metrics"]["pr_auc"],
            "nested_oof_f1": spline_res["metrics"]["nested_oof_f1"],
        },
        "rf_et": [
            {
                "run": r["run_name"],
                "log_loss": r["metrics"]["log_loss"],
                "pr_auc": r["metrics"]["pr_auc"],
                "nested_oof_f1": r["metrics"]["nested_oof_f1"],
            }
            for r in rf_et_runs
        ],
    }
    save_json(winners, OUTPUTS_DIR / "phase3_winners.json")
    print(f"\nPhase 3 tree/linear ablations complete. Summary saved to {OUTPUTS_DIR / 'phase3_winners.json'}")


if __name__ == "__main__":
    main()
