from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss
from xgboost import XGBClassifier

from phase3_models import build_all_folds, finalize_run, get_baseline_refs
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
    save_and_verify_submission,
    save_json,
    set_global_seed,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _eval_lgb_params(
    params: dict,
    fold_data: list[dict],
    y: np.ndarray,
    early_stop: int = 60,
    n_est: int = 4000,
    extra_trees: bool = False,
):
    oof = np.zeros(len(y), dtype=np.float64)
    test_preds = np.zeros(len(fold_data[0]["X_te"]), dtype=np.float64)
    best_iters = []
    for fd in fold_data:
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_est,
            subsample_freq=1,
            extra_trees=extra_trees,
            random_state=SEED + fd["fold"],
            n_jobs=-1,
            verbose=-1,
            **params,
        )
        model.fit(
            fd["X_tr"],
            fd["y_tr"],
            eval_X=fd["X_va"],
            eval_y=fd["y_va"],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(early_stop, verbose=False)],
        )
        oof[fd["va_mask"]] = model.predict_proba(fd["X_va"])[:, 1]
        test_preds += model.predict_proba(fd["X_te"])[:, 1] / 5.0
        best_iters.append(int(model.best_iteration_))
    ll = float(log_loss(y, np.clip(oof, 1e-7, 1.0 - 1e-7)))
    return ll, oof, test_preds, best_iters


def tune_lightgbm_family(
    groups: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    baseline_ll: float,
    baseline_f1: float,
    n_trials_std: int = 35,
    timeout_std: int = 330,
    n_trials_et: int = 25,
    timeout_et: int = 270,
) -> dict:
    fold_data = build_all_folds(train, test, folds, groups, cat_as_str=False, te_smoothing=20.0)
    y = train[TARGET_COL].values.astype(np.int64)

    # 4.1a Standard LightGBM HPO
    print("\n" + "=" * 105)
    print(f"PHASE 4.1a: OPTUNA HPO — LIGHTGBM | groups={groups} | trials={n_trials_std}, timeout={timeout_std}s")
    print("=" * 105)
    t0 = time.time()
    study_std = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study_std.enqueue_trial(
        {
            "learning_rate": 0.03,
            "num_leaves": 31,
            "max_depth": -1,
            "min_child_samples": 40,
            "colsample_bytree": 0.70,
            "subsample": 0.80,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "cat_smooth": 10.0,
            "min_data_per_group": 100,
        }
    )

    def obj_std(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 12, 63),
            "max_depth": trial.suggest_categorical("max_depth", [-1, 4, 5, 6, 7, 8]),
            "min_child_samples": trial.suggest_int("min_child_samples", 25, 180),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.40, 0.85),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 40.0, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 5.0, 80.0),
            "min_data_per_group": trial.suggest_int("min_data_per_group", 20, 150),
        }
        ll, _, _, _ = _eval_lgb_params(params, fold_data, y, early_stop=60, n_est=3500, extra_trees=False)
        return ll

    study_std.optimize(obj_std, n_trials=n_trials_std, timeout=timeout_std, show_progress_bar=False)
    best_std = dict(study_std.best_params)
    print(f"  Completed {len(study_std.trials)} trials in {time.time() - t0:.1f}s | Best LL={study_std.best_value:.6f}")
    print(f"  Best params: {best_std}")

    _, oof_std, test_std, iters_std = _eval_lgb_params(best_std, fold_data, y, early_stop=100, n_est=5000, extra_trees=False)
    res_std = finalize_run(
        run_name="p4_tuned_lgb",
        model_family="LightGBM",
        groups=groups,
        n_features=fold_data[0]["X_tr"].shape[1],
        oof=oof_std,
        test_preds=test_std,
        y=y,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        notes=f"optuna_{len(study_std.trials)}t; iter={np.mean(iters_std):.0f}",
        phase="phase4_hpo",
    )

    # 4.1b LightGBM Extra-Trees HPO (strongest LightGBM variant in Phase 3!)
    print("\n" + "=" * 105)
    print(f"PHASE 4.1b: OPTUNA HPO — LIGHTGBM EXTRA-TREES | groups={groups} | trials={n_trials_et}, timeout={timeout_et}s")
    print("=" * 105)
    t1 = time.time()
    study_et = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED + 10))
    study_et.enqueue_trial(
        {
            "learning_rate": 0.03,
            "num_leaves": 31,
            "max_depth": -1,
            "min_child_samples": 35,
            "colsample_bytree": 0.70,
            "subsample": 0.80,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "cat_smooth": 10.0,
            "min_data_per_group": 100,
        }
    )

    def obj_et(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 80),
            "max_depth": trial.suggest_categorical("max_depth", [-1, 5, 6, 7, 8, 9]),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 140),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.90),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 15.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30.0, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 5.0, 80.0),
            "min_data_per_group": trial.suggest_int("min_data_per_group", 20, 150),
        }
        ll, _, _, _ = _eval_lgb_params(params, fold_data, y, early_stop=60, n_est=3500, extra_trees=True)
        return ll

    study_et.optimize(obj_et, n_trials=n_trials_et, timeout=timeout_et, show_progress_bar=False)
    best_et = dict(study_et.best_params)
    print(f"  Completed {len(study_et.trials)} trials in {time.time() - t1:.1f}s | Best LL={study_et.best_value:.6f}")
    print(f"  Best params: {best_et}")

    _, oof_et, test_et, iters_et = _eval_lgb_params(best_et, fold_data, y, early_stop=100, n_est=5000, extra_trees=True)
    res_et = finalize_run(
        run_name="p4_tuned_lgb_et",
        model_family="LightGBM-ET",
        groups=groups,
        n_features=fold_data[0]["X_tr"].shape[1],
        oof=oof_et,
        test_preds=test_et,
        y=y,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        notes=f"optuna_{len(study_et.trials)}t; extra_trees=True; iter={np.mean(iters_et):.0f}",
        phase="phase4_hpo",
    )

    # Controlled class-weighting experiment on best LightGBM params (rule 5: keep only if CV improves)
    cw_params = dict(best_et, scale_pos_weight=2.0)
    _, oof_cw, test_cw, iters_cw = _eval_lgb_params(cw_params, fold_data, y, early_stop=100, n_est=5000, extra_trees=True)
    res_cw = finalize_run(
        run_name="p4_lgb_et_scale_pos_w2",
        model_family="LightGBM-CW",
        groups=groups,
        n_features=fold_data[0]["X_tr"].shape[1],
        oof=oof_cw,
        test_preds=test_cw,
        y=y,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        notes=f"controlled_exp scale_pos_weight=2.0; iter={np.mean(iters_cw):.0f}",
        phase="phase4_exp",
    )

    return {
        "lgb": {
            "groups": groups,
            "n_trials": len(study_std.trials),
            "best_params": best_std,
            "best_log_loss": res_std["metrics"]["log_loss"],
        },
        "lgb_et": {
            "groups": groups,
            "n_trials": len(study_et.trials),
            "best_params": best_et,
            "best_log_loss": res_et["metrics"]["log_loss"],
        },
        "cw_exp_ll": res_cw["metrics"]["log_loss"],
        "cw_exp_nested_f1": res_cw["metrics"]["nested_oof_f1"],
    }


def _eval_xgb_params(params: dict, fold_data: list[dict], y: np.ndarray, early_stop: int = 60, n_est: int = 3500):
    oof = np.zeros(len(y), dtype=np.float64)
    test_preds = np.zeros(len(fold_data[0]["X_te"]), dtype=np.float64)
    best_iters = []
    for fd in fold_data:
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            enable_categorical=True,
            n_estimators=n_est,
            early_stopping_rounds=early_stop,
            random_state=SEED + fd["fold"],
            n_jobs=-1,
            **params,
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
    ll = float(log_loss(y, np.clip(oof, 1e-7, 1.0 - 1e-7)))
    return ll, oof, test_preds, best_iters


def tune_xgboost(
    groups: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    baseline_ll: float,
    baseline_f1: float,
    n_trials: int = 20,
    timeout: int = 660,
) -> dict:
    print("\n" + "=" * 105)
    print(f"PHASE 4.2: OPTUNA HPO — XGBOOST | groups={groups} | trials={n_trials}, timeout={timeout}s")
    print("=" * 105)
    t0 = time.time()
    fold_data = build_all_folds(train, test, folds, groups, cat_as_str=False, te_smoothing=20.0)
    y = train[TARGET_COL].values.astype(np.int64)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED + 1))
    study.enqueue_trial(
        {
            "learning_rate": 0.03,
            "max_depth": 5,
            "min_child_weight": 10.0,
            "colsample_bytree": 0.70,
            "subsample": 0.80,
            "reg_alpha": 0.5,
            "reg_lambda": 5.0,
            "gamma": 0.0,
            "max_cat_to_onehot": 4,
            "max_cat_threshold": 32,
        }
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_weight": trial.suggest_float("min_child_weight", 4.0, 80.0, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.40, 0.85),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 50.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 1.0),
            "max_cat_to_onehot": trial.suggest_categorical("max_cat_to_onehot", [4, 8, 12]),
            "max_cat_threshold": trial.suggest_int("max_cat_threshold", 16, 64),
        }
        ll, _, _, _ = _eval_xgb_params(params, fold_data, y, early_stop=60, n_est=3500)
        return ll

    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    best_params = dict(study.best_params)
    print(f"  Completed {len(study.trials)} trials in {time.time() - t0:.1f}s | Best LL={study.best_value:.6f}")
    print(f"  Best params: {best_params}")

    _, oof, test_preds, best_iters = _eval_xgb_params(best_params, fold_data, y, early_stop=100, n_est=5000)
    res_main = finalize_run(
        run_name="p4_tuned_xgb",
        model_family="XGBoost",
        groups=groups,
        n_features=fold_data[0]["X_tr"].shape[1],
        oof=oof,
        test_preds=test_preds,
        y=y,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        notes=f"optuna_{len(study.trials)}t; iter={np.mean(best_iters):.0f}",
        phase="phase4_hpo",
    )
    return {
        "groups": groups,
        "n_trials": len(study.trials),
        "best_params": best_params,
        "best_log_loss": res_main["metrics"]["log_loss"],
    }


def _eval_cb_params(params: dict, fold_data: list[dict], y: np.ndarray, early_stop: int = 80, iters: int = 3500):
    oof = np.zeros(len(y), dtype=np.float64)
    test_preds = np.zeros(len(fold_data[0]["X_te"]), dtype=np.float64)
    best_iters = []
    for fd in fold_data:
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            iterations=iters,
            early_stopping_rounds=early_stop,
            random_seed=SEED + fd["fold"],
            thread_count=-1,
            verbose=0,
            **params,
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
    ll = float(log_loss(y, np.clip(oof, 1e-7, 1.0 - 1e-7)))
    return ll, oof, test_preds, best_iters


def tune_catboost(
    groups: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    baseline_ll: float,
    baseline_f1: float,
    n_trials: int = 12,
    timeout: int = 840,
) -> dict:
    print("\n" + "=" * 105)
    print(f"PHASE 4.3: OPTUNA HPO — CATBOOST | groups={groups} | trials={n_trials}, timeout={timeout}s")
    print("=" * 105)
    t0 = time.time()
    fold_data = build_all_folds(train, test, folds, groups, cat_as_str=True, te_smoothing=20.0)
    y = train[TARGET_COL].values.astype(np.int64)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED + 2))
    # Enqueue strong anchors with fast/generalizable max_ctr_complexity=2 and 1
    study.enqueue_trial(
        {
            "learning_rate": 0.04,
            "depth": 6,
            "l2_leaf_reg": 6.0,
            "random_strength": 1.2,
            "bagging_temperature": 0.5,
            "min_data_in_leaf": 30,
            "rsm": 0.80,
            "max_ctr_complexity": 2,
        }
    )
    study.enqueue_trial(
        {
            "learning_rate": 0.04,
            "depth": 5,
            "l2_leaf_reg": 10.0,
            "random_strength": 1.5,
            "bagging_temperature": 0.7,
            "min_data_in_leaf": 50,
            "rsm": 0.75,
            "max_ctr_complexity": 2,
        }
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.075, log=True),
            "depth": trial.suggest_int("depth", 4, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.5, 30.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.3, 5.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.5),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 15, 120),
            "rsm": trial.suggest_float("rsm", 0.50, 0.95),
            "max_ctr_complexity": trial.suggest_categorical("max_ctr_complexity", [1, 2, 3]),
        }
        ll, _, _, _ = _eval_cb_params(params, fold_data, y, early_stop=70, iters=3000)
        return ll

    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    best_params = dict(study.best_params)
    print(f"  Completed {len(study.trials)} trials in {time.time() - t0:.1f}s | Best LL={study.best_value:.6f}")
    print(f"  Best params: {best_params}")

    _, oof, test_preds, best_iters = _eval_cb_params(best_params, fold_data, y, early_stop=120, iters=5000)
    res_main = finalize_run(
        run_name="p4_tuned_catboost",
        model_family="CatBoost",
        groups=groups,
        n_features=fold_data[0]["X_tr"].shape[1],
        oof=oof,
        test_preds=test_preds,
        y=y,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        notes=f"optuna_{len(study.trials)}t; iter={np.mean(best_iters):.0f}",
        phase="phase4_hpo",
    )
    return {
        "groups": groups,
        "n_trials": len(study.trials),
        "best_params": best_params,
        "best_log_loss": res_main["metrics"]["log_loss"],
    }


def print_summary_and_correlations(test: pd.DataFrame) -> None:
    val_df = pd.read_csv(OUTPUTS_DIR / "validation_results.csv")
    print("\n" + "=" * 120)
    print("FULL CV COMPARISON TABLE — PHASES 1 TO 4 (SORTED BY CV BINARY LOG-LOSS)")
    print("=" * 120)
    cols = [
        "run_name",
        "phase",
        "model_family",
        "n_features",
        "log_loss",
        "delta_log_loss",
        "pr_auc",
        "roc_auc",
        "nested_oof_f1",
        "delta_nested_f1",
        "nested_f1_std",
        "bootstrap_thresh",
        "test_pos_rate",
    ]
    p34_and_refs = val_df[
        val_df["phase"].isin(["phase1_baseline", "phase3_models", "phase4_hpo", "phase4_exp"])
        | (val_df["run_name"] == "p2_fwd_02_add_G5_group_aggs")
    ].sort_values("log_loss", ascending=True)
    print(p34_and_refs[cols].to_string(index=False))

    # Safe submission update check against Phase 2 winner
    prev_best_row = val_df[val_df["run_name"] == "p2_fwd_02_add_G5_group_aggs"].iloc[0]
    best_overall = p34_and_refs.iloc[0]
    if (
        best_overall["run_name"] != "p2_fwd_02_add_G5_group_aggs"
        and float(best_overall["log_loss"]) < float(prev_best_row["log_loss"])
        and float(best_overall["nested_oof_f1"]) > float(prev_best_row["nested_oof_f1"])
    ):
        win_name = str(best_overall["run_name"])
        print(
            f"\nNew single-model winner '{win_name}' improved BOTH CV Log-Loss "
            f"({float(prev_best_row['log_loss']):.6f} -> {float(best_overall['log_loss']):.6f}) "
            f"and Nested OOF F1 ({float(prev_best_row['nested_oof_f1']):.6f} -> {float(best_overall['nested_oof_f1']):.6f}) "
            f"-> Updating outputs/submission.csv"
        )
        win_test_probs = np.load(TEST_PRED_DIR / f"{win_name}.npy")
        save_and_verify_submission(
            test_ids=test[ID_COL].values,
            test_probs=win_test_probs,
            threshold=float(best_overall["bootstrap_thresh"]),
            oof_pos_rate=float(best_overall["oof_pos_rate"]),
        )
    else:
        print("\nKeeping existing verified outputs/submission.csv.")

    # OOF Spearman & Pearson correlation matrices across diverse model families
    corr_candidates = [
        "p4_tuned_xgb",
        "p4_tuned_lgb",
        "p4_tuned_lgb_et",
        "p4_tuned_catboost",
        "p3_lgb_reg_core_G6c",
        "p3_xgb_reg_core_G6c",
        "p3_hgb_core",
        "p3_pytorch_resnet",
        "p3_spline_lr",
        "p3_et_core",
        "p3_rf_core",
    ]
    oof_dict = {}
    for name in corr_candidates:
        p = OOF_DIR / f"{name}.npy"
        if p.exists():
            oof_dict[name] = np.load(p)
    oof_df = pd.DataFrame(oof_dict)

    spearman = oof_df.corr(method="spearman")
    pearson = oof_df.corr(method="pearson")
    spearman.to_csv(OUTPUTS_DIR / "phase4_oof_spearman_corr.csv")
    pearson.to_csv(OUTPUTS_DIR / "phase4_oof_pearson_corr.csv")

    print("\n" + "=" * 120)
    print("OOF PROBABILITY SPEARMAN CORRELATION MATRIX (DIVERSE MODEL FAMILIES)")
    print("=" * 120)
    print(spearman.round(4).to_string())

    print("\n" + "=" * 120)
    print("OOF PROBABILITY PEARSON CORRELATION MATRIX (DIVERSE MODEL FAMILIES)")
    print("=" * 120)
    print(pearson.round(4).to_string())


def main() -> None:
    set_global_seed(SEED)
    ensure_dirs()
    train, test = load_data()
    folds = load_folds()
    baseline_ll, baseline_f1 = get_baseline_refs()

    p3_path = OUTPUTS_DIR / "phase3_winners.json"
    assert p3_path.exists(), "Run src/phase3_models.py first!"
    p3_winners = json.loads(p3_path.read_text(encoding="utf-8"))

    lgb_out = tune_lightgbm_family(
        groups=p3_winners["lightgbm"]["groups"],
        train=train,
        test=test,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        n_trials_std=35,
        timeout_std=330,
        n_trials_et=25,
        timeout_et=270,
    )
    xgb_out = tune_xgboost(
        groups=p3_winners["xgboost"]["groups"],
        train=train,
        test=test,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        n_trials=20,
        timeout=660,
    )
    cb_out = tune_catboost(
        groups=p3_winners["catboost"]["groups"],
        train=train,
        test=test,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        n_trials=12,
        timeout=840,
    )

    best_params_summary = {
        "lightgbm": lgb_out["lgb"],
        "lightgbm_et": lgb_out["lgb_et"],
        "class_weight_exp": {
            "run_name": "p4_lgb_et_scale_pos_w2",
            "log_loss": lgb_out["cw_exp_ll"],
            "nested_oof_f1": lgb_out["cw_exp_nested_f1"],
        },
        "xgboost": xgb_out,
        "catboost": cb_out,
    }
    save_json(best_params_summary, OUTPUTS_DIR / "phase4_best_params.json")
    print_summary_and_correlations(test)


if __name__ == "__main__":
    main()
