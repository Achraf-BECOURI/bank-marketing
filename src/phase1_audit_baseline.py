import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from evaluate import evaluate_oof
from utils import (
    ID_COL,
    MODELS_DIR,
    OUTPUTS_DIR,
    RAW_CAT_COLS,
    RAW_FEATURES,
    RAW_NUM_COLS,
    SEED,
    TARGET_COL,
    detect_environment,
    ensure_dirs,
    load_data,
    log_validation_result,
    save_and_verify_submission,
    save_json,
    save_predictions,
    set_global_seed,
)


def prepare_raw_frame(df: pd.DataFrame, cat_categories: dict[str, list] | None = None) -> tuple[pd.DataFrame, dict[str, list]]:
    X = df[RAW_FEATURES].copy()
    assert ID_COL not in X.columns and TARGET_COL not in X.columns
    if cat_categories is None:
        cat_categories = {}
        for c in RAW_CAT_COLS:
            cats = sorted(X[c].astype(str).unique().tolist())
            cat_categories[c] = cats
            X[c] = pd.Categorical(X[c].astype(str), categories=cats)
    else:
        for c in RAW_CAT_COLS:
            X[c] = pd.Categorical(X[c].astype(str), categories=cat_categories[c])
    return X, cat_categories


def run_data_audit(train: pd.DataFrame, test: pd.DataFrame, env: dict) -> dict:
    print("=" * 72)
    print("PHASE 1.1: DATA AUDIT & INTEGRITY CHECK")
    print("=" * 72)
    print(f"Environment: Python {env['python']} | CPUs: {env['cpu_count']} | GPU: {env['gpu_name'] or 'None'}")
    print("Packages:", {k: v for k, v in env["packages"].items() if v is not None})
    missing_pkgs = [k for k, v in env["packages"].items() if v is None]
    if missing_pkgs:
        print("Not installed:", missing_pkgs)

    print(f"\nTrain shape: {train.shape} | Test shape: {test.shape}")
    print(f"Train columns: {list(train.columns)}")
    print(f"Test columns:  {list(test.columns)}")
    print(f"Target positive count: {int(train[TARGET_COL].sum()):,} / {len(train):,} ({train[TARGET_COL].mean():.5%})")
    print(f"Nulls -> train: {int(train.isna().sum().sum())}, test: {int(test.isna().sum().sum())}")
    print(
        f"ID ranges -> train: [{int(train[ID_COL].min())}, {int(train[ID_COL].max())}] "
        f"(unique={train[ID_COL].nunique()}), test: [{int(test[ID_COL].min())}, {int(test[ID_COL].max())}] "
        f"(unique={test[ID_COL].nunique()})"
    )

    cat_audit = {}
    print("\nCategorical Audit (unique counts, 'unknown' rate, unseen in test):")
    for c in RAW_CAT_COLS:
        tr_vals = set(train[c].unique())
        te_vals = set(test[c].unique())
        unseen = sorted(list(te_vals - tr_vals))
        tr_unk = float((train[c] == "unknown").mean())
        te_unk = float((test[c] == "unknown").mean())
        cat_audit[c] = {
            "train_nunique": len(tr_vals),
            "test_nunique": len(te_vals),
            "unseen_in_test": unseen,
            "train_unknown_rate": round(tr_unk, 6),
            "test_unknown_rate": round(te_unk, 6),
        }
        print(
            f"  {c:<10s}: tr_n={len(tr_vals):2d}, te_n={len(te_vals):2d}, "
            f"unseen={unseen}, unk_tr={tr_unk:.4%}, unk_te={te_unk:.4%}"
        )

    # Exact duplicate feature rows & label conflict rate
    dup_mask_all = train.duplicated(subset=RAW_FEATURES, keep=False)
    dup_rows_extra = int(train.duplicated(subset=RAW_FEATURES, keep="first").sum())
    grp = train.groupby(RAW_FEATURES, sort=False)[TARGET_COL].agg(["count", "nunique", "mean"])
    dup_groups = grp[grp["count"] > 1]
    conflict_groups = dup_groups[dup_groups["nunique"] > 1]
    conflict_rows = int(conflict_groups["count"].sum())

    tr_keys = set(map(tuple, train[RAW_FEATURES].itertuples(index=False, name=None)))
    te_keys = list(map(tuple, test[RAW_FEATURES].itertuples(index=False, name=None)))
    te_exact_overlap = sum(1 for k in te_keys if k in tr_keys)

    print("\nExact Feature Duplicate Audit:")
    print(f"  Train rows in exact-duplicate groups: {int(dup_mask_all.sum()):,} ({dup_mask_all.mean():.4%})")
    print(f"  Extra duplicate train rows:           {dup_rows_extra:,}")
    print(
        f"  Duplicate groups: {len(dup_groups):,} | Conflicting-label groups: {len(conflict_groups):,} "
        f"({len(conflict_groups) / max(len(dup_groups), 1):.2%}, {conflict_rows:,} rows)"
    )
    print(
        f"  Test rows exact-matching train features: {te_exact_overlap:,} / {len(test):,} "
        f"({te_exact_overlap / len(test):.4%})"
    )

    print("\nNumeric Summary Statistics (Train):")
    print(train[RAW_NUM_COLS].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_string())

    # Age cutoff verification around 25 and 60
    print("\nFine-grained Age Target Rate around Boundaries (23..28 and 57..63):")
    age_tbl = train.groupby("age")[TARGET_COL].agg(["count", "mean"])
    for rng_label, ages in [("Young (23..28)", range(23, 29)), ("Senior (57..64)", range(57, 65))]:
        sub = age_tbl.loc[age_tbl.index.isin(ages)]
        parts = [f"age={a}: {row['mean']:.3f} (n={int(row['count'])})" for a, row in sub.iterrows()]
        print(f"  {rng_label}: " + " | ".join(parts))

    # pdays campaign wave check
    pdays_pos = train[train["pdays"] != -1]
    wave_bins = pd.cut(pdays_pos["pdays"], bins=[0, 79, 105, 169, 198, 314, 385, 9999])
    wave_tbl = pdays_pos.groupby(wave_bins, observed=True)[TARGET_COL].agg(["count", "mean"])
    print("\npdays Campaign Waves (pdays != -1):")
    print(wave_tbl.to_string())

    # Structural check: pdays == -1 vs previous == 0
    eq_rate = float(((train["pdays"] == -1) == (train["previous"] == 0)).mean())
    te_eq_rate = float(((test["pdays"] == -1) == (test["previous"] == 0)).mean())
    print(f"\nExact equivalence (pdays == -1) == (previous == 0): train={eq_rate:.6f}, test={te_eq_rate:.6f}")

    audit = {
        "environment": env,
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "target_positive_count": int(train[TARGET_COL].sum()),
        "target_positive_rate": float(train[TARGET_COL].mean()),
        "train_nulls": int(train.isna().sum().sum()),
        "test_nulls": int(test.isna().sum().sum()),
        "categoricals": cat_audit,
        "duplicates": {
            "train_rows_in_dup_groups": int(dup_mask_all.sum()),
            "train_extra_dup_rows": dup_rows_extra,
            "dup_groups": int(len(dup_groups)),
            "conflicting_groups": int(len(conflict_groups)),
            "conflicting_group_rate": float(len(conflict_groups) / max(len(dup_groups), 1)),
            "conflicting_rows": conflict_rows,
            "test_exact_matches_in_train": int(te_exact_overlap),
            "test_exact_match_rate": float(te_exact_overlap / len(test)),
        },
        "pdays_eq_prev_zero": {"train": eq_rate, "test": te_eq_rate},
        "age_boundary_rates": {
            int(a): {"count": int(row["count"]), "rate": round(float(row["mean"]), 5)}
            for a, row in age_tbl.loc[age_tbl.index.isin(list(range(23, 29)) + list(range(57, 65)))].iterrows()
        },
    }
    return audit


def make_gbdt_model(seed: int = SEED, use_lgb: bool = True):
    if use_lgb:
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=3000,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=200000,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.05,
            max_iter=1000,
            max_leaf_nodes=31,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50,
            categorical_features="from_dtype",
            random_state=seed,
        )


def run_adversarial_validation(train: pd.DataFrame, test: pd.DataFrame, use_lgb: bool) -> dict:
    print("\n" + "=" * 72)
    print("PHASE 1.2: ADVERSARIAL VALIDATION (5-FOLD GBDT: TRAIN vs TEST)")
    print("=" * 72)
    combined = pd.concat([train[RAW_FEATURES], test[RAW_FEATURES]], axis=0, ignore_index=True)
    y_adv = np.concatenate([np.zeros(len(train), dtype=np.int64), np.ones(len(test), dtype=np.int64)])
    X_adv, _ = prepare_raw_frame(combined)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_adv = np.zeros(len(combined), dtype=np.float64)
    importances = np.zeros(len(RAW_FEATURES), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_adv, y_adv)):
        X_tr, y_tr = X_adv.iloc[tr_idx], y_adv[tr_idx]
        X_va, y_va = X_adv.iloc[va_idx], y_adv[va_idx]
        if use_lgb:
            import lightgbm as lgb

            model = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=31,
                random_state=SEED + fold,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            oof_adv[va_idx] = model.predict_proba(X_va)[:, 1]
            importances += model.booster_.feature_importance(importance_type="gain") / 5.0
        else:
            model = make_gbdt_model(seed=SEED + fold, use_lgb=False)
            model.fit(X_tr, y_tr)
            oof_adv[va_idx] = model.predict_proba(X_va)[:, 1]

    adv_auc = float(roc_auc_score(y_adv, oof_adv))
    print(f"Adversarial Validation 5-fold OOF ROC-AUC: {adv_auc:.5f}")
    imp_df = pd.DataFrame({"feature": RAW_FEATURES, "gain": importances}).sort_values("gain", ascending=False)
    if use_lgb:
        print("Top adversarial gain importances:")
        print(imp_df.head(6).to_string(index=False))

    if adv_auc > 0.55:
        raise RuntimeError(
            f"Adversarial Validation AUC={adv_auc:.5f} > 0.55! Diagnose drifting features before locking folds."
        )
    print("PASS: AdvVal ROC-AUC <= 0.55 confirms train/test IID alignment. Locking 5-fold StratifiedKFold.")
    return {
        "adv_oof_roc_auc": adv_auc,
        "top_importances": imp_df.to_dict(orient="records"),
    }


def lock_cv_folds(train: pd.DataFrame) -> np.ndarray:
    ensure_dirs()
    folds_path = MODELS_DIR / "folds.npy"
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = np.full(len(train), -1, dtype=np.int64)
    y = train[TARGET_COL].values
    for fold, (_, va_idx) in enumerate(skf.split(train, y)):
        folds[va_idx] = fold
    assert (folds >= 0).all() and len(np.unique(folds)) == 5
    np.save(folds_path, folds)

    print(f"\nLocked 5-fold StratifiedKFold saved to {folds_path}:")
    for k in range(5):
        m = folds == k
        print(f"  Fold {k}: n={int(m.sum()):,}, pos={int(y[m].sum()):,}, pos_rate={y[m].mean():.5%}")
    return folds


def run_raw_baseline(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    use_lgb: bool,
) -> dict:
    print("\n" + "=" * 72)
    print("PHASE 1.3: RAW BASELINE MODEL (11 RAW FEATURES, LOCKED 5 FOLDS)")
    print("=" * 72)
    X_full, cat_cats = prepare_raw_frame(train)
    X_test, _ = prepare_raw_frame(test, cat_categories=cat_cats)
    y = train[TARGET_COL].values.astype(np.int64)

    oof = np.zeros(len(train), dtype=np.float64)
    test_preds = np.zeros(len(test), dtype=np.float64)
    best_iters = []

    for fold in range(5):
        tr_mask = folds != fold
        va_mask = folds == fold
        X_tr, y_tr = X_full.iloc[tr_mask], y[tr_mask]
        X_va, y_va = X_full.iloc[va_mask], y[va_mask]

        if use_lgb:
            import lightgbm as lgb

            model = make_gbdt_model(seed=SEED + fold, use_lgb=True)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof[va_idx := np.flatnonzero(va_mask)] = model.predict_proba(X_va)[:, 1]
            test_preds += model.predict_proba(X_test)[:, 1] / 5.0
            best_iters.append(int(model.best_iteration_))
        else:
            model = make_gbdt_model(seed=SEED + fold, use_lgb=False)
            model.fit(X_tr, y_tr)
            oof[va_mask] = model.predict_proba(X_va)[:, 1]
            test_preds += model.predict_proba(X_test)[:, 1] / 5.0
            best_iters.append(int(model.n_iter_))

    model_family = "LightGBM" if use_lgb else "HistGradientBoosting"
    run_name = "baseline_raw"
    save_predictions(run_name, oof, test_preds)

    metrics = evaluate_oof(y, oof, folds, test_probs=test_preds, n_boot=1000, seed=SEED)
    print(f"Model: {model_family} (default raw 11 features) | mean best_iter={np.mean(best_iters):.1f}")
    print(f"  CV Log-Loss:       {metrics['log_loss']:.6f}")
    print(f"  CV ROC-AUC:        {metrics['roc_auc']:.6f}")
    print(f"  CV PR-AUC:         {metrics['pr_auc']:.6f}")
    print(f"  F1 @ 0.50:         {metrics['f1_at_05']:.6f}")
    print(f"  OOF F1 (global):   {metrics['oof_f1_global']:.6f}")
    print(
        f"  Nested OOF F1:     {metrics['nested_oof_f1']:.6f} +/- {metrics['nested_f1_std']:.5f} "
        f"(fold thresh={metrics['nested_thresh_mean']:.4f} +/- {metrics['nested_thresh_std']:.4f})"
    )
    print(
        f"  Bootstrap Thresh:  {metrics['bootstrap_thresh']:.4f} "
        f"(mean boot F1={metrics['bootstrap_f1_mean']:.6f})"
    )
    print(
        f"  Nested Precision:  {metrics['precision_nested']:.5f} | "
        f"Recall: {metrics['recall_nested']:.5f} | Accuracy: {metrics['accuracy_nested']:.5f}"
    )

    row = {
        "run_name": run_name,
        "phase": "phase1_baseline",
        "model_family": model_family,
        "feature_set": "raw_11",
        "n_features": len(RAW_FEATURES),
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
        "delta_log_loss": 0.0,
        "delta_nested_f1": 0.0,
        "notes": f"mean_best_iter={np.mean(best_iters):.1f}",
    }
    log_validation_result(row)

    sub_info = save_and_verify_submission(
        test_ids=test[ID_COL].values,
        test_probs=test_preds,
        threshold=metrics["bootstrap_thresh"],
        oof_pos_rate=metrics["oof_pos_rate"],
    )
    return {"metrics": metrics, "best_iters": best_iters, "submission": sub_info}


def main() -> None:
    set_global_seed(SEED)
    ensure_dirs()
    env = detect_environment()
    use_lgb = env["packages"].get("lightgbm") is not None

    train, test = load_data()
    audit = run_data_audit(train, test, env)
    adv = run_adversarial_validation(train, test, use_lgb=use_lgb)
    folds = lock_cv_folds(train)
    baseline = run_raw_baseline(train, test, folds, use_lgb=use_lgb)

    audit["adversarial_validation"] = adv
    audit["baseline_summary"] = {
        k: v for k, v in baseline["metrics"].items() if k not in ("fold_thresholds", "fold_f1s")
    }
    audit["baseline_submission"] = baseline["submission"]
    save_json(audit, OUTPUTS_DIR / "eda_audit.json")
    print(f"\nPhase 1 complete. Audit saved to {OUTPUTS_DIR / 'eda_audit.json'}")


if __name__ == "__main__":
    main()
