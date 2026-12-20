from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluate import evaluate_oof
from feature_engineering import ALL_FEATURE_GROUPS, build_fold_features
from utils import (
    ID_COL,
    OUTPUTS_DIR,
    SEED,
    TARGET_COL,
    ensure_dirs,
    load_data,
    load_folds,
    log_validation_result,
    save_and_verify_submission,
    save_json,
    save_predictions,
    set_global_seed,
)

warnings.filterwarnings("ignore", category=UserWarning)


def evaluate_feature_groups(
    run_name: str,
    groups: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    baseline_ll: float,
    baseline_nested_f1: float,
    phase_label: str = "phase2_ablation",
    notes_prefix: str = "",
) -> dict:
    """Train identical default LightGBM across locked 5 folds with fold-safe features."""
    y = train[TARGET_COL].values.astype(np.int64)
    oof = np.zeros(len(train), dtype=np.float64)
    test_preds = np.zeros(len(test), dtype=np.float64)
    best_iters = []
    n_features = 0
    gain_accum = None
    feat_names = None

    for fold in range(5):
        tr_mask = folds != fold
        va_mask = folds == fold

        tr_raw = train.iloc[tr_mask].reset_index(drop=True)
        va_raw = train.iloc[va_mask].reset_index(drop=True)
        y_tr = y[tr_mask]
        y_va = y[va_mask]

        X_tr, X_va, X_te, _ = build_fold_features(
            tr_raw=tr_raw,
            va_raw=va_raw,
            te_raw=test,
            y_tr=y_tr,
            groups=groups,
            outer_fold=fold,
            cat_as_str=False,
        )
        n_features = X_tr.shape[1]

        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=3000,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=200000,
            random_state=SEED + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_X=X_va,
            eval_y=y_va,
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof[va_mask] = model.predict_proba(X_va)[:, 1]
        test_preds += model.predict_proba(X_te)[:, 1] / 5.0
        best_iters.append(int(model.best_iteration_))

        gains = model.booster_.feature_importance(importance_type="gain")
        if gain_accum is None:
            gain_accum = gains.astype(np.float64) / 5.0
            feat_names = list(X_tr.columns)
        else:
            gain_accum += gains.astype(np.float64) / 5.0

    save_predictions(run_name, oof, test_preds)
    metrics = evaluate_oof(y, oof, folds, test_probs=test_preds, n_boot=1000, seed=SEED)

    delta_ll = metrics["log_loss"] - baseline_ll
    delta_f1 = metrics["nested_oof_f1"] - baseline_nested_f1
    feat_set_str = "raw_11" if not groups else "raw_11+" + "+".join(groups)
    note = f"mean_best_iter={np.mean(best_iters):.1f}"
    if notes_prefix:
        note = f"{notes_prefix}; {note}"

    row = {
        "run_name": run_name,
        "phase": phase_label,
        "model_family": "LightGBM",
        "feature_set": feat_set_str,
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
        "notes": note,
    }
    log_validation_result(row)

    print(
        f"[{run_name:<28s}] feats={n_features:2d} | LL={metrics['log_loss']:.6f} ({delta_ll:+.6f}) | "
        f"PR={metrics['pr_auc']:.6f} | ROC={metrics['roc_auc']:.6f} | "
        f"NestF1={metrics['nested_oof_f1']:.6f} ({delta_f1:+.6f}) | iter={np.mean(best_iters):.0f}"
    )

    top_imp = (
        pd.DataFrame({"feature": feat_names, "gain": gain_accum})
        .sort_values("gain", ascending=False)
        .head(20)
        .to_dict(orient="records")
    )
    return {
        "run_name": run_name,
        "groups": list(groups),
        "metrics": metrics,
        "test_preds": test_preds,
        "top_importances": top_imp,
        "row": row,
    }


def main() -> None:
    set_global_seed(SEED)
    ensure_dirs()
    train, test = load_data()
    folds = load_folds()

    # Load baseline reference metrics from validation_results.csv
    val_path = OUTPUTS_DIR / "validation_results.csv"
    assert val_path.exists(), "Run Phase 1 first to generate baseline validation_results.csv"
    val_df = pd.read_csv(val_path)
    base_row = val_df[val_df["run_name"] == "baseline_raw"].iloc[0]
    baseline_ll = float(base_row["log_loss"])
    baseline_pr = float(base_row["pr_auc"])
    baseline_f1 = float(base_row["nested_oof_f1"])

    print("=" * 100)
    print(
        f"PHASE 2: FEATURE ABLATION | Baseline raw_11 -> "
        f"LL={baseline_ll:.6f}, PR-AUC={baseline_pr:.6f}, Nested F1={baseline_f1:.6f}"
    )
    print("=" * 100)

    # 1. Solo group ablations (raw_11 + single group)
    print("\n--- Stage 2.1: Solo Group Ablations (baseline + 1 group) ---")
    solo_results = {}
    for g in ALL_FEATURE_GROUPS:
        res = evaluate_feature_groups(
            run_name=f"p2_solo_{g}",
            groups=[g],
            train=train,
            test=test,
            folds=folds,
            baseline_ll=baseline_ll,
            baseline_nested_f1=baseline_f1,
            phase_label="phase2_solo",
            notes_prefix=f"solo={g}",
        )
        solo_results[g] = res

    # Rank groups by solo Log-Loss improvement (most negative delta first)
    ranked_groups = sorted(ALL_FEATURE_GROUPS, key=lambda g: solo_results[g]["metrics"]["log_loss"])
    print("\nSolo ranking by CV Binary Log-Loss:")
    for rank, g in enumerate(ranked_groups, 1):
        m = solo_results[g]["metrics"]
        print(
            f"  {rank}. {g:<18s}: LL={m['log_loss']:.6f} ({m['log_loss'] - baseline_ll:+.6f}), "
            f"PR={m['pr_auc']:.6f} ({m['pr_auc'] - baseline_pr:+.6f}), "
            f"NestF1={m['nested_oof_f1']:.6f} ({m['nested_oof_f1'] - baseline_f1:+.6f})"
        )

    # 2. Greedy Forward Cumulative Selection
    print("\n--- Stage 2.2: Greedy Forward Selection (optimizing CV Binary Log-Loss) ---")
    kept_groups: list[str] = []
    best_ll = baseline_ll
    best_result = None
    step_idx = 0

    for g in ranked_groups:
        step_idx += 1
        candidate = kept_groups + [g]
        res = evaluate_feature_groups(
            run_name=f"p2_fwd_{step_idx:02d}_add_{g}",
            groups=candidate,
            train=train,
            test=test,
            folds=folds,
            baseline_ll=baseline_ll,
            baseline_nested_f1=baseline_f1,
            phase_label="phase2_forward",
            notes_prefix=f"try_add={g}",
        )
        cand_ll = res["metrics"]["log_loss"]
        if cand_ll < best_ll - 1e-6:
            print(f"    -> KEEP {g} (LL improved {best_ll:.6f} -> {cand_ll:.6f}, delta={cand_ll - best_ll:+.6f})")
            kept_groups = candidate
            best_ll = cand_ll
            best_result = res
        else:
            print(f"    -> DROP {g} (LL did not improve: {cand_ll:.6f} vs best {best_ll:.6f})")

    # 3. Leave-One-Group-Out (LOGO) backward pruning check
    print("\n--- Stage 2.3: Leave-One-Group-Out (LOGO) Pruning Check ---")
    prune_round = 0
    while len(kept_groups) >= 2:
        prune_round += 1
        best_drop_g = None
        best_drop_res = None
        best_drop_ll = best_ll
        for g in list(kept_groups):
            cand = [x for x in kept_groups if x != g]
            res = evaluate_feature_groups(
                run_name=f"p2_logo_r{prune_round}_drop_{g}",
                groups=cand,
                train=train,
                test=test,
                folds=folds,
                baseline_ll=baseline_ll,
                baseline_nested_f1=baseline_f1,
                phase_label="phase2_logo",
                notes_prefix=f"drop_check={g}",
            )
            if res["metrics"]["log_loss"] < best_drop_ll - 1e-6:
                best_drop_ll = res["metrics"]["log_loss"]
                best_drop_g = g
                best_drop_res = res

        if best_drop_g is not None:
            print(
                f"    -> PRUNED redundant group {best_drop_g} "
                f"(LL improved {best_ll:.6f} -> {best_drop_ll:.6f})"
            )
            kept_groups = [x for x in kept_groups if x != best_drop_g]
            best_ll = best_drop_ll
            best_result = best_drop_res
        else:
            print("    -> All kept groups contribute positively; LOGO pruning complete.")
            break

    # 4. Reference: All groups combined
    print("\n--- Stage 2.4: All-Groups Reference Benchmark ---")
    all_res = evaluate_feature_groups(
        run_name="p2_all_groups",
        groups=list(ALL_FEATURE_GROUPS),
        train=train,
        test=test,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_nested_f1=baseline_f1,
        phase_label="phase2_reference",
        notes_prefix="all_8_groups",
    )

    # 5. Targeted Synergy Cross-Checks (unbiased against greedy starting order)
    print("\n--- Stage 2.5: Top-Solo Synergy Cross-Checks ---")
    synergy_candidates = [
        ("p2_syn_G1_G5", ["G1_recency_waves", "G5_group_aggs"]),
        ("p2_syn_G1_G3", ["G1_recency_waves", "G3_demographics"]),
        ("p2_syn_G1_G5_G6a", ["G1_recency_waves", "G5_group_aggs", "G6a_freq"]),
    ]
    for syn_name, syn_groups in synergy_candidates:
        syn_res = evaluate_feature_groups(
            run_name=syn_name,
            groups=syn_groups,
            train=train,
            test=test,
            folds=folds,
            baseline_ll=baseline_ll,
            baseline_nested_f1=baseline_f1,
            phase_label="phase2_synergy",
            notes_prefix="synergy_check",
        )
        if syn_res["metrics"]["log_loss"] < best_ll - 1e-6:
            print(
                f"    -> NEW BEST via synergy {syn_name}: "
                f"LL {best_ll:.6f} -> {syn_res['metrics']['log_loss']:.6f}"
            )
            best_ll = syn_res["metrics"]["log_loss"]
            kept_groups = list(syn_groups)
            best_result = syn_res

    # Save canonical winning Phase 2 prediction & metadata
    if best_result is not None:
        # Also re-save under canonical name p2_selected_best if different
        save_predictions(
            "p2_selected_best",
            np.load(OUTPUTS_DIR.parent / "models" / "oof" / f"{best_result['run_name']}.npy"),
            best_result["test_preds"],
        )
        best_m = best_result["metrics"]
        print("\n" + "=" * 100)
        print("PHASE 2 SUMMARY")
        print("=" * 100)
        print(f"Kept feature groups ({len(kept_groups)}): {kept_groups}")
        dropped = [g for g in ALL_FEATURE_GROUPS if g not in kept_groups]
        print(f"Dropped feature groups ({len(dropped)}): {dropped}")
        print(
            f"Best Phase 2 ({best_result['run_name']}): "
            f"LL={best_m['log_loss']:.6f} ({best_m['log_loss'] - baseline_ll:+.6f}) | "
            f"PR-AUC={best_m['pr_auc']:.6f} ({best_m['pr_auc'] - baseline_pr:+.6f}) | "
            f"ROC-AUC={best_m['roc_auc']:.6f} | "
            f"Nested F1={best_m['nested_oof_f1']:.6f} ({best_m['nested_oof_f1'] - baseline_f1:+.6f})"
        )
        print("\nTop 15 Features by Gain (Best Phase 2 Model):")
        print(pd.DataFrame(best_result["top_importances"]).head(15).to_string(index=False))

        # Safely overwrite submission.csv ONLY if both CV Log-Loss AND Nested F1 improved over baseline
        sub_updated = False
        if (best_m["log_loss"] < baseline_ll) and (best_m["nested_oof_f1"] > baseline_f1):
            print("\nWinning Phase 2 set improved BOTH CV Log-Loss and Nested OOF F1 -> Updating outputs/submission.csv")
            save_and_verify_submission(
                test_ids=test[ID_COL].values,
                test_probs=best_result["test_preds"],
                threshold=best_m["bootstrap_thresh"],
                oof_pos_rate=best_m["oof_pos_rate"],
            )
            sub_updated = True
        else:
            print(
                "\nKeeping verified baseline outputs/submission.csv "
                "(Phase 2 did not beat baseline on BOTH CV Log-Loss and Nested OOF F1)."
            )

        summary = {
            "baseline_log_loss": baseline_ll,
            "baseline_pr_auc": baseline_pr,
            "baseline_nested_f1": baseline_f1,
            "kept_groups": kept_groups,
            "dropped_groups": dropped,
            "best_run_name": best_result["run_name"],
            "best_metrics": {k: v for k, v in best_m.items() if k not in ("fold_thresholds", "fold_f1s")},
            "all_groups_log_loss": all_res["metrics"]["log_loss"],
            "all_groups_nested_f1": all_res["metrics"]["nested_oof_f1"],
            "submission_updated": sub_updated,
            "top_importances": best_result["top_importances"],
        }
    else:
        print("\nNo feature group improved over raw_11 baseline on CV Binary Log-Loss.")
        summary = {
            "baseline_log_loss": baseline_ll,
            "baseline_pr_auc": baseline_pr,
            "baseline_nested_f1": baseline_f1,
            "kept_groups": [],
            "dropped_groups": list(ALL_FEATURE_GROUPS),
            "best_run_name": "baseline_raw",
            "all_groups_log_loss": all_res["metrics"]["log_loss"],
            "all_groups_nested_f1": all_res["metrics"]["nested_oof_f1"],
            "submission_updated": False,
        }

    save_json(summary, OUTPUTS_DIR / "phase2_kept_groups.json")

    # Print full validation_results.csv table
    print("\n" + "=" * 100)
    print("FULL VALIDATION RESULTS TABLE (outputs/validation_results.csv)")
    print("=" * 100)
    full_df = pd.read_csv(val_path)
    display_cols = [
        "run_name",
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
    print(full_df[display_cols].to_string(index=False))


def run_synergy_only() -> None:
    import json

    set_global_seed(SEED)
    ensure_dirs()
    train, test = load_data()
    folds = load_folds()

    val_path = OUTPUTS_DIR / "validation_results.csv"
    val_df = pd.read_csv(val_path)
    base_row = val_df[val_df["run_name"] == "baseline_raw"].iloc[0]
    baseline_ll = float(base_row["log_loss"])
    baseline_pr = float(base_row["pr_auc"])
    baseline_f1 = float(base_row["nested_oof_f1"])

    kept_json_path = OUTPUTS_DIR / "phase2_kept_groups.json"
    summary = json.loads(kept_json_path.read_text(encoding="utf-8"))
    best_ll = float(summary["best_metrics"]["log_loss"])

    print("\n--- Stage 2.5: Top-Solo Synergy Cross-Checks ---")
    synergy_candidates = [
        ("p2_syn_G1_G5", ["G1_recency_waves", "G5_group_aggs"]),
        ("p2_syn_G1_G3", ["G1_recency_waves", "G3_demographics"]),
        ("p2_syn_G1_G5_G6a", ["G1_recency_waves", "G5_group_aggs", "G6a_freq"]),
    ]
    winner = None
    for syn_name, syn_groups in synergy_candidates:
        syn_res = evaluate_feature_groups(
            run_name=syn_name,
            groups=syn_groups,
            train=train,
            test=test,
            folds=folds,
            baseline_ll=baseline_ll,
            baseline_nested_f1=baseline_f1,
            phase_label="phase2_synergy",
            notes_prefix="synergy_check",
        )
        if syn_res["metrics"]["log_loss"] < best_ll - 1e-6:
            print(
                f"    -> NEW BEST via synergy {syn_name}: "
                f"LL {best_ll:.6f} -> {syn_res['metrics']['log_loss']:.6f}"
            )
            best_ll = syn_res["metrics"]["log_loss"]
            winner = syn_res

    if winner is not None:
        m = winner["metrics"]
        oof_arr = np.load(OUTPUTS_DIR.parent / "models" / "oof" / f"{winner['run_name']}.npy")
        save_predictions("p2_selected_best", oof_arr, winner["test_preds"])
        summary["kept_groups"] = list(winner["groups"])
        summary["dropped_groups"] = [g for g in ALL_FEATURE_GROUPS if g not in winner["groups"]]
        summary["best_run_name"] = winner["run_name"]
        summary["best_metrics"] = {k: v for k, v in m.items() if k not in ("fold_thresholds", "fold_f1s")}
        summary["top_importances"] = winner["top_importances"]
        if (m["log_loss"] < baseline_ll) and (m["nested_oof_f1"] > baseline_f1):
            save_and_verify_submission(
                test_ids=test[ID_COL].values,
                test_probs=winner["test_preds"],
                threshold=m["bootstrap_thresh"],
                oof_pos_rate=m["oof_pos_rate"],
            )
            summary["submission_updated"] = True
        save_json(summary, kept_json_path)
    else:
        print(
            f"Previous winner ({summary['best_run_name']}, LL={best_ll:.6f}) remains best on CV Binary Log-Loss."
        )

    print("\n" + "=" * 100)
    print("FULL VALIDATION RESULTS TABLE (outputs/validation_results.csv)")
    print("=" * 100)
    full_df = pd.read_csv(val_path)
    display_cols = [
        "run_name",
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
    print(full_df[display_cols].to_string(index=False))


if __name__ == "__main__":
    if "--synergy-only" in sys.argv:
        run_synergy_only()
    else:
        main()
