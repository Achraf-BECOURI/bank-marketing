from __future__ import annotations

import importlib.metadata
import json
import re
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from evaluate import best_threshold_on_subset
from phase5_ensemble import clip_probs
from utils import (
    DATA_DIR,
    ID_COL,
    OOF_DIR,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    RAW_FEATURES,
    SEED,
    TARGET_COL,
    TEST_PRED_DIR,
    VALIDATION_COLUMNS,
    ensure_dirs,
    load_data,
    load_folds,
    save_json,
    set_global_seed,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


EXTENDED_VALIDATION_COLUMNS = [
    "run_name",
    "phase",
    "model_family",
    "feature_set",
    "n_features",
    "log_loss",
    "brier_score",
    "roc_auc",
    "pr_auc",
    "f1_at_05",
    "oof_f1_global",
    "nested_oof_f1",
    "nested_f1_std",
    "t_cv",
    "t_pi",
    "t_avg",
    "nested_thresh_mean",
    "nested_thresh_std",
    "bootstrap_thresh",
    "bootstrap_f1_mean",
    "precision_nested",
    "recall_nested",
    "accuracy_nested",
    "oof_pos_rate",
    "test_pos_rate",
    "delta_log_loss",
    "delta_nested_f1",
    "notes",
]


def detect_expected_header() -> str:
    """
    Check for any starter notebook or sample submission in workspace.
    Participant Guide PDF specifies exact header `id,y` (no space).
    """
    for pat in ("*sample*sub*.csv", "*.ipynb"):
        for p in PROJECT_ROOT.glob(pat):
            if p.suffix == ".csv":
                first_line = p.read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip("\r\n")
                if first_line in ("id,y", "id, y"):
                    return first_line
            elif p.suffix == ".ipynb":
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if '"id, y"' in txt or "'id, y'" in txt:
                    return "id, y"
    return "id,y"


def generate_and_strictly_verify_submission(
    test: pd.DataFrame,
    final_test_probs: np.ndarray,
    t_final: float,
    oof_pos_rate: float,
    sub_path: Path = OUTPUTS_DIR / "submission.csv",
) -> dict:
    """Step 7.1 & 7.2: Generate outputs/submission.csv and run strict programmatic assertions."""
    expected_header = detect_expected_header()
    probs = np.asarray(final_test_probs, dtype=np.float64)
    assert probs.shape == (20000,), f"Expected 20000 test probs, got {probs.shape}"
    assert np.all(np.isfinite(probs)), "Final test probabilities contain NaN/Inf!"

    preds = (probs >= float(t_final)).astype(np.int64)
    test_ids = test[ID_COL].to_numpy(dtype=np.int64)

    # Write cleanly with exact expected header and LF newlines
    if expected_header == "id,y":
        sub_df = pd.DataFrame({ID_COL: test_ids, TARGET_COL: preds})
        sub_df.to_csv(sub_path, index=False, lineterminator="\n")
    else:
        lines = [expected_header] + [f"{int(i)},{int(v)}" for i, v in zip(test_ids, preds)]
        sub_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Strict disk-level assertions
    assert sub_path.exists() and sub_path.stat().st_size > 0, "submission.csv missing or empty!"
    raw_lines = sub_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 20001, f"Expected 20,001 lines (header + 20,000 rows), got {len(raw_lines)}"
    assert raw_lines[0] == expected_header, f"Header mismatch: expected '{expected_header}', got '{raw_lines[0]}'"

    line_re = re.compile(r"^\d+,[01]$")
    for idx, line in enumerate(raw_lines[1:], start=2):
        assert line_re.match(line) is not None, f"Invalid formatting at line {idx}: {line!r}"

    # Strict pandas-level assertions
    check = pd.read_csv(sub_path)
    ref_test = pd.read_csv(DATA_DIR / "test.csv", usecols=[ID_COL])
    expected_cols = expected_header.split(",")
    assert list(check.columns) == expected_cols, f"Column mismatch: {list(check.columns)} vs {expected_cols}"
    assert len(check) == 20000, f"Row count mismatch: {len(check)}"
    assert int(check.isna().sum().sum()) == 0, "NaNs found in submission.csv!"
    assert int(check[expected_cols[0]].nunique()) == 20000, "Duplicate IDs found in submission.csv!"
    assert np.array_equal(check[expected_cols[0]].to_numpy(), ref_test[ID_COL].to_numpy()), (
        "IDs do not match data/test.csv['id'] 1-to-1 in original row order!"
    )
    y_col = expected_cols[1]
    assert np.issubdtype(check[y_col].dtype, np.integer), f"y column is not integer dtype: {check[y_col].dtype}"
    uniq = set(check[y_col].unique().tolist())
    assert uniq.issubset({0, 1}), f"Invalid y values: {uniq}"

    n_zero = int((check[y_col] == 0).sum())
    n_one = int((check[y_col] == 1).sum())
    pos_rate = float(n_one / len(check))

    print("\n" + "=" * 105)
    print("FINAL SUBMISSION STRICT VERIFICATION PASSED (ALL ASSERTIONS OK)")
    print("=" * 105)
    print(f"File:          {sub_path} ({sub_path.stat().st_size:,} bytes, {len(raw_lines):,} lines)")
    print(f"Header:        {raw_lines[0]!r}")
    print(f"Threshold:     t_final = {t_final:.4f}")
    print(f"Counts:        0 -> {n_zero:,} | 1 -> {n_one:,} | Positive Rate: {pos_rate:.4%} (OOF: {oof_pos_rate:.4%}, Train base: 11.6160%)")
    print("\nFirst 5 rows:")
    print(check.head(5).to_string(index=False))
    print("\nLast 5 rows:")
    print(check.tail(5).to_string(index=False))

    return {
        "path": str(sub_path),
        "header": raw_lines[0],
        "n_lines": len(raw_lines),
        "n_rows": int(len(check)),
        "n_zero": n_zero,
        "n_one": n_one,
        "pos_rate": pos_rate,
        "threshold": float(t_final),
        "first_5": raw_lines[1:6],
        "last_5": raw_lines[-5:],
    }


def update_validation_results_csv(
    y: np.ndarray,
    p5_summary: dict,
    p6_summary: dict,
    sub_info: dict,
) -> pd.DataFrame:
    """
    Step 7.3: Update outputs/validation_results.csv with every individual model,
    ensemble strategy, calibration variant, and final selected model.
    """
    val_path = OUTPUTS_DIR / "validation_results.csv"
    df = pd.read_csv(val_path)

    for col in EXTENDED_VALIDATION_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    base_row = df[df["run_name"] == "baseline_raw"].iloc[0]
    baseline_ll = float(base_row["log_loss"])
    baseline_f1 = float(base_row["nested_oof_f1"])

    # Backfill brier_score, t_cv, t_pi, t_avg for all existing rows with saved OOFs
    for idx, row in df.iterrows():
        rname = str(row["run_name"])
        oof_p = OOF_DIR / f"{rname}.npy"
        if oof_p.exists():
            p = clip_probs(np.load(oof_p))
            t_cv, f1_star = best_threshold_on_subset(y, p)
            t_pi = f1_star / 2.0
            t_avg = 0.5 * (t_cv + t_pi)
            df.at[idx, "brier_score"] = round(float(brier_score_loss(y, p)), 6)
            df.at[idx, "t_cv"] = round(float(t_cv), 4)
            df.at[idx, "t_pi"] = round(float(t_pi), 4)
            df.at[idx, "t_avg"] = round(float(t_avg), 4)

    def upsert(row_dict: dict) -> None:
        nonlocal df
        clean = {col: row_dict.get(col, np.nan) for col in EXTENDED_VALIDATION_COLUMNS}
        mask = df["run_name"] == clean["run_name"]
        if mask.any():
            idx = df.index[mask][0]
            for col in EXTENDED_VALIDATION_COLUMNS:
                df.at[idx, col] = clean[col]
        else:
            df = pd.concat([df, pd.DataFrame([clean])], ignore_index=True)

    # Add Phase 5 ensemble strategies
    for s in p5_summary["strategy_comparison"]:
        m = s["metrics"]
        sname = s["strategy"]
        upsert(
            {
                "run_name": sname,
                "phase": "phase5_ensemble",
                "model_family": "Ensemble",
                "feature_set": f"pool_{len(s['models'])}_models",
                "n_features": len(s["models"]),
                "log_loss": round(m["log_loss"], 6),
                "brier_score": round(m["brier_score"], 6),
                "roc_auc": round(m["roc_auc"], 6),
                "pr_auc": round(m["pr_auc"], 6),
                "f1_at_05": round(m["f1_at_05"], 6),
                "oof_f1_global": round(m["oof_f1_global"], 6),
                "nested_oof_f1": round(m["nested_oof_f1"], 6),
                "nested_f1_std": round(m["nested_f1_std"], 6),
                "t_cv": round(m["t_cv"], 4),
                "t_pi": round(m["t_pi"], 4),
                "t_avg": round(m["t_avg"], 4),
                "nested_thresh_mean": round(m["nested_thresh_mean"], 4),
                "nested_thresh_std": round(m["nested_thresh_std"], 4),
                "bootstrap_thresh": round(m["bootstrap_thresh"], 4),
                "bootstrap_f1_mean": round(m["bootstrap_f1_mean"], 6),
                "precision_nested": round(m["precision_nested"], 6),
                "recall_nested": round(m["recall_nested"], 6),
                "accuracy_nested": round(m["accuracy_nested"], 6),
                "oof_pos_rate": round(m["oof_pos_rate"], 6),
                "test_pos_rate": round(m["test_pos_rate"], 6),
                "delta_log_loss": round(m["log_loss"] - baseline_ll, 6),
                "delta_nested_f1": round(m["nested_oof_f1"] - baseline_f1, 6),
                "notes": f"nested_cv; fold_wins_vs_best_single={m['fold_wins_vs_best_single']}/5",
            }
        )

    # Add Phase 5 calibration variants
    win_strat = p5_summary["winner"]["strategy"]
    for c in p5_summary["calibration"]["summary_table"]:
        cname = c["calibrator"]
        upsert(
            {
                "run_name": f"p5_cal_{cname}",
                "phase": "phase5_calibration",
                "model_family": "CalibratedEnsemble",
                "feature_set": f"{win_strat}+{cname}",
                "n_features": len(p5_summary["winner"]["models"]),
                "log_loss": round(c["log_loss"], 6),
                "brier_score": round(c["brier_score"], 6),
                "roc_auc": round(c["roc_auc"], 6),
                "pr_auc": round(c["pr_auc"], 6),
                "f1_at_05": round(c["f1_at_05"], 6),
                "oof_f1_global": round(c["oof_f1_global"], 6),
                "nested_oof_f1": round(c["nested_oof_f1"], 6),
                "nested_f1_std": round(c["nested_f1_std"], 6),
                "t_cv": round(c["t_cv"], 4),
                "t_pi": round(c["t_pi"], 4),
                "t_avg": round(c["t_avg"], 4),
                "nested_thresh_mean": round(c["nested_thresh_mean"], 4),
                "nested_thresh_std": round(c["nested_thresh_std"], 4),
                "bootstrap_thresh": round(c["bootstrap_thresh"], 4),
                "bootstrap_f1_mean": round(c["bootstrap_f1_mean"], 6),
                "precision_nested": round(c["precision_nested"], 6),
                "recall_nested": round(c["recall_nested"], 6),
                "accuracy_nested": round(c["accuracy_nested"], 6),
                "oof_pos_rate": round(c["oof_pos_rate"], 6),
                "test_pos_rate": round(c["test_pos_rate"], 6),
                "delta_log_loss": round(c["log_loss"] - baseline_ll, 6),
                "delta_nested_f1": round(c["nested_oof_f1"] - baseline_f1, 6),
                "notes": f"ece_15={c['ece_15']:.6f}; mean_p={c['mean_oof_prob']:.6f}",
            }
        )

    # Add Final Selected Model row (combining winning ensemble + chosen calibration + chosen threshold rule + selected test array)
    th = p6_summary["threshold_optimization"]
    chosen_rule = th["chosen_rule"]
    rr = th["rules"][chosen_rule]
    cal_m = p5_summary["calibration"]["final_metrics"]
    chosen_cal = p5_summary["calibration"]["chosen_calibrator"]
    sel_arr = p6_summary["drift_audit"]["selected_test_array"]
    boot = th["bootstrap"]

    upsert(
        {
            "run_name": "final_selected_ensemble",
            "phase": "phase6_final",
            "model_family": "FinalEnsemble",
            "feature_set": f"{win_strat}+cal_{chosen_cal}+{sel_arr}",
            "n_features": len(p6_summary["refit_models"]),
            "log_loss": round(cal_m["log_loss"], 6),
            "brier_score": round(cal_m["brier_score"], 6),
            "roc_auc": round(cal_m["roc_auc"], 6),
            "pr_auc": round(cal_m["pr_auc"], 6),
            "f1_at_05": round(cal_m["f1_at_05"], 6),
            "oof_f1_global": round(cal_m["oof_f1_global"], 6),
            "nested_oof_f1": round(rr["nested_oof_f1"], 6),
            "nested_f1_std": round(rr["fold_f1_std"], 6),
            "t_cv": round(th["rules"]["t_cv"]["full_oof_lock_thresh"], 4),
            "t_pi": round(th["rules"]["t_pi"]["full_oof_lock_thresh"], 4),
            "t_avg": round(th["rules"]["t_avg"]["full_oof_lock_thresh"], 4),
            "nested_thresh_mean": round(rr["fold_thresh_mean"], 4),
            "nested_thresh_std": round(rr["fold_thresh_std"], 4),
            "bootstrap_thresh": round(boot["boot_best_thresh"], 4),
            "bootstrap_f1_mean": round(boot["boot_f1_max"], 6),
            "precision_nested": round(rr["precision_nested"], 6),
            "recall_nested": round(rr["recall_nested"], 6),
            "accuracy_nested": round(rr["accuracy_nested"], 6),
            "oof_pos_rate": round(rr["oof_pos_rate_nested"], 6),
            "test_pos_rate": round(sub_info["pos_rate"], 6),
            "delta_log_loss": round(cal_m["log_loss"] - baseline_ll, 6),
            "delta_nested_f1": round(rr["nested_oof_f1"] - baseline_f1, 6),
            "notes": f"rule={chosen_rule}; t_final={p6_summary['t_final']:.4f}; test_src={sel_arr}",
        }
    )

    df = df[EXTENDED_VALIDATION_COLUMNS]
    df.to_csv(val_path, index=False)
    print(f"\nUpdated {val_path} ({len(df)} total logged runs, {len(df.columns)} columns).")
    return df


# ---------------------------------------------------------------------------
# Step 7.4: High-Resolution Diagnostic Plots (dpi=150, Agg backend)
# ---------------------------------------------------------------------------

def plot_model_comparison(val_df: pd.DataFrame, out_path: Path) -> None:
    """Horizontal 2-panel comparison of Nested CV F1 and PR-AUC across key models & ensembles."""
    keep_phases = {"phase1_baseline", "phase3_models", "phase4_hpo", "phase5_10f3s", "phase5_ensemble", "phase6_final"}
    sub = val_df[
        val_df["phase"].isin(keep_phases) | (val_df["run_name"] == "p2_fwd_02_add_G5_group_aggs")
    ].copy()

    # Keep clean set: drop duplicate same-name if any, order by nested_oof_f1 ascending (top at top of barh)
    sub = sub.drop_duplicates(subset=["run_name"]).sort_values("nested_oof_f1", ascending=True).reset_index(drop=True)

    names = sub["run_name"].tolist()
    f1s = sub["nested_oof_f1"].to_numpy(dtype=np.float64)
    f1_stds = sub["nested_f1_std"].fillna(0.0).to_numpy(dtype=np.float64)
    prs = sub["pr_auc"].to_numpy(dtype=np.float64)
    lls = sub["log_loss"].to_numpy(dtype=np.float64)
    phases = sub["phase"].tolist()

    color_map = {
        "phase1_baseline": "#7f8c8d",
        "phase2_forward": "#95a5a6",
        "phase2_ablation": "#95a5a6",
        "phase3_models": "#3498db",
        "phase4_hpo": "#2980b9",
        "phase5_10f3s": "#16a085",
        "phase5_ensemble": "#27ae60",
        "phase6_final": "#c0392b",
    }
    colors = [color_map.get(ph, "#7f8c8d") for ph in phases]

    fig_h = max(7.5, 0.36 * len(names) + 2.0)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, fig_h), sharey=True, dpi=150)
    y_pos = np.arange(len(names))

    # Left panel: Nested CV F1
    ax0 = axes[0]
    ax0.barh(y_pos, f1s, color=colors, alpha=0.88, edgecolor="#222222", linewidth=0.5)
    ax0.errorbar(f1s, y_pos, xerr=f1_stds, fmt="none", ecolor="#333333", elinewidth=0.9, capsize=2.5, alpha=0.65)
    f1_lo = max(0.35, float(f1s.min()) - 0.012)
    f1_hi = float(f1s.max()) + 0.018
    ax0.set_xlim(f1_lo, f1_hi)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(names, fontsize=8.5)
    ax0.set_xlabel("Nested 5-Fold OOF F1 (±1 fold std)", fontsize=10, fontweight="bold")
    ax0.set_title("Nested CV F1 Score", fontsize=11.5, fontweight="bold")
    ax0.grid(axis="x", linestyle="--", alpha=0.35)
    for i, (v, ll) in enumerate(zip(f1s, lls)):
        ax0.text(
            v + 0.0007,
            i,
            f"{v:.4f}",
            va="center",
            ha="left",
            fontsize=7.5,
            fontweight="bold" if phases[i] == "phase6_final" else "normal",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.6),
        )

    # Right panel: PR-AUC (with Log-Loss annotation)
    ax1 = axes[1]
    ax1.barh(y_pos, prs, color=colors, alpha=0.88, edgecolor="#222222", linewidth=0.5)
    pr_lo = max(0.31, float(prs.min()) - 0.008)
    pr_hi = float(prs.max()) + 0.018
    ax1.set_xlim(pr_lo, pr_hi)
    ax1.set_xlabel("Out-of-Fold PR-AUC (Average Precision)", fontsize=10, fontweight="bold")
    ax1.set_title("PR-AUC (Annotated with Binary Log-Loss)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for i, (v, ll) in enumerate(zip(prs, lls)):
        ax1.text(v + 0.0005, i, f"{v:.4f} (LL={ll:.4f})", va="center", ha="left", fontsize=7.5, fontweight="bold" if phases[i] == "phase6_final" else "normal")

    legend_handles = [
        Patch(facecolor="#7f8c8d", edgecolor="#222222", label="Baseline / Phase 2"),
        Patch(facecolor="#3498db", edgecolor="#222222", label="Phase 3 Diverse Families"),
        Patch(facecolor="#2980b9", edgecolor="#222222", label="Phase 4 Optuna HPO"),
        Patch(facecolor="#16a085", edgecolor="#222222", label="Phase 5 10-Fold x 3-Seed"),
        Patch(facecolor="#27ae60", edgecolor="#222222", label="Phase 5 Nested Ensembles"),
        Patch(facecolor="#c0392b", edgecolor="#222222", label="Final Selected Ensemble"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 0.002))
    fig.suptitle("Model & Ensemble Comparison Across Locked 5-Fold CV", fontsize=13, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0.045, 1, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_analysis(p6_summary: dict, out_path: Path) -> None:
    """2-panel threshold diagnostic: full scan [0.05..0.70] + zoomed plateau marking t_cv, t_pi, t_avg, t_final."""
    curves = pd.read_csv(OUTPUTS_DIR / "phase6_threshold_curves.csv")
    th = p6_summary["threshold_optimization"]
    boot = th["bootstrap"]

    t_cv = float(th["rules"]["t_cv"]["full_oof_lock_thresh"])
    t_pi = float(th["rules"]["t_pi"]["full_oof_lock_thresh"])
    t_avg = float(th["rules"]["t_avg"]["full_oof_lock_thresh"])
    t_final = float(p6_summary["t_final"])
    chosen_rule = th["chosen_rule"]
    plat_lo, plat_hi = boot["boot_plateau_001"]

    t = curves["threshold"].to_numpy()
    f1 = curves["emp_f1"].to_numpy()
    prec = curves["emp_precision"].to_numpy()
    rec = curves["emp_recall"].to_numpy()
    bf1 = curves["boot_f1_mean"].to_numpy()
    blo = curves["boot_f1_ci_lo"].to_numpy()
    bhi = curves["boot_f1_ci_hi"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=150)

    # Panel 1: Full threshold scan
    ax0 = axes[0]
    ax0.plot(t, f1, color="#c0392b", lw=2.2, label="OOF F1")
    ax0.fill_between(t, blo, bhi, color="#c0392b", alpha=0.14, label="Bootstrap 95% CI (F1)")
    ax0.plot(t, prec, color="#2980b9", lw=1.8, linestyle="--", label="Precision")
    ax0.plot(t, rec, color="#27ae60", lw=1.8, linestyle="-.", label="Recall")
    ax0.axvline(0.50, color="#7f8c8d", lw=1.3, linestyle=":", label="Default t=0.50")
    ax0.axvline(t_final, color="#111111", lw=2.0, linestyle="-", label=f"t_final={t_final:.4f} ({chosen_rule})")
    ax0.set_xlim(0.05, 0.70)
    ax0.set_ylim(0.0, 0.90)
    ax0.set_xlabel("Decision Threshold", fontsize=10, fontweight="bold")
    ax0.set_ylabel("Metric Value", fontsize=10, fontweight="bold")
    ax0.set_title("F1, Precision & Recall vs Decision Threshold", fontsize=11.5, fontweight="bold")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel 2: Zoomed plateau
    ax1 = axes[1]
    zoom_lo = max(0.08, round(t_final - 0.075, 2))
    zoom_hi = min(0.35, round(t_final + 0.075, 2))
    zmask = (t >= zoom_lo) & (t <= zoom_hi)

    ax1.axvspan(plat_lo, plat_hi, color="#f39c12", alpha=0.18, label=f"Bootstrap +/-0.001 Plateau [{plat_lo:.3f}, {plat_hi:.3f}]")
    ax1.plot(t[zmask], f1[zmask], color="#c0392b", lw=2.2, label="Empirical OOF F1")
    ax1.plot(t[zmask], bf1[zmask], color="#8e44ad", lw=1.9, linestyle="--", label="Bootstrap Mean F1 (1,000 draws)")
    ax1.fill_between(t[zmask], blo[zmask], bhi[zmask], color="#8e44ad", alpha=0.10)

    ax1.axvline(t_cv, color="#2980b9", lw=1.6, linestyle="--", label=f"t_cv = {t_cv:.4f}")
    ax1.axvline(t_pi, color="#27ae60", lw=1.6, linestyle="-.", label=f"t_pi = F1*/2 = {t_pi:.4f}")
    ax1.axvline(t_avg, color="#d35400", lw=1.6, linestyle=":", label=f"t_avg = {t_avg:.4f}")
    ax1.axvline(t_final, color="#111111", lw=2.3, linestyle="-", label=f"LOCKED t_final = {t_final:.4f}")

    # Annotate exact F1 at t_final
    f1_at_final = float(np.interp(t_final, t, f1))
    ax1.scatter([t_final], [f1_at_final], color="#111111", s=55, zorder=6)

    y_min_z = max(0.30, float(f1[zmask].min()) - 0.006)
    y_max_z = float(bhi[zmask].max()) + 0.005
    ax1.set_xlim(zoom_lo, zoom_hi)
    ax1.set_ylim(y_min_z, y_max_z)
    ax1.set_xlabel("Decision Threshold (Zoomed)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("F1 Score", fontsize=10, fontweight="bold")
    ax1.set_title("Zoomed F1 Threshold Plateau & Rule Comparison", fontsize=11.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower center", fontsize=8.0, frameon=True, ncol=2)

    fig.suptitle(
        f"Phase 6 Threshold Optimization: Locked t_final = {t_final:.4f} (Rule: {chosen_rule}, "
        f"Nested F1 = {th['rules'][chosen_rule]['nested_oof_f1']:.4f} ± {th['rules'][chosen_rule]['fold_f1_std']:.4f})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curve(
    y: np.ndarray,
    p5_summary: dict,
    p6_summary: dict,
    out_path: Path,
) -> None:
    """Precision-Recall curve for Final Ensemble vs top individual model families + iso-F1 contours."""
    oof_ens = clip_probs(np.load(OOF_DIR / "ensemble_kfold.npy"))
    t_final = float(p6_summary["t_final"])

    # Pick representative comparison models that exist
    inv_df = pd.read_csv(OUTPUTS_DIR / "phase5_model_inventory.csv")
    fam_reps = []
    seen_fams = set()
    for _, r in inv_df.iterrows():
        rn = str(r["run_name"])
        fam = str(r["model_family"])
        if rn == "baseline_raw":
            continue
        if fam in ("LightGBM", "LightGBM-ET", "XGBoost", "CatBoost", "PyTorch-ResNet") and fam not in seen_fams:
            seen_fams.add(fam)
            fam_reps.append((rn, fam))
    fam_reps.append(("baseline_raw", "Baseline (raw_11)"))

    fig, ax = plt.subplots(figsize=(9.2, 6.8), dpi=150)

    # Iso-F1 contours
    r_grid = np.linspace(0.01, 1.0, 400)
    for f1_val in (0.20, 0.30, 0.40, 0.50):
        denom = 2.0 * r_grid - f1_val
        valid = denom > 0.01
        p_iso = (f1_val * r_grid[valid]) / denom[valid]
        keep = (p_iso >= 0.0) & (p_iso <= 1.0)
        ax.plot(r_grid[valid][keep], p_iso[keep], color="#cccccc", linestyle=":", lw=1.0, zorder=1)
        if np.any(keep):
            ax.text(r_grid[valid][keep][-1] - 0.04, p_iso[keep][-1] + 0.012, f"F1={f1_val:.1f}", color="#888888", fontsize=8)

    palette = ["#2980b9", "#16a085", "#8e44ad", "#d35400", "#2ecc71", "#7f8c8d"]
    for idx, (m_name, label_fam) in enumerate(fam_reps):
        p_m = OOF_DIR / f"{m_name}.npy"
        if not p_m.exists():
            continue
        probs_m = clip_probs(np.load(p_m))
        prec_m, rec_m, _ = precision_recall_curve(y, probs_m)
        ap_m = float(average_precision_score(y, probs_m))
        ax.plot(
            rec_m,
            prec_m,
            lw=1.4,
            alpha=0.78,
            color=palette[idx % len(palette)],
            linestyle="--" if m_name == "baseline_raw" else "-",
            label=f"{m_name} ({label_fam}) — PR-AUC={ap_m:.4f}",
        )

    # Final ensemble bold curve
    prec_e, rec_e, _ = precision_recall_curve(y, oof_ens)
    ap_e = float(average_precision_score(y, oof_ens))
    ax.plot(rec_e, prec_e, color="#c0392b", lw=2.6, zorder=5, label=f"Final Ensemble — PR-AUC={ap_e:.4f}")

    # Operating point at t_final
    preds_op = (oof_ens >= t_final).astype(np.int64)
    p_op = float(precision_score(y, preds_op))
    r_op = float(recall_score(y, preds_op))
    f1_op = float(f1_score(y, preds_op))
    ax.scatter(
        [r_op],
        [p_op],
        marker="*",
        s=220,
        color="#111111",
        edgecolors="white",
        linewidths=0.8,
        zorder=7,
        label=f"Operating Point @ t={t_final:.4f} (P={p_op:.3f}, R={r_op:.3f}, F1={f1_op:.4f})",
    )

    base_rate = float(y.mean())
    ax.axhline(base_rate, color="#555555", linestyle="-.", lw=1.1, label=f"No-Skill Base Rate ({base_rate:.4f})")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Recall (True Positive Rate)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=10.5, fontweight="bold")
    ax.set_title("Out-of-Fold Precision-Recall Curves (50,000 Training Samples)", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y: np.ndarray, p6_summary: dict, out_path: Path) -> None:
    """2-panel OOF confusion matrix at locked t_final (raw counts + row-normalized %)."""
    oof_ens = clip_probs(np.load(OOF_DIR / "ensemble_kfold.npy"))
    t_final = float(p6_summary["t_final"])
    preds = (oof_ens >= t_final).astype(np.int64)

    cm = confusion_matrix(y, preds)
    cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)

    f1 = float(f1_score(y, preds))
    prec = float(precision_score(y, preds))
    rec = float(recall_score(y, preds))
    acc = float(accuracy_score(y, preds))
    pos_r = float(preds.mean())

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=150)
    tick_labels = ["Pred 0 (No)", "Pred 1 (Yes)"]
    y_labels = ["True 0 (No)", "True 1 (Yes)"]

    for ax, mat, title, is_pct in [
        (axes[0], cm, "Raw Counts (N = 50,000 OOF)", False),
        (axes[1], cm_norm * 100.0, "Row-Normalized Rates (%)", True),
    ]:
        im = ax.imshow(mat, cmap="Blues", aspect="auto")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(tick_labels, fontsize=10, fontweight="bold")
        ax.set_yticklabels(y_labels, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

        thresh = mat.max() * 0.55
        quad_names = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val = mat[i, j]
                txt = f"{quad_names[i][j]}\n{val:.2f}%" if is_pct else f"{quad_names[i][j]}\n{int(val):,}"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color="white" if val > thresh else "#111111",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Out-of-Fold Confusion Matrix at Locked t_final = {t_final:.4f}\n"
        f"OOF F1 = {f1:.4f} | Precision = {prec:.4f} | Recall = {rec:.4f} | Accuracy = {acc:.4f} | Pred Pos Rate = {pos_r:.2%}",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _classify_feature_group(feat: str) -> str:
    if feat in RAW_FEATURES:
        return "Raw (11)"
    if feat.startswith("te_"):
        return "G6c_nested_te"
    if feat.startswith("bal_diff_med_") or feat.startswith("bal_zscore_") or feat.startswith("bal_pctrank_"):
        return "G5_group_aggs"
    if feat in ("age_is_young", "age_is_senior", "age_bin", "unknown_count", "balance_per_age"):
        return "G3_demographics"
    if feat.endswith("_str"):
        return "G6b_num_as_cat"
    if feat.startswith(("pdays_", "was_previously", "log1p_previous", "previous_clipped", "has_pos_poutcome")):
        return "G1_recency_waves"
    return "Other Engineered"


def plot_feature_importance(p6_summary: dict, out_path: Path) -> None:
    """Top 25 feature importances from the strongest GBDT in the winning ensemble."""
    imp_path = OUTPUTS_DIR / "phase6_top_gbdt_importances.csv"
    assert imp_path.exists(), f"Missing {imp_path}; run Phase 6 first!"
    imp_df = pd.read_csv(imp_path).head(25).iloc[::-1].reset_index(drop=True)
    top_gbdt = p6_summary.get("top_gbdt_for_importance", "Strongest GBDT")

    feats = imp_df["feature"].tolist()
    vals = imp_df["importance"].to_numpy(dtype=np.float64)
    pct_vals = 100.0 * vals / max(float(pd.read_csv(imp_path)["importance"].sum()), 1e-12)
    groups = [_classify_feature_group(f) for f in feats]

    grp_colors = {
        "Raw (11)": "#2c3e50",
        "G1_recency_waves": "#27ae60",
        "G3_demographics": "#2980b9",
        "G5_group_aggs": "#e67e22",
        "G6b_num_as_cat": "#8e44ad",
        "G6c_nested_te": "#c0392b",
        "Other Engineered": "#7f8c8d",
    }
    colors = [grp_colors.get(g, "#7f8c8d") for g in groups]

    fig, ax = plt.subplots(figsize=(11.5, 8.2), dpi=150)
    y_pos = np.arange(len(feats))
    ax.barh(y_pos, pct_vals, color=colors, alpha=0.90, edgecolor="#222222", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feats, fontsize=9)
    ax.set_xlabel("Share of Total Gain Importance (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"Top 25 Features by Gain Importance — {top_gbdt} (5-Seed Full-100% Refit Average)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlim(0.0, float(pct_vals.max()) * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for i, pct in enumerate(pct_vals):
        ax.text(pct + float(pct_vals.max()) * 0.012, i, f"{pct:.2f}%", va="center", ha="left", fontsize=8)

    present_groups = list(dict.fromkeys(groups))
    handles = [Patch(facecolor=grp_colors[g], edgecolor="#222222", label=g) for g in present_groups]
    ax.legend(handles=handles, title="Feature Group", loc="lower right", fontsize=8.5, title_fontsize=9, frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 7.5: Packaging — requirements.txt & README.md
# ---------------------------------------------------------------------------

def write_requirements_txt() -> Path:
    pkgs = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "lightgbm",
        "xgboost",
        "catboost",
        "optuna",
        "torch",
        "matplotlib",
        "seaborn",
    ]
    lines = []
    for p in pkgs:
        try:
            ver = importlib.metadata.version(p)
            lines.append(f"{p}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            pass
    req_path = PROJECT_ROOT / "requirements.txt"
    req_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {req_path} ({len(lines)} pinned packages).")
    return req_path


def write_readme_md(p5_summary: dict, p6_summary: dict, sub_info: dict) -> Path:
    win = p5_summary["winner"]
    cal = p5_summary["calibration"]
    th = p6_summary["threshold_optimization"]
    chosen_rule = th["chosen_rule"]
    rr = th["rules"][chosen_rule]
    drift = p6_summary["drift_audit"]
    best_single = p5_summary["best_single_model"]

    # Format active model weights bullet list
    if win["strategy"].startswith("ens_meta_lr"):
        weight_lines = [
            f"- `{m}`: meta-LR coef `{c:+.4f}`"
            for m, c in zip(win["models"], win["raw_coefs_mean"][: len(win["models"])])
        ]
    else:
        pairs = sorted(zip(win["models"], win["weights_mean"]), key=lambda x: -x[1])
        weight_lines = [f"- `{m}`: weight `{w:.4f}`" for m, w in pairs if w > 0.01]

    readme = f"""# Bank Marketing Term Deposit Prediction (F1-Optimized ML Pipeline)

End-to-end leak-free tabular ML pipeline predicting binary term-deposit subscription (`y in {{0, 1}}`, base rate `11.616%`) on `50,000` training and `20,000` test customers, optimizing **Binary Log-Loss** for probability modeling and **Class-1 F1** via strictly nested out-of-fold threshold selection.

## Final Performance Summary (Locked 5-Fold StratifiedKFold)

| Metric | Value |
| :--- | :--- |
| Best Single Model (`{best_single['name']}`) | Log-Loss `{best_single['log_loss']:.6f}` \\| PR-AUC `{best_single['pr_auc']:.6f}` \\| Nested F1 `{best_single['nested_oof_f1']:.6f}` |
| Winning Ensemble (`{win['strategy']}`, cal=`{cal['chosen_calibrator']}`) | Log-Loss `{cal['final_metrics']['log_loss']:.6f}` \\| PR-AUC `{cal['final_metrics']['pr_auc']:.6f}` \\| ROC-AUC `{cal['final_metrics']['roc_auc']:.6f}` |
| Brier Score / ECE (15-bin) | `{cal['final_metrics']['brier_score']:.6f}` / `{cal['final_metrics']['ece_15']:.6f}` |
| Nested OOF F1 (`{chosen_rule}`) | `{rr['nested_oof_f1']:.6f}` ± `{rr['fold_f1_std']:.6f}` (Precision `{rr['precision_nested']:.4f}`, Recall `{rr['recall_nested']:.4f}`, Accuracy `{rr['accuracy_nested']:.4f}`) |
| Locked Decision Threshold (`t_final`) | `{p6_summary['t_final']:.4f}` (Bootstrap `±0.001` F1 plateau: `[{th['bootstrap']['boot_plateau_001'][0]:.4f}, {th['bootstrap']['boot_plateau_001'][1]:.4f}]`) |
| Final Test Source | `{drift['selected_test_array']}` (Drift vs K-fold: `{drift['drift_b_vs_a_pp']:+.3f} pp`, vs OOF: `{drift['drift_b_vs_oof_pp']:+.3f} pp`) |
| Verified Submission (`outputs/submission.csv`) | `{sub_info['n_rows']:,}` rows (`0`: `{sub_info['n_zero']:,}`, `1`: `{sub_info['n_one']:,}`, positive rate `{sub_info['pos_rate']:.2%}`) |

### Active Ensemble Members (Weight > 0.01)
{chr(10).join(weight_lines)}

## Project Structure

```text
.
├── data/                         # train.csv (50,000 rows), test.csv (20,000 rows)
├── models/
│   ├── folds.npy                 # Locked 5-fold StratifiedKFold assignments (seed=42)
│   ├── oof/                      # Out-of-fold probability arrays (50,000,)
│   └── test/                     # K-fold & 5-seed full-100% refit test probability arrays (20,000,)
├── outputs/
│   ├── submission.csv            # Strictly verified final predictions (id,y)
│   ├── validation_results.csv    # Complete CV log across Phases 1-7
│   ├── oof_correlation_heatmap.png
│   ├── model_comparison.png
│   ├── threshold_analysis.png
│   ├── pr_curve.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── src/
│   ├── utils.py                  # Seeding, I/O, logging, submission verification
│   ├── evaluate.py               # Vectorized exact F1 curve, nested CV & multinomial bootstrap
│   ├── feature_engineering.py    # Leak-free fold-safe feature pipeline (G1-G6c + interactions)
│   ├── phase1_audit_baseline.py  # Data audit, adversarial validation, locked folds, raw baseline
│   ├── phase2_feature_ablation.py# Solo, forward, LOGO & synergy feature group ablations
│   ├── phase3_models.py          # Diverse model families & family-specific feature ablations
│   ├── phase3_nn.py              # PyTorch Tabular ResNet with entity embeddings
│   ├── phase4_optuna_hpo.py      # Optuna HPO for LightGBM, LightGBM-ET, XGBoost & CatBoost
│   ├── phase5_ensemble.py        # Diversity audit, nested CV ensembling & calibration check
│   ├── phase6_refit_threshold.py # 3-rule nested threshold tuning, 100% 5-seed refit & drift audit
│   └── phase7_report_plots.py    # Strict submission verification, diagnostics plots & packaging
├── requirements.txt
└── README.md
```

## Exact Reproduction Commands

```bash
pip install -r requirements.txt

# Phase 1: Data audit, adversarial validation, fold locking & raw baseline
python -u src/phase1_audit_baseline.py

# Phase 2: Leak-free feature engineering & group ablation
python -u src/phase2_feature_ablation.py

# Phase 3: Diverse model families + PyTorch Tabular ResNet
python -u src/phase3_models.py
python -u src/phase3_nn.py

# Phase 4: Optuna hyperparameter optimization
python -u src/phase4_optuna_hpo.py

# Phase 5: 10-fold x 3-seed top-3 upgrade, diversity audit, nested CV ensembling & calibration check
python -u src/phase5_ensemble.py --upgrade-10fold

# Phase 6: Multi-rule threshold optimization, safe 100% 5-seed refit & drift audit
python -u src/phase6_refit_threshold.py

# Phase 7: Verified submission, validation table update, diagnostic plots & packaging
python -u src/phase7_report_plots.py
```
"""
    readme_path = PROJECT_ROOT / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    print(f"Wrote {readme_path}.")
    return readme_path


def main() -> None:
    set_global_seed(SEED)
    ensure_dirs()
    train, test = load_data()
    y = train[TARGET_COL].values.astype(np.int64)

    p5_summary = json.loads((OUTPUTS_DIR / "phase5_ensemble_summary.json").read_text(encoding="utf-8"))
    p6_summary = json.loads((OUTPUTS_DIR / "phase6_refit_summary.json").read_text(encoding="utf-8"))

    t_final = float(p6_summary["t_final"])
    sel_arr_name = str(p6_summary["drift_audit"]["selected_test_array"])
    final_test_probs = np.load(TEST_PRED_DIR / f"{sel_arr_name}.npy")
    chosen_rule = p6_summary["threshold_optimization"]["chosen_rule"]
    oof_pos_rate = float(p6_summary["threshold_optimization"]["rules"][chosen_rule]["full_oof_pos_rate_at_lock"])

    print("=" * 105)
    print("PHASE 7: FINAL SUBMISSION VERIFICATION, DIAGNOSTIC PLOTS & CLEAN PACKAGING")
    print("=" * 105)
    print(f"Using selected final test probabilities: models/test/{sel_arr_name}.npy | t_final = {t_final:.4f}")

    # 1 & 2. Generate & strictly verify submission.csv
    sub_info = generate_and_strictly_verify_submission(
        test=test,
        final_test_probs=final_test_probs,
        t_final=t_final,
        oof_pos_rate=oof_pos_rate,
    )

    # 3. Update validation_results.csv
    val_df = update_validation_results_csv(y, p5_summary, p6_summary, sub_info)

    # 4. Generate & verify all 6 diagnostic plots (dpi=150, Agg)
    print("\nGenerating diagnostic plots (dpi=150, Agg backend)...")
    plot_model_comparison(val_df, OUTPUTS_DIR / "model_comparison.png")
    plot_threshold_analysis(p6_summary, OUTPUTS_DIR / "threshold_analysis.png")
    plot_pr_curve(y, p5_summary, p6_summary, OUTPUTS_DIR / "pr_curve.png")
    plot_confusion_matrix(y, p6_summary, OUTPUTS_DIR / "confusion_matrix.png")
    plot_feature_importance(p6_summary, OUTPUTS_DIR / "feature_importance.png")

    required_plots = [
        OUTPUTS_DIR / "model_comparison.png",
        OUTPUTS_DIR / "threshold_analysis.png",
        OUTPUTS_DIR / "pr_curve.png",
        OUTPUTS_DIR / "confusion_matrix.png",
        OUTPUTS_DIR / "feature_importance.png",
        OUTPUTS_DIR / "oof_correlation_heatmap.png",
    ]
    for pp in required_plots:
        assert pp.exists() and pp.stat().st_size > 1000, f"Diagnostic plot missing or empty: {pp}"
        print(f"  [OK] {pp.name:<32s} ({pp.stat().st_size:,} bytes)")

    # 5. Packaging: requirements.txt & README.md
    write_requirements_txt()
    write_readme_md(p5_summary, p6_summary, sub_info)

    # Save Phase 7 summary artifact
    save_json(
        {
            "submission": sub_info,
            "plots": [str(p) for p in required_plots],
            "validation_results_rows": int(len(val_df)),
        },
        OUTPUTS_DIR / "phase7_summary.json",
    )
    print("\nPhase 7 complete! All artifacts verified and packaged.")


if __name__ == "__main__":
    main()
