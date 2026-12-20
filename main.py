"""
End-to-end production CLI for the winning 6-family Bank Marketing ensemble.

Modes:
  1. Train (5 seeds x 6 diverse model families on 100% of data/train.csv):
       python main.py train

  2. Predict (standalone inference from saved artifacts, no retraining):
       python main.py predict --input data/test.csv --output outputs/submission.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from feature_engineering import (
    ALL_FEATURE_GROUPS,
    FREQ_COLS,
    GROUP_AGG_KEYS,
    TE_COLS,
    _add_stateless_groups,
    _compute_te_key_frame,
)
from phase3_nn import TabularResNet
from utils import (
    ID_COL,
    RAW_FEATURES,
    SEED,
    TARGET_COL,
    set_global_seed,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

T_FINAL = 0.1968
REFIT_SEEDS = [42, 1042, 2042, 3042, 4042]
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
DEFAULT_TEST_PATH = PROJECT_ROOT / "data" / "test.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "saved_ensemble"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "submission.csv"


# Exact locked specifications of the 6 winning diverse family champions (weight = 1/6 each)
CHAMPION_SPECS: list[dict] = [
    {
        "name": "p5_10f3s_lgb_et",
        "family": "lightgbm",
        "weight": 1.0 / 6.0,
        "groups": ["G3_demographics", "G5_group_aggs", "G1_recency_waves"],
        "cat_as_str": False,
        "fixed_budget": 275,
        "params": {
            "objective": "binary",
            "subsample_freq": 1,
            "extra_trees": True,
            "learning_rate": 0.03658958500325943,
            "num_leaves": 52,
            "max_depth": 5,
            "min_child_samples": 42,
            "colsample_bytree": 0.7384285763088577,
            "subsample": 0.8989152355896921,
            "reg_alpha": 0.0025136364123912553,
            "reg_lambda": 24.56822725659756,
            "cat_smooth": 7.33971981551187,
            "min_data_per_group": 96,
        },
    },
    {
        "name": "p5_10f3s_lgb",
        "family": "lightgbm",
        "weight": 1.0 / 6.0,
        "groups": ["G3_demographics", "G5_group_aggs", "G1_recency_waves"],
        "cat_as_str": False,
        "fixed_budget": 288,
        "params": {
            "objective": "binary",
            "subsample_freq": 1,
            "extra_trees": False,
            "learning_rate": 0.023306442664973195,
            "num_leaves": 13,
            "max_depth": 6,
            "min_child_samples": 35,
            "colsample_bytree": 0.8247951523379166,
            "subsample": 0.8497417192475983,
            "reg_alpha": 0.009087822936331862,
            "reg_lambda": 4.4794262141796555,
            "cat_smooth": 47.95552786150368,
            "min_data_per_group": 117,
        },
    },
    {
        "name": "p5_10f3s_xgb",
        "family": "xgboost",
        "weight": 1.0 / 6.0,
        "groups": ["G3_demographics", "G5_group_aggs", "G1_recency_waves"],
        "cat_as_str": False,
        "fixed_budget": 301,
        "params": {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "enable_categorical": True,
            "learning_rate": 0.029232417980361265,
            "max_depth": 4,
            "min_child_weight": 4.841304088056443,
            "colsample_bytree": 0.6563309795243766,
            "subsample": 0.6515249854097642,
            "reg_alpha": 0.42571921125587775,
            "reg_lambda": 27.50001675317837,
            "gamma": 0.8836014649738893,
            "max_cat_to_onehot": 4,
            "max_cat_threshold": 37,
        },
    },
    {
        "name": "p4_tuned_catboost",
        "family": "catboost",
        "weight": 1.0 / 6.0,
        "groups": ["G3_demographics", "G5_group_aggs", "G6b_num_as_cat", "G1_recency_waves"],
        "cat_as_str": True,
        "fixed_budget": 395,
        "params": {
            "loss_function": "Logloss",
            "eval_metric": "Logloss",
            "learning_rate": 0.04,
            "depth": 6,
            "l2_leaf_reg": 6.0,
            "random_strength": 1.2,
            "bagging_temperature": 0.5,
            "min_data_in_leaf": 30,
            "rsm": 0.8,
            "max_ctr_complexity": 2,
        },
    },
    {
        "name": "p3_pytorch_resnet",
        "family": "pytorch_resnet",
        "weight": 1.0 / 6.0,
        "groups": [
            "G3_demographics",
            "G5_group_aggs",
            "G1_recency_waves",
            "G6c_nested_te",
            "G_poutcome_housing",
        ],
        "cat_as_str": True,
        "fixed_budget": 9,
        "params": {
            "hidden_dim": 192,
            "n_blocks": 2,
            "dropout": 0.25,
            "emb_dropout": 0.10,
            "lr": 1.5e-3,
            "weight_decay": 3e-4,
            "batch_size": 512,
            "t_max": 35,
        },
    },
    {
        "name": "p3_hgb_core",
        "family": "histgb",
        "weight": 1.0 / 6.0,
        "groups": ["G3_demographics", "G5_group_aggs"],
        "cat_as_str": False,
        "fixed_budget": 155,
        "params": {
            "loss": "log_loss",
            "learning_rate": 0.04,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 40,
            "l2_regularization": 3.0,
            "categorical_features": "from_dtype",
        },
    },
]


# ---------------------------------------------------------------------------
# Serializable Leak-Free Stateful Feature Preprocessor
# ---------------------------------------------------------------------------

class GlobalFeaturePreprocessor:
    """
    Fits all stateful feature transforms once on 100% of train.csv so standalone
    `predict` can transform any unseen test CSV identically without train.csv.
    """

    def __init__(self, te_smoothing: float = 20.0) -> None:
        self.te_smoothing = float(te_smoothing)
        self.fitted = False
        # G5 balance group stats
        self.global_med: float = 0.0
        self.global_mean: float = 0.0
        self.global_std: float = 1.0
        self.global_sorted: np.ndarray = np.array([], dtype=np.float64)
        self.med_maps: dict[str, dict] = {}
        self.mean_maps: dict[str, dict] = {}
        self.std_maps: dict[str, dict] = {}
        self.sorted_by_g: dict[str, dict[str, np.ndarray]] = {}
        # G6a frequency maps
        self.freq_maps: dict[str, dict] = {}
        # G6c full-train smoothed TE maps (used at test inference)
        self.outer_prior: float = 0.0
        self.outer_te_maps: dict[str, dict] = {}
        # Categorical vocabularies learned from full train
        self.cat_vocab: dict[str, list[str]] = {}

    def fit(self, train_df: pd.DataFrame, y: np.ndarray) -> "GlobalFeaturePreprocessor":
        y_arr = np.asarray(y, dtype=np.float64)
        tr_bal = train_df["balance"].to_numpy(dtype=np.float64)
        self.global_med = float(np.median(tr_bal))
        self.global_mean = float(np.mean(tr_bal))
        self.global_std = float(np.std(tr_bal)) + 1e-5
        self.global_sorted = np.sort(tr_bal)

        for g in GROUP_AGG_KEYS:
            tr_g = train_df[g].astype(str)
            stats = pd.DataFrame({"g": tr_g.values, "bal": tr_bal}).groupby("g")["bal"].agg(["median", "mean", "std"])
            self.med_maps[g] = stats["median"].to_dict()
            self.mean_maps[g] = stats["mean"].to_dict()
            self.std_maps[g] = stats["std"].fillna(self.global_std).replace(0.0, self.global_std).to_dict()
            self.sorted_by_g[g] = {
                k: np.sort(sub.to_numpy(dtype=np.float64))
                for k, sub in pd.Series(tr_bal).groupby(tr_g.values)
            }

        n_tr = float(len(train_df))
        for col in FREQ_COLS:
            self.freq_maps[col] = (train_df[col].value_counts() / n_tr).to_dict()

        self.outer_prior = float(y_arr.mean())
        tr_keys = _compute_te_key_frame(train_df)
        for col in TE_COLS:
            df_out = pd.DataFrame({"k": tr_keys[col].values, "y": y_arr})
            agg = df_out.groupby("k")["y"].agg(["sum", "count"])
            self.outer_te_maps[col] = (
                (agg["sum"] + self.te_smoothing * self.outer_prior) / (agg["count"] + self.te_smoothing)
            ).to_dict()

        # Fit union of all categorical vocabularies across all feature groups
        X_all, all_cats = _add_stateless_groups(train_df, set(ALL_FEATURE_GROUPS))
        for c in dict.fromkeys(all_cats):
            self.cat_vocab[c] = sorted(X_all[c].astype(str).unique().tolist())

        self.fitted = True
        return self

    def _apply_group_aggs(self, raw_df: pd.DataFrame, X_out: pd.DataFrame) -> None:
        split_bal = raw_df["balance"].to_numpy(dtype=np.float64)
        for g in GROUP_AGG_KEYS:
            split_g = raw_df[g].astype(str)
            meds = split_g.map(self.med_maps[g]).fillna(self.global_med).to_numpy(dtype=np.float64)
            means = split_g.map(self.mean_maps[g]).fillna(self.global_mean).to_numpy(dtype=np.float64)
            stds = split_g.map(self.std_maps[g]).fillna(self.global_std).to_numpy(dtype=np.float64)

            X_out[f"bal_diff_med_by_{g}"] = split_bal - meds
            X_out[f"bal_zscore_by_{g}"] = (split_bal - means) / np.maximum(stds, 1e-5)

            pct = np.empty(len(split_bal), dtype=np.float64)
            g_arr = split_g.to_numpy()
            g_sorted_map = self.sorted_by_g[g]
            for cat_val in np.unique(g_arr):
                mask = g_arr == cat_val
                ref_sorted = g_sorted_map.get(cat_val, self.global_sorted)
                vals = split_bal[mask]
                lo = np.searchsorted(ref_sorted, vals, side="left")
                hi = np.searchsorted(ref_sorted, vals, side="right")
                pct[mask] = 0.5 * (lo + hi) / float(len(ref_sorted))
            X_out[f"bal_pctrank_by_{g}"] = pct

    def _apply_freq(self, raw_df: pd.DataFrame, X_out: pd.DataFrame) -> None:
        for col in FREQ_COLS:
            X_out[f"freq_{col}"] = raw_df[col].map(self.freq_maps[col]).fillna(0.0).astype(np.float64)

    def _apply_cats(self, X_out: pd.DataFrame, cat_cols: list[str], cat_as_str: bool) -> list[str]:
        cat_cols = list(dict.fromkeys(cat_cols))
        if cat_as_str:
            for c in cat_cols:
                X_out[c] = X_out[c].astype(str)
        else:
            for c in cat_cols:
                dtype = pd.CategoricalDtype(categories=self.cat_vocab[c])
                X_out[c] = X_out[c].astype(str).astype(dtype)
        return cat_cols

    def build_train_features(
        self,
        train_df: pd.DataFrame,
        y: np.ndarray,
        groups: list[str] | set[str],
        cat_as_str: bool = False,
        inner_splits: int = 5,
        inner_seed: int = SEED,
    ) -> tuple[pd.DataFrame, list[str]]:
        """Build leak-free training features (using internal K-fold OOF TE when G6c_nested_te is active)."""
        assert self.fitted, "Call .fit(train_df, y) first!"
        group_set = set(groups)
        X_tr, cat_cols = _add_stateless_groups(train_df, group_set)

        if "G5_group_aggs" in group_set:
            self._apply_group_aggs(train_df, X_tr)
        if "G6a_freq" in group_set:
            self._apply_freq(train_df, X_tr)
        if "G6c_nested_te" in group_set:
            y_arr = np.asarray(y, dtype=np.float64)
            tr_keys = _compute_te_key_frame(train_df)
            inner_skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=inner_seed)
            splits = list(inner_skf.split(tr_keys, y_arr.astype(np.int64)))
            for col in TE_COLS:
                tr_vals = tr_keys[col]
                tr_encoded = np.empty(len(train_df), dtype=np.float64)
                for in_tr_idx, in_va_idx in splits:
                    y_in = y_arr[in_tr_idx]
                    prior_in = float(y_in.mean())
                    df_in = pd.DataFrame({"k": tr_vals.iloc[in_tr_idx].values, "y": y_in})
                    agg = df_in.groupby("k")["y"].agg(["sum", "count"])
                    smooth_map = ((agg["sum"] + self.te_smoothing * prior_in) / (agg["count"] + self.te_smoothing)).to_dict()
                    tr_encoded[in_va_idx] = (
                        tr_vals.iloc[in_va_idx].map(smooth_map).fillna(prior_in).to_numpy(dtype=np.float64)
                    )
                X_tr[f"te_{col}"] = tr_encoded

        cat_cols = self._apply_cats(X_tr, cat_cols, cat_as_str=cat_as_str)
        assert ID_COL not in X_tr.columns and TARGET_COL not in X_tr.columns
        return X_tr, cat_cols

    def transform_test(
        self,
        test_df: pd.DataFrame,
        groups: list[str] | set[str],
        cat_as_str: bool = False,
    ) -> tuple[pd.DataFrame, list[str]]:
        """Transform unseen test rows using strictly pre-fitted training statistics."""
        assert self.fitted, "Preprocessor is not fitted!"
        group_set = set(groups)
        X_te, cat_cols = _add_stateless_groups(test_df, group_set)

        if "G5_group_aggs" in group_set:
            self._apply_group_aggs(test_df, X_te)
        if "G6a_freq" in group_set:
            self._apply_freq(test_df, X_te)
        if "G6c_nested_te" in group_set:
            te_keys = _compute_te_key_frame(test_df)
            for col in TE_COLS:
                X_te[f"te_{col}"] = (
                    te_keys[col].map(self.outer_te_maps[col]).fillna(self.outer_prior).to_numpy(dtype=np.float64)
                )

        cat_cols = self._apply_cats(X_te, cat_cols, cat_as_str=cat_as_str)
        assert ID_COL not in X_te.columns and TARGET_COL not in X_te.columns
        return X_te, cat_cols


# ---------------------------------------------------------------------------
# Submission Writing & Strict Verification
# ---------------------------------------------------------------------------

def write_and_verify_submission(
    input_df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    output_path: Path,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    p = np.asarray(probs, dtype=np.float64)
    assert len(p) == len(input_df), f"Length mismatch: {len(p)} vs {len(input_df)}"
    assert np.all(np.isfinite(p)), "Predicted probabilities contain NaN or Inf!"

    preds = (p >= float(threshold)).astype(np.int64)
    ids = input_df[ID_COL].to_numpy(dtype=np.int64)
    sub_df = pd.DataFrame({ID_COL: ids, TARGET_COL: preds})
    sub_df.to_csv(output_path, index=False, lineterminator="\n")

    # Programmatic verification from disk
    assert output_path.exists() and output_path.stat().st_size > 0, f"Missing or empty output at {output_path}"
    raw_lines = output_path.read_text(encoding="utf-8").splitlines()
    assert raw_lines[0] == f"{ID_COL},{TARGET_COL}", f"Invalid header: {raw_lines[0]!r}"
    assert len(raw_lines) == len(input_df) + 1, f"Expected {len(input_df) + 1} lines, got {len(raw_lines)}"

    row_re = re.compile(r"^\d+,[01]$")
    for idx, line in enumerate(raw_lines[1:], start=2):
        assert row_re.match(line) is not None, f"Malformed CSV line {idx}: {line!r}"

    chk = pd.read_csv(output_path)
    assert list(chk.columns) == [ID_COL, TARGET_COL]
    assert len(chk) == len(input_df)
    assert int(chk.isna().sum().sum()) == 0, "Submission contains NaNs!"
    assert int(chk[ID_COL].nunique()) == len(chk), "Submission contains duplicate IDs!"
    assert np.array_equal(chk[ID_COL].to_numpy(), ids), "Submission IDs do not match input IDs 1-to-1!"
    assert set(chk[TARGET_COL].unique().tolist()).issubset({0, 1}), "Invalid class labels!"

    n_zero = int((chk[TARGET_COL] == 0).sum())
    n_one = int((chk[TARGET_COL] == 1).sum())
    pos_rate = float(n_one / len(chk))

    print("\n" + "=" * 95)
    print("SUBMISSION VERIFICATION PASSED")
    print("=" * 95)
    print(f"Output path:   {output_path} ({output_path.stat().st_size:,} bytes, {len(raw_lines):,} lines)")
    print(f"Threshold:     t_final = {threshold:.4f}")
    print(f"Class counts:  0 -> {n_zero:,} | 1 -> {n_one:,} | Positive rate: {pos_rate:.4%}")
    print("First 5 rows:")
    print(chk.head(5).to_string(index=False))
    print("Last 5 rows:")
    print(chk.tail(5).to_string(index=False))

    return {
        "path": str(output_path),
        "n_rows": int(len(chk)),
        "n_zero": n_zero,
        "n_one": n_one,
        "pos_rate": pos_rate,
    }


# ---------------------------------------------------------------------------
# Train Mode: Fit 6 Champions x 5 Seeds on 100% of Train & Save Artifacts
# ---------------------------------------------------------------------------

def run_train(
    train_path: Path,
    test_path: Path | None,
    model_dir: Path,
    output_path: Path,
) -> None:
    t_start = time.time()
    set_global_seed(SEED)
    model_dir.mkdir(parents=True, exist_ok=True)

    assert train_path.exists(), f"Training CSV not found at {train_path}"
    train_df = pd.read_csv(train_path)
    expected_train_cols = {ID_COL, TARGET_COL, *RAW_FEATURES}
    assert expected_train_cols.issubset(set(train_df.columns)), (
        f"Missing columns in {train_path}: {expected_train_cols - set(train_df.columns)}"
    )
    y = train_df[TARGET_COL].to_numpy(dtype=np.int64)

    print("=" * 95)
    print(f"TRAIN MODE: FITTING 6-FAMILY ENSEMBLE (5 SEEDS x 100% DATA = {len(train_df):,} ROWS)")
    print(f"Artifact directory: {model_dir}")
    print("=" * 95)

    # 1. Fit & save global stateful feature preprocessor
    fe = GlobalFeaturePreprocessor(te_smoothing=20.0).fit(train_df, y)
    fe_path = model_dir / "feature_preprocessor.joblib"
    joblib.dump(fe, fe_path)
    print(f"[Preprocessor] Saved fitted GlobalFeaturePreprocessor -> {fe_path}")

    # Cache deterministic training matrices that do not use seed-dependent inner TE
    train_feature_cache: dict[tuple[tuple[str, ...], bool], tuple[pd.DataFrame, list[str]]] = {}

    manifest_models = []
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for spec in CHAMPION_SPECS:
        t_m = time.time()
        name = spec["name"]
        fam = spec["family"]
        groups = spec["groups"]
        cat_as_str = spec["cat_as_str"]
        budget = int(spec["fixed_budget"])
        params = dict(spec["params"])
        uses_te = "G6c_nested_te" in set(groups)

        cache_key = (tuple(groups), cat_as_str)
        if not uses_te and cache_key not in train_feature_cache:
            train_feature_cache[cache_key] = fe.build_train_features(
                train_df, y, groups=groups, cat_as_str=cat_as_str
            )

        artifact_files = []
        print(f"\n[Train] {name:<22s} | family={fam:<14s} | budget={budget:<4d} | seeds={REFIT_SEEDS}")

        for s in REFIT_SEEDS:
            if uses_te:
                X_tr, cat_cols = fe.build_train_features(
                    train_df, y, groups=groups, cat_as_str=cat_as_str, inner_splits=5, inner_seed=s
                )
            else:
                X_tr, cat_cols = train_feature_cache[cache_key]

            if fam == "lightgbm":
                mdl = lgb.LGBMClassifier(
                    n_estimators=budget,
                    random_state=s,
                    n_jobs=-1,
                    verbose=-1,
                    **params,
                )
                mdl.fit(X_tr, y)
                rel_file = f"{name}_seed{s}.joblib"
                joblib.dump({"model": mdl, "columns": list(X_tr.columns)}, model_dir / rel_file)
                artifact_files.append(rel_file)

            elif fam == "xgboost":
                mdl = XGBClassifier(
                    n_estimators=budget,
                    random_state=s,
                    n_jobs=-1,
                    **params,
                )
                mdl.fit(X_tr, y, verbose=False)
                rel_file = f"{name}_seed{s}.joblib"
                joblib.dump({"model": mdl, "columns": list(X_tr.columns)}, model_dir / rel_file)
                artifact_files.append(rel_file)

            elif fam == "catboost":
                mdl = CatBoostClassifier(
                    iterations=budget,
                    random_seed=s,
                    thread_count=-1,
                    verbose=0,
                    **params,
                )
                mdl.fit(X_tr, y, cat_features=cat_cols, use_best_model=False)
                rel_file = f"{name}_seed{s}.cbm"
                mdl.save_model(str(model_dir / rel_file))
                artifact_files.append(rel_file)

            elif fam == "histgb":
                mdl = HistGradientBoostingClassifier(
                    max_iter=budget,
                    early_stopping=False,
                    random_state=s,
                    **params,
                )
                mdl.fit(X_tr, y)
                rel_file = f"{name}_seed{s}.joblib"
                joblib.dump({"model": mdl, "columns": list(X_tr.columns)}, model_dir / rel_file)
                artifact_files.append(rel_file)

            elif fam == "pytorch_resnet":
                num_cols = [c for c in X_tr.columns if c not in cat_cols]
                imp = SimpleImputer(strategy="median")
                qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=s)
                sc = StandardScaler()
                tr_num = np.clip(
                    sc.fit_transform(qt.fit_transform(imp.fit_transform(X_tr[num_cols]))), -5.0, 5.0
                ).astype(np.float32)

                cat_mappings: dict[str, dict[str, int]] = {}
                tr_cat_list, cards = [], []
                for c in cat_cols:
                    uniq = sorted(X_tr[c].astype(str).unique().tolist())
                    mapping = {v: i + 1 for i, v in enumerate(uniq)}
                    cat_mappings[c] = mapping
                    cards.append(len(uniq))
                    tr_cat_list.append(X_tr[c].astype(str).map(mapping).fillna(0).to_numpy(dtype=np.int64))
                tr_cat = np.stack(tr_cat_list, axis=1)

                torch.manual_seed(s)
                np.random.seed(s)
                net = TabularResNet(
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
                optimizer = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=params["t_max"], eta_min=1e-5)

                for _ in range(budget):
                    net.train()
                    for bx_num, bx_cat, by in loader:
                        bx_num, bx_cat, by = bx_num.to(device), bx_cat.to(device), by.to(device)
                        optimizer.zero_grad(set_to_none=True)
                        loss = criterion(net(bx_num, bx_cat), by)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                        optimizer.step()
                    scheduler.step()

                prep_file = f"{name}_seed{s}_prep.joblib"
                weights_file = f"{name}_seed{s}.pt"
                joblib.dump(
                    {
                        "num_cols": num_cols,
                        "cat_cols": cat_cols,
                        "imp": imp,
                        "qt": qt,
                        "sc": sc,
                        "cat_mappings": cat_mappings,
                        "cards": cards,
                        "arch_params": {
                            "num_dim": tr_num.shape[1],
                            "cat_cardinalities": cards,
                            "hidden_dim": params["hidden_dim"],
                            "n_blocks": params["n_blocks"],
                            "dropout": params["dropout"],
                            "emb_dropout": params["emb_dropout"],
                        },
                    },
                    model_dir / prep_file,
                )
                torch.save(net.cpu().state_dict(), model_dir / weights_file)
                artifact_files.append({"prep": prep_file, "weights": weights_file})
            else:
                raise ValueError(f"Unsupported family: {fam}")

        print(f"  -> Saved {len(artifact_files)} seed artifacts in {time.time() - t_m:.1f}s")
        manifest_models.append(
            {
                "name": name,
                "family": fam,
                "weight": float(spec["weight"]),
                "groups": list(groups),
                "cat_as_str": bool(cat_as_str),
                "fixed_budget": budget,
                "seeds": list(REFIT_SEEDS),
                "artifacts": artifact_files,
            }
        )

    manifest = {
        "ensemble_name": "ens_equal_diverse",
        "calibrator": "none",
        "t_final": T_FINAL,
        "threshold_rule": "t_pi (F1*/2)",
        "train_rows": int(len(train_df)),
        "train_positive_rate": float(y.mean()),
        "feature_preprocessor": "feature_preprocessor.joblib",
        "models": manifest_models,
    }
    manifest_path = model_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[Manifest] Saved ensemble manifest -> {manifest_path} (total train time: {time.time() - t_start:.1f}s)")

    # Generate submission immediately using the saved ensemble artifacts (verifying end-to-end load & predict!)
    if test_path is not None and test_path.exists():
        run_predict(input_path=test_path, output_path=output_path, model_dir=model_dir, threshold_override=None)
    else:
        print(f"Note: Test file {test_path} not found; skipping initial submission generation.")


# ---------------------------------------------------------------------------
# Predict Mode: Load Saved Ensemble & Predict Without Retraining
# ---------------------------------------------------------------------------

def predict_probabilities_from_saved(input_df: pd.DataFrame, model_dir: Path) -> tuple[np.ndarray, float]:
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Saved ensemble manifest not found at {manifest_path}. Run `python main.py train` first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fe: GlobalFeaturePreprocessor = joblib.load(model_dir / manifest["feature_preprocessor"])

    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_feature_cache: dict[tuple[tuple[str, ...], bool], tuple[pd.DataFrame, list[str]]] = {}
    ensemble_probs = np.zeros(len(input_df), dtype=np.float64)
    total_weight = 0.0

    for m_info in manifest["models"]:
        name = m_info["name"]
        fam = m_info["family"]
        weight = float(m_info["weight"])
        groups = m_info["groups"]
        cat_as_str = bool(m_info["cat_as_str"])
        artifacts = m_info["artifacts"]

        cache_key = (tuple(groups), cat_as_str)
        if cache_key not in test_feature_cache:
            test_feature_cache[cache_key] = fe.transform_test(input_df, groups=groups, cat_as_str=cat_as_str)
        X_te, cat_cols = test_feature_cache[cache_key]

        model_probs = np.zeros(len(input_df), dtype=np.float64)
        n_seeds = len(artifacts)

        for art in artifacts:
            if fam in ("lightgbm", "xgboost", "histgb"):
                bundle = joblib.load(model_dir / art)
                mdl = bundle["model"]
                cols = bundle["columns"]
                p_s = mdl.predict_proba(X_te[cols])[:, 1].astype(np.float64)

            elif fam == "catboost":
                mdl = CatBoostClassifier()
                mdl.load_model(str(model_dir / art))
                p_s = mdl.predict_proba(X_te)[:, 1].astype(np.float64)

            elif fam == "pytorch_resnet":
                prep = joblib.load(model_dir / art["prep"])
                num_cols = prep["num_cols"]
                c_cols = prep["cat_cols"]
                te_num = np.clip(
                    prep["sc"].transform(prep["qt"].transform(prep["imp"].transform(X_te[num_cols]))),
                    -5.0,
                    5.0,
                ).astype(np.float32)

                te_cat_list = [
                    X_te[c].astype(str).map(prep["cat_mappings"][c]).fillna(0).to_numpy(dtype=np.int64)
                    for c in c_cols
                ]
                te_cat = np.stack(te_cat_list, axis=1)

                net = TabularResNet(**prep["arch_params"]).to(device)
                state = torch.load(model_dir / art["weights"], map_location=device, weights_only=True)
                net.load_state_dict(state)
                net.eval()

                # Batch inference to handle arbitrary input sizes with low memory
                preds_chunks = []
                bs = 4096
                with torch.no_grad():
                    for start in range(0, len(input_df), bs):
                        end = min(start + bs, len(input_df))
                        logits = net(
                            torch.from_numpy(te_num[start:end]).to(device),
                            torch.from_numpy(te_cat[start:end]).to(device),
                        )
                        preds_chunks.append(torch.sigmoid(logits).cpu().numpy().astype(np.float64))
                p_s = np.concatenate(preds_chunks, axis=0)
            else:
                raise ValueError(f"Unsupported model family in manifest: {fam}")

            model_probs += p_s / float(n_seeds)

        print(f"  [Predict] {name:<22s} ({fam:<14s}, {n_seeds} seeds) -> mean_prob={model_probs.mean():.5f}")
        ensemble_probs += weight * model_probs
        total_weight += weight

    ensemble_probs = ensemble_probs / max(total_weight, 1e-12)
    t_locked = float(manifest.get("t_final", T_FINAL))
    return ensemble_probs, t_locked


def run_predict(
    input_path: Path,
    output_path: Path,
    model_dir: Path,
    threshold_override: float | None = None,
) -> None:
    t0 = time.time()
    assert input_path.exists(), f"Input CSV not found at {input_path}"
    input_df = pd.read_csv(input_path)
    required_cols = {ID_COL, *RAW_FEATURES}
    assert required_cols.issubset(set(input_df.columns)), (
        f"Input CSV missing required columns: {required_cols - set(input_df.columns)}"
    )

    print("\n" + "=" * 95)
    print(f"PREDICT MODE: LOADING SAVED ENSEMBLE FROM {model_dir}")
    print(f"Input: {input_path} ({len(input_df):,} rows) -> Output: {output_path}")
    print("=" * 95)

    probs, t_manifest = predict_probabilities_from_saved(input_df, model_dir=model_dir)
    t_use = float(threshold_override) if threshold_override is not None else t_manifest
    print(f"\nEnsemble mean probability: {probs.mean():.6f} | Inference time: {time.time() - t0:.2f}s")

    write_and_verify_submission(input_df=input_df, probs=probs, threshold=t_use, output_path=output_path)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bank Marketing 6-Model Ensemble CLI (`train` and `predict` modes)"
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # python main.py train
    p_train = subparsers.add_parser(
        "train",
        help="Train the 6 champion models (5 seeds on 100% of data/train.csv), save artifacts, and write submission.",
    )
    p_train.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH, help="Path to training CSV")
    p_train.add_argument("--test", type=Path, default=DEFAULT_TEST_PATH, help="Path to test CSV for submission")
    p_train.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory to save fitted ensemble")
    p_train.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output submission CSV path")

    # python main.py predict --input data/test.csv --output outputs/submission.csv
    p_pred = subparsers.add_parser(
        "predict",
        help="Load models/saved_ensemble/ and generate predictions using locked t_final = 0.1968 without retraining.",
    )
    p_pred.add_argument("--input", type=Path, default=DEFAULT_TEST_PATH, help="Input test CSV path")
    p_pred.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output submission CSV path")
    p_pred.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Saved ensemble directory")
    p_pred.add_argument("--threshold", type=float, default=None, help=f"Optional threshold override (default: {T_FINAL})")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "train":
        run_train(
            train_path=args.train,
            test_path=args.test,
            model_dir=args.model_dir,
            output_path=args.output,
        )
    elif args.mode == "predict":
        run_predict(
            input_path=args.input,
            output_path=args.output,
            model_dir=args.model_dir,
            threshold_override=args.threshold,
        )
    else:
        parser.error(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
