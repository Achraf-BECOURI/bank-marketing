from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from utils import ID_COL, RAW_CAT_COLS, RAW_FEATURES, SEED, TARGET_COL

CORE_FEATURE_GROUPS = [
    "G3_demographics",
    "G5_group_aggs",
]

ALL_FEATURE_GROUPS = [
    "G1_recency_waves",
    "G2_financial",
    "G3_demographics",
    "G4_interactions",
    "G5_group_aggs",
    "G6a_freq",
    "G6b_num_as_cat",
    "G6c_nested_te",
    "G_poutcome_housing",
]

GROUP_AGG_KEYS = ["job", "education", "marital", "poutcome"]
FREQ_COLS = ["age", "balance", "pdays", "previous", "job", "education"]
TE_COLS = [
    "pdays",
    "age",
    "pdays_bin_poutcome",
    "poutcome_housing_loan",
    "job_marital",
    "job_education",
    "housing_loan_default",
]


def _compute_pdays_bin(pdays: pd.Series) -> pd.Series:
    vals = pdays.to_numpy()
    out = np.full(len(vals), "never", dtype=object)
    out[(vals >= 0) & (vals < 80)] = "0_79"
    out[(vals >= 80) & (vals <= 105)] = "80_105"
    out[(vals > 105) & (vals < 170)] = "106_169"
    out[(vals >= 170) & (vals <= 198)] = "170_198"
    out[(vals > 198) & (vals < 315)] = "199_314"
    out[(vals >= 315) & (vals <= 385)] = "315_385"
    out[vals > 385] = "386_plus"
    return pd.Series(out, index=pdays.index, dtype=object)


def _compute_age_bin(age: pd.Series) -> pd.Series:
    vals = age.to_numpy()
    out = np.full(len(vals), "31_40", dtype=object)
    out[vals <= 25] = "le_25"
    out[(vals > 25) & (vals <= 30)] = "26_30"
    out[(vals > 30) & (vals <= 40)] = "31_40"
    out[(vals > 40) & (vals <= 50)] = "41_50"
    out[(vals > 50) & (vals < 60)] = "51_59"
    out[vals == 60] = "60"
    out[(vals > 60) & (vals < 70)] = "61_69"
    out[vals >= 70] = "70_plus"
    return pd.Series(out, index=age.index, dtype=object)


def _compute_te_key_frame(df: pd.DataFrame) -> pd.DataFrame:
    pdays_bin = _compute_pdays_bin(df["pdays"])
    out = pd.DataFrame(index=df.index)
    out["pdays"] = df["pdays"].astype(str)
    out["age"] = df["age"].astype(str)
    out["pdays_bin_poutcome"] = pdays_bin + "__" + df["poutcome"].astype(str)
    out["poutcome_housing_loan"] = (
        df["poutcome"].astype(str) + "__" + df["housing"].astype(str) + "__" + df["loan"].astype(str)
    )
    out["job_marital"] = df["job"].astype(str) + "__" + df["marital"].astype(str)
    out["job_education"] = df["job"].astype(str) + "__" + df["education"].astype(str)
    out["housing_loan_default"] = (
        df["housing"].astype(str) + "__" + df["loan"].astype(str) + "__" + df["default"].astype(str)
    )
    return out


def _add_stateless_groups(
    raw_df: pd.DataFrame,
    groups: set[str],
    senior_age_cutoff: int = 60,
) -> tuple[pd.DataFrame, list[str]]:
    X = raw_df[RAW_FEATURES].copy()
    assert ID_COL not in X.columns and TARGET_COL not in X.columns
    cat_cols = list(RAW_CAT_COLS)

    pdays = raw_df["pdays"]
    prev = raw_df["previous"]
    bal = raw_df["balance"]
    age = raw_df["age"]
    poutcome = raw_df["poutcome"].astype(str)
    housing = raw_df["housing"].astype(str)
    loan = raw_df["loan"].astype(str)
    default = raw_df["default"].astype(str)
    job = raw_df["job"].astype(str)
    marital = raw_df["marital"].astype(str)
    education = raw_df["education"].astype(str)

    pdays_bin = _compute_pdays_bin(pdays)

    if "G1_recency_waves" in groups:
        contacted = pdays != -1
        pdays_clean = pdays.astype(np.float64).where(contacted, np.nan)

        X["was_previously_contacted"] = contacted.astype(np.int8)
        X["pdays_clean"] = pdays_clean
        X["log1p_previous"] = np.log1p(prev.astype(np.float64))
        X["previous_clipped"] = prev.clip(upper=15).astype(np.int16)
        X["has_pos_poutcome"] = (poutcome == "success").astype(np.int8)

        X["pdays_wave_90"] = ((pdays >= 80) & (pdays <= 105)).astype(np.int8)
        X["pdays_wave_180"] = ((pdays >= 170) & (pdays <= 198)).astype(np.int8)
        X["pdays_trough_365"] = ((pdays >= 315) & (pdays <= 385)).astype(np.int8)
        X["pdays_gt_380"] = (pdays > 380).astype(np.int8)

        X["pdays_dist_92"] = np.abs(pdays_clean - 92.0)
        X["pdays_dist_182"] = np.abs(pdays_clean - 182.0)
        X["pdays_dist_365"] = np.abs(pdays_clean - 365.0)
        X["pdays_mod7"] = pdays_clean % 7.0
        X["pdays_per_prev"] = pdays_clean / (prev.astype(np.float64) + 1.0)
        X["pdays_bin"] = pdays_bin
        cat_cols.append("pdays_bin")

    if "G2_financial" in groups:
        X["bal_is_neg"] = (bal < 0).astype(np.int8)
        X["bal_is_zero"] = (bal == 0).astype(np.int8)
        X["signed_log_bal"] = np.sign(bal.astype(np.float64)) * np.log1p(np.abs(bal.astype(np.float64)))
        X["has_any_loan"] = ((housing == "yes") | (loan == "yes")).astype(np.int8)
        X["total_commitments"] = (
            (housing == "yes").astype(np.int8)
            + (loan == "yes").astype(np.int8)
            + (default == "yes").astype(np.int8)
        )
        X["housing_loan_default"] = housing + "__" + loan + "__" + default
        cat_cols.append("housing_loan_default")

    if "G3_demographics" in groups:
        X["age_is_young"] = (age <= 25).astype(np.int8)
        X["age_is_senior"] = (age >= senior_age_cutoff).astype(np.int8)
        X["age_bin"] = _compute_age_bin(age)
        cat_cols.append("age_bin")
        unk_cnt = np.zeros(len(raw_df), dtype=np.int8)
        for c in RAW_CAT_COLS:
            unk_cnt += (raw_df[c].astype(str) == "unknown").to_numpy(dtype=np.int8)
        X["unknown_count"] = unk_cnt
        X["balance_per_age"] = bal.astype(np.float64) / np.maximum(age.astype(np.float64), 1.0)

    if "G4_interactions" in groups:
        X["poutcome_housing"] = poutcome + "__" + housing
        X["poutcome_housing_loan"] = poutcome + "__" + housing + "__" + loan
        X["pdays_bin_poutcome"] = pdays_bin + "__" + poutcome
        X["job_marital"] = job + "__" + marital
        X["job_education"] = job + "__" + education
        X["job_housing"] = job + "__" + housing
        X["edu_housing"] = education + "__" + housing
        cat_cols.extend(
            [
                "poutcome_housing",
                "poutcome_housing_loan",
                "pdays_bin_poutcome",
                "job_marital",
                "job_education",
                "job_housing",
                "edu_housing",
            ]
        )

    if "G_poutcome_housing" in groups and "G4_interactions" not in groups:
        X["poutcome_housing"] = poutcome + "__" + housing
        cat_cols.append("poutcome_housing")

    if "G6b_num_as_cat" in groups:
        X["pdays_str"] = pdays.astype(str)
        X["age_str"] = age.astype(str)
        X["previous_str"] = prev.astype(str)
        cat_cols.extend(["pdays_str", "age_str", "previous_str"])

    return X, cat_cols


def _add_group_aggs(
    tr_raw: pd.DataFrame,
    va_raw: pd.DataFrame,
    te_raw: pd.DataFrame,
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
) -> None:
    """Covariate-only group statistics of balance, fit strictly on outer train fold."""
    tr_bal = tr_raw["balance"].to_numpy(dtype=np.float64)
    va_bal = va_raw["balance"].to_numpy(dtype=np.float64)
    te_bal = te_raw["balance"].to_numpy(dtype=np.float64)
    global_med = float(np.median(tr_bal))
    global_mean = float(np.mean(tr_bal))
    global_std = float(np.std(tr_bal)) + 1e-5
    global_sorted = np.sort(tr_bal)

    for g in GROUP_AGG_KEYS:
        tr_g = tr_raw[g].astype(str)
        va_g = va_raw[g].astype(str)
        te_g = te_raw[g].astype(str)

        stats = (
            pd.DataFrame({"g": tr_g.values, "bal": tr_bal})
            .groupby("g")["bal"]
            .agg(["median", "mean", "std"])
        )
        med_map = stats["median"].to_dict()
        mean_map = stats["mean"].to_dict()
        std_map = stats["std"].fillna(global_std).replace(0.0, global_std).to_dict()

        sorted_by_g = {
            k: np.sort(sub.to_numpy(dtype=np.float64))
            for k, sub in pd.Series(tr_bal).groupby(tr_g.values)
        }

        for split_g, split_bal, X_out in (
            (tr_g, tr_bal, X_tr),
            (va_g, va_bal, X_va),
            (te_g, te_bal, X_te),
        ):
            meds = split_g.map(med_map).fillna(global_med).to_numpy(dtype=np.float64)
            means = split_g.map(mean_map).fillna(global_mean).to_numpy(dtype=np.float64)
            stds = split_g.map(std_map).fillna(global_std).to_numpy(dtype=np.float64)

            X_out[f"bal_diff_med_by_{g}"] = split_bal - meds
            X_out[f"bal_zscore_by_{g}"] = (split_bal - means) / np.maximum(stds, 1e-5)

            pct = np.empty(len(split_bal), dtype=np.float64)
            g_arr = split_g.to_numpy()
            for cat_val in np.unique(g_arr):
                mask = g_arr == cat_val
                ref_sorted = sorted_by_g.get(cat_val, global_sorted)
                vals = split_bal[mask]
                lo = np.searchsorted(ref_sorted, vals, side="left")
                hi = np.searchsorted(ref_sorted, vals, side="right")
                pct[mask] = 0.5 * (lo + hi) / float(len(ref_sorted))
            X_out[f"bal_pctrank_by_{g}"] = pct


def _add_freq_encoding(
    tr_raw: pd.DataFrame,
    va_raw: pd.DataFrame,
    te_raw: pd.DataFrame,
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
) -> None:
    """Relative frequency encoding fit strictly on outer training fold."""
    n_tr = float(len(tr_raw))
    for col in FREQ_COLS:
        vc = tr_raw[col].value_counts() / n_tr
        freq_map = vc.to_dict()
        for raw_split, X_out in ((tr_raw, X_tr), (va_raw, X_va), (te_raw, X_te)):
            X_out[f"freq_{col}"] = raw_split[col].map(freq_map).fillna(0.0).astype(np.float64)


def _add_nested_target_encoding(
    tr_raw: pd.DataFrame,
    va_raw: pd.DataFrame,
    te_raw: pd.DataFrame,
    y_tr: np.ndarray,
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    smoothing: float = 20.0,
    inner_splits: int = 5,
    inner_seed: int = SEED,
) -> None:
    """
    Strictly nested out-of-fold smoothed Target Encoding:
    - Outer train fold rows receive inner K-fold OOF smoothed target encodings.
    - Outer val & test rows receive full outer train fold smoothed encodings.
    - Outer val labels are NEVER passed or accessed.
    """
    y_tr_arr = np.asarray(y_tr, dtype=np.float64)
    tr_keys = _compute_te_key_frame(tr_raw)
    va_keys = _compute_te_key_frame(va_raw)
    te_keys = _compute_te_key_frame(te_raw)

    inner_skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=inner_seed)
    inner_splits_list = list(inner_skf.split(tr_keys, y_tr_arr.astype(np.int64)))

    outer_prior = float(y_tr_arr.mean())

    for col in TE_COLS:
        feat_name = f"te_{col}"
        tr_vals = tr_keys[col]
        va_vals = va_keys[col]
        te_vals = te_keys[col]

        tr_encoded = np.empty(len(tr_raw), dtype=np.float64)
        for in_tr_idx, in_va_idx in inner_splits_list:
            y_in = y_tr_arr[in_tr_idx]
            prior_in = float(y_in.mean())
            df_in = pd.DataFrame({"k": tr_vals.iloc[in_tr_idx].values, "y": y_in})
            agg = df_in.groupby("k")["y"].agg(["sum", "count"])
            smooth_map = ((agg["sum"] + smoothing * prior_in) / (agg["count"] + smoothing)).to_dict()
            tr_encoded[in_va_idx] = (
                tr_vals.iloc[in_va_idx].map(smooth_map).fillna(prior_in).to_numpy(dtype=np.float64)
            )

        df_out = pd.DataFrame({"k": tr_vals.values, "y": y_tr_arr})
        agg_out = df_out.groupby("k")["y"].agg(["sum", "count"])
        outer_map = ((agg_out["sum"] + smoothing * outer_prior) / (agg_out["count"] + smoothing)).to_dict()

        X_tr[feat_name] = tr_encoded
        X_va[feat_name] = va_vals.map(outer_map).fillna(outer_prior).to_numpy(dtype=np.float64)
        X_te[feat_name] = te_vals.map(outer_map).fillna(outer_prior).to_numpy(dtype=np.float64)


def build_fold_features(
    tr_raw: pd.DataFrame,
    va_raw: pd.DataFrame,
    te_raw: pd.DataFrame,
    y_tr: np.ndarray,
    groups: list[str] | set[str],
    outer_fold: int = 0,
    cat_as_str: bool = False,
    te_smoothing: float = 20.0,
    senior_age_cutoff: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Build leak-free (X_tr, X_va, X_te) for one outer CV fold.
    All stateful transforms (group aggs, freq, nested TE, categorical vocab) fit strictly on tr_raw.
    """
    group_set = set(groups)
    unknown_groups = group_set - set(ALL_FEATURE_GROUPS)
    if unknown_groups:
        raise ValueError(f"Unknown feature groups: {unknown_groups}")

    X_tr, cat_cols = _add_stateless_groups(tr_raw, group_set, senior_age_cutoff=senior_age_cutoff)
    X_va, _ = _add_stateless_groups(va_raw, group_set, senior_age_cutoff=senior_age_cutoff)
    X_te, _ = _add_stateless_groups(te_raw, group_set, senior_age_cutoff=senior_age_cutoff)

    if "G5_group_aggs" in group_set:
        _add_group_aggs(tr_raw, va_raw, te_raw, X_tr, X_va, X_te)

    if "G6a_freq" in group_set:
        _add_freq_encoding(tr_raw, va_raw, te_raw, X_tr, X_va, X_te)

    if "G6c_nested_te" in group_set:
        _add_nested_target_encoding(
            tr_raw,
            va_raw,
            te_raw,
            y_tr=y_tr,
            X_tr=X_tr,
            X_va=X_va,
            X_te=X_te,
            smoothing=te_smoothing,
            inner_splits=5,
            inner_seed=SEED + 100 * outer_fold,
        )

    # Deduplicate cat_cols preserving order
    cat_cols = list(dict.fromkeys(cat_cols))

    if cat_as_str:
        for c in cat_cols:
            X_tr[c] = X_tr[c].astype(str)
            X_va[c] = X_va[c].astype(str)
            X_te[c] = X_te[c].astype(str)
    else:
        for c in cat_cols:
            tr_str = X_tr[c].astype(str)
            cats = sorted(tr_str.unique().tolist())
            dtype = pd.CategoricalDtype(categories=cats)
            X_tr[c] = tr_str.astype(dtype)
            X_va[c] = X_va[c].astype(str).astype(dtype)
            X_te[c] = X_te[c].astype(str).astype(dtype)

    assert ID_COL not in X_tr.columns and TARGET_COL not in X_tr.columns
    assert list(X_tr.columns) == list(X_va.columns) == list(X_te.columns)
    return X_tr, X_va, X_te, cat_cols


def _self_test_leakage() -> None:
    from utils import load_data

    train, test = load_data()
    tr_sub = train.iloc[:2000].reset_index(drop=True)
    va_sub = train.iloc[2000:2500].reset_index(drop=True)
    te_sub = test.iloc[:500].reset_index(drop=True)
    y_tr = tr_sub[TARGET_COL].values

    X_tr1, X_va1, X_te1, cats1 = build_fold_features(
        tr_sub, va_sub, te_sub, y_tr, ALL_FEATURE_GROUPS, outer_fold=0
    )

    # Mutate validation labels completely and verify outputs are bit-identical
    va_mut = va_sub.copy()
    va_mut[TARGET_COL] = 1 - va_mut[TARGET_COL]
    X_tr2, X_va2, X_te2, _ = build_fold_features(
        tr_sub, va_mut, te_sub, y_tr, ALL_FEATURE_GROUPS, outer_fold=0
    )

    pd.testing.assert_frame_equal(X_tr1, X_tr2)
    pd.testing.assert_frame_equal(X_va1, X_va2)
    pd.testing.assert_frame_equal(X_te1, X_te2)

    for col in [f"te_{c}" for c in TE_COLS]:
        for df_chk in (X_tr1, X_va1, X_te1):
            vals = df_chk[col].to_numpy()
            assert np.all(np.isfinite(vals)) and vals.min() > 0.0 and vals.max() < 1.0

    print(
        f"feature_engineering.py leakage self-test PASSED: "
        f"{X_tr1.shape[1]} features ({len(cats1)} categoricals), zero target leakage."
    )


if __name__ == "__main__":
    _self_test_leakage()
