import json
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OOF_DIR = MODELS_DIR / "oof"
TEST_PRED_DIR = MODELS_DIR / "test"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

ID_COL = "id"
TARGET_COL = "y"
RAW_NUM_COLS = ["age", "balance", "pdays", "previous"]
RAW_CAT_COLS = ["job", "marital", "education", "default", "housing", "loan", "poutcome"]
RAW_FEATURES = RAW_NUM_COLS + RAW_CAT_COLS

VALIDATION_COLUMNS = [
    "run_name",
    "phase",
    "model_family",
    "feature_set",
    "n_features",
    "log_loss",
    "roc_auc",
    "pr_auc",
    "f1_at_05",
    "oof_f1_global",
    "nested_oof_f1",
    "nested_f1_std",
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


def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dirs() -> None:
    for d in (MODELS_DIR, OOF_DIR, TEST_PRED_DIR, OUTPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def detect_environment() -> dict:
    import importlib.util
    import platform
    import subprocess

    pkgs = [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "lightgbm",
        "xgboost",
        "catboost",
        "optuna",
        "torch",
    ]
    versions = {}
    for p in pkgs:
        if importlib.util.find_spec(p) is not None:
            mod = __import__(p)
            versions[p] = getattr(mod, "__version__", "installed")
        else:
            versions[p] = None

    has_gpu = False
    gpu_name = None
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            has_gpu = True
            gpu_name = res.stdout.strip().splitlines()[0]
    except Exception:
        pass

    return {
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "has_gpu": has_gpu,
        "gpu_name": gpu_name,
        "packages": versions,
    }


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    if not train_path.exists() or not test_path.exists():
        zip_path = PROJECT_ROOT / "data.zip"
        if zip_path.exists():
            import zipfile
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(PROJECT_ROOT)
        else:
            raise FileNotFoundError("Neither data/*.csv nor data.zip found.")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    expected_train_cols = [ID_COL] + RAW_FEATURES + [TARGET_COL]
    expected_test_cols = [ID_COL] + RAW_FEATURES
    assert set(expected_train_cols).issubset(set(train.columns)), (
        f"Missing columns in train: {set(expected_train_cols) - set(train.columns)}"
    )
    assert set(expected_test_cols).issubset(set(test.columns)), (
        f"Missing columns in test: {set(expected_test_cols) - set(test.columns)}"
    )
    return train, test


def save_predictions(run_name: str, oof_preds: np.ndarray, test_preds: np.ndarray) -> None:
    ensure_dirs()
    oof_arr = np.asarray(oof_preds, dtype=np.float64)
    test_arr = np.asarray(test_preds, dtype=np.float64)
    assert np.all(np.isfinite(oof_arr)), f"Non-finite OOF predictions in {run_name}"
    assert np.all(np.isfinite(test_arr)), f"Non-finite test predictions in {run_name}"
    np.save(OOF_DIR / f"{run_name}.npy", oof_arr)
    np.save(TEST_PRED_DIR / f"{run_name}.npy", test_arr)


def load_folds() -> np.ndarray:
    folds_path = MODELS_DIR / "folds.npy"
    if not folds_path.exists():
        raise FileNotFoundError(f"Locked folds file not found at {folds_path}. Run Phase 1 first.")
    return np.load(folds_path)


def log_validation_result(row: dict, path: Path = OUTPUTS_DIR / "validation_results.csv") -> pd.DataFrame:
    ensure_dirs()
    clean_row = {col: row.get(col, np.nan) for col in VALIDATION_COLUMNS}
    if path.exists():
        df = pd.read_csv(path)
        for col in VALIDATION_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        df = df[VALIDATION_COLUMNS]
        mask = df["run_name"] == clean_row["run_name"]
        if mask.any():
            idx = df.index[mask][0]
            for col in VALIDATION_COLUMNS:
                df.at[idx, col] = clean_row[col]
        else:
            df = pd.concat([df, pd.DataFrame([clean_row])], ignore_index=True)
    else:
        df = pd.DataFrame([clean_row], columns=VALIDATION_COLUMNS)
    df.to_csv(path, index=False)
    return df


def save_json(data: dict, path: Path) -> None:
    ensure_dirs()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def save_and_verify_submission(
    test_ids: np.ndarray,
    test_probs: np.ndarray,
    threshold: float,
    path: Path = OUTPUTS_DIR / "submission.csv",
    reference_test_path: Path = DATA_DIR / "test.csv",
    oof_pos_rate: float | None = None,
) -> dict:
    ensure_dirs()
    probs = np.asarray(test_probs, dtype=np.float64)
    assert np.all(np.isfinite(probs)), "Test probabilities contain NaN/Inf."

    preds = (probs >= float(threshold)).astype(np.int64)
    sub = pd.DataFrame({ID_COL: np.asarray(test_ids, dtype=np.int64), TARGET_COL: preds})
    sub.to_csv(path, index=False)

    # Programmatic verification from disk
    assert path.exists() and path.stat().st_size > 0, f"Submission missing or empty at {path}"
    check = pd.read_csv(path)
    ref_test = pd.read_csv(reference_test_path, usecols=[ID_COL])

    assert list(check.columns) == [ID_COL, TARGET_COL], f"Wrong header: {list(check.columns)}"
    assert len(check) == 20000 and len(check) == len(ref_test), f"Wrong row count: {len(check)}"
    assert check.isna().sum().sum() == 0, "Submission contains NaNs!"
    assert check[ID_COL].nunique() == len(check), "Submission contains duplicate IDs!"
    assert np.array_equal(check[ID_COL].values, ref_test[ID_COL].values), (
        "Submission IDs do not match data/test.csv order 1-to-1!"
    )
    assert np.issubdtype(check[TARGET_COL].dtype, np.integer), (
        f"Target column dtype is not integer: {check[TARGET_COL].dtype}"
    )
    unique_vals = set(check[TARGET_COL].unique().tolist())
    assert unique_vals.issubset({0, 1}), f"Invalid target values found: {unique_vals}"

    n_pos = int((check[TARGET_COL] == 1).sum())
    n_neg = int((check[TARGET_COL] == 0).sum())
    pos_rate = n_pos / len(check)

    print("\n=== SUBMISSION VERIFICATION PASSED ===")
    print(f"Path: {path}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Counts -> 0: {n_neg:,} | 1: {n_pos:,} | Test pos rate: {pos_rate:.4%}", end="")
    if oof_pos_rate is not None:
        print(f" (OOF opt pos rate: {oof_pos_rate:.4%}, Train base rate: 11.6160%)")
    else:
        print(" (Train base rate: 11.6160%)")
    print("First 5 rows:")
    print(check.head(5).to_string(index=False))
    print("Last 5 rows:")
    print(check.tail(5).to_string(index=False))

    return {
        "path": str(path),
        "threshold": float(threshold),
        "n_rows": int(len(check)),
        "n_neg": n_neg,
        "n_pos": n_pos,
        "test_pos_rate": float(pos_rate),
    }
