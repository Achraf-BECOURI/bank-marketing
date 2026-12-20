# Bank Marketing Term Deposit Prediction

![Python 3.12.4](https://img.shields.io/badge/Python-3.12.4-3776AB?logo=python&logoColor=white)
![Ensemble](https://img.shields.io/badge/Ensemble-6_Families_%C3%97_5_Seeds-27AE60)
![Nested CV F1](https://img.shields.io/badge/Nested_CV_F1-0.3927-C0392B)
![CV Log--Loss](https://img.shields.io/badge/CV_Log--Loss-0.312161-2980B9)
![CPU Inference](https://img.shields.io/badge/CPU_Inference-10.1s_(20k_rows)-8E44AD)

End-to-end, leak-free tabular machine learning system predicting binary term-deposit subscription (`y ∈ {0, 1}`, positive base rate `11.616%`) across `50,000` training and `20,000` test customers. Probability estimation and ensembling optimize **Binary Log-Loss** strictly on locked stratified folds, while **Class-1 F1** hard decisions are locked via nested out-of-fold threshold selection.

## Overview & Key Highlights

- **Consistent End-to-End CV Gains:** Improved locked 5-fold Binary Log-Loss from `0.313669` (`baseline_raw`) to **`0.312161`** (`-0.001508`), ROC-AUC from `0.726147` to **`0.730779`** (`+0.004632`), PR-AUC from `0.346678` to **`0.351797`** (`+0.005119`), and Brier score from `0.089475` to **`0.089061`**.
- **Principled Imbalanced F1 Thresholding:** Replaced the naive `0.50` cutoff (`F1 = 0.2333`) with nested CV threshold optimization (`Nested F1 = 0.3927`, `+0.1594` over `0.50` and `+0.0105` over baseline nested F1); using the calibrated plug-in rule `t_pi = F1* / 2` ([Lipton et al., 2014](https://arxiv.org/abs/1402.1892)) cut per-fold threshold standard deviation nearly in half (`±0.00329` → **`±0.00180`**) at `t_final = 0.1968`.
- **True Multi-Architecture & Feature-Subspace Diversity:** Combined **5 distinct gradient-boosted tree paradigms** (LightGBM, LightGBM Extra-Trees, XGBoost `hist`, CatBoost ordered CTR, scikit-learn `HistGradientBoosting`) with a **PyTorch Tabular ResNet** using entity embeddings and internal out-of-fold smoothed target encoding (`Spearman 0.890–0.945` vs tree families).
- **Zero-Drift 100% 5-Seed Refit & Fast Standalone CLI:** Refitting all 6 families × 5 seeds (`30` models) on 100% of `train.csv` without early stopping aligned tightly with K-fold test predictions (`Pearson r = 0.999565`, `+0.010 pp` positive-rate shift) and runs standalone CPU inference on `20,000` rows in **`10.1s`** via `main.py`.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Data (train 50k, test 20k)"] --> B["Phase 1: Data Audit, AdvVal (AUC 0.494) & Locked 5-Fold CV"]
    B --> C["Phase 2-3: Leak-Free Family-Specific Feature Pipelines (28 to 51 feats)"]
    C --> D1["LightGBM-ET (10f x 3s, 43f)"]
    C --> D2["LightGBM (10f x 3s, 43f)"]
    C --> D3["XGBoost Hist (10f x 3s, 43f)"]
    C --> D4["CatBoost CTR (5f HPO, 46f)"]
    C --> D5["PyTorch Tabular ResNet (51f)"]
    C --> D6["HistGradientBoosting (28f)"]
    D1 & D2 & D3 & D4 & D5 & D6 --> E["Phase 5: Equal-Weight Blend (1/6 each) + Calibration Audit (none kept)"]
    E --> F["Phase 6A: Nested Threshold Lock (t_pi = 0.1968 on [0.191, 0.204] plateau)"]
    F --> G["Phase 6B / main.py: 100% 5-Seed Refit (30 models) -> outputs/submission.csv"]
```

---

## Results Summary

All metrics below are verified on the identical locked 5-fold `StratifiedKFold` split (`models/folds.npy`, `seed=42`) from `outputs/validation_results.csv`:

| Stage / Run Name | Model Family | Feats | Log-Loss ↓ | Brier ↓ | ROC-AUC ↑ | PR-AUC ↑ | F1 @ 0.50 | Nested CV F1 (± std) ↑ | Locked `t` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 1: `baseline_raw` | LightGBM (raw) | 11 | `0.313669` | `0.089475` | `0.726147` | `0.346678` | `0.233902` | `0.382206 ± 0.0155` | `0.1810` |
| Phase 2: `p2_fwd_02_add_G5_group_aggs` | LightGBM (`+G3+G5`) | 28 | `0.313345` | `0.089418` | `0.728013` | `0.346549` | `0.234234` | `0.385836 ± 0.0160` | `0.1960` |
| Phase 3: `p3_pytorch_resnet` | PyTorch Tabular ResNet | 51 | `0.313756` | `0.089470` | `0.727269` | `0.348509` | `0.239608` | `0.388313 ± 0.0141` | `0.1930` |
| Phase 4: `p4_tuned_lgb_et` | LightGBM-ET (Optuna 5f) | 43 | `0.312586` | `0.089170` | `0.729439` | `0.350076` | `0.233188` | `0.390878 ± 0.0118` | `0.2110` |
| Phase 5: `p5_10f3s_lgb_et` | LightGBM-ET (10f × 3s) | 43 | `0.312397` | `0.089111` | `0.730023` | `0.351894` | `0.231835` | `0.390941 ± 0.0125` | `0.1950` |
| Phase 5: `p5_10f3s_lgb` | LightGBM (10f × 3s) | 43 | `0.312398` | `0.089107` | `0.729891` | `0.353010` | `0.233272` | `0.392944 ± 0.0119` | `0.2010` |
| **Final: `final_selected_ensemble`** | **`ens_equal_diverse` (`t_pi`)** | **6 models** | **`0.312161`** | **`0.089061`** | **`0.730779`** | **`0.351797`** | **`0.233333`** | **`0.392739 ± 0.0154`** | **`0.1968`** |

---

## Ensemble Architecture & Feature Strategy

Each winning architecture uses only the feature groups validated for its inductive bias during Phases 2–3, blended with equal `1/6` probability weights and refitted across 5 seeds (`42, 1042, 2042, 3042, 4042`) on all `50,000` training rows:

| Member (`1/6` Weight Each) | Family | Kept Feature Groups | Feats | 100% Refit Budget (5 Seeds) | Diversity Role & OOF Spearman vs `lgb_et` |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `p5_10f3s_lgb_et` | LightGBM-ET | `raw_11 + G3 + G5 + G1` | 43 | `n_estimators = 275` (CV `250.0`) | Best single CV Log-Loss (`0.312397`); randomized split thresholds (`extra_trees=True`, `reg_lambda=24.57`) — ref `1.0000` |
| `p5_10f3s_lgb` | LightGBM | `raw_11 + G3 + G5 + G1` | 43 | `n_estimators = 288` (CV `261.4`) | Best single PR-AUC (`0.353010`); shallow leaf-wise trees (`num_leaves=13`, `cat_smooth=47.96`) — `r_s = 0.9849` |
| `p5_10f3s_xgb` | XGBoost (`hist`) | `raw_11 + G3 + G5 + G1` | 43 | `n_estimators = 301` (CV `273.5`) | Depth-wise histogram splitting (`max_depth=4`, `gamma=0.884`, native cat partitioning) — `r_s = 0.9882` |
| `p4_tuned_catboost` | CatBoost | `raw_11 + G3 + G5 + G6b + G1` | 46 | `iterations = 395` (CV `359.0`) | Symmetric oblivious trees (`depth=6`) + ordered CTR statistics on `G6b_num_as_cat` (`pdays_str`, `age_str`, `previous_str`) — `r_s = 0.9586` |
| `p3_pytorch_resnet` | PyTorch ResNet | `raw_11 + G3 + G5 + G1 + G6c + poutcome_housing` | 51 | `epochs = 9` (CV `9.0`, `T_max=35`) | Non-tree neural inductive bias: 2 residual blocks (`hidden_dim=192`), entity embeddings, quantile-normal scaling & internal 5-fold OOF TE — `r_s = 0.9451` |
| `p3_hgb_core` | HistGB (`sklearn`) | `raw_11 + G3 + G5` | 28 | `max_iter = 155` (CV `141.0`) | Compact 28-feature core subspace (no `G1` recency waves) providing low-correlation regularization — `r_s = 0.9312` (`0.8901` vs ResNet) |

**Feature Group Key:**
- `G1_recency_waves` (15 feats): `has_pos_poutcome`, `was_previously_contacted`, `pdays_clean`, `pdays_bin`, campaign wave indicators (`90d`, `180d`, `365d`), distances (`|pdays - 92|`, `182`, `365`), `pdays_mod7`, `log1p_previous`.
- `G3_demographics` (5 feats): non-linear age boundary indicators (`age <= 25`, `age >= 60`), `age_bin`, `unknown_count`, `balance_per_age`.
- `G5_group_aggs` (12 feats): fold-safe covariate balance median diffs, z-scores, and empirical percentile ranks grouped by `job`, `education`, `marital`, and `poutcome`.
- `G6b_num_as_cat` (3 feats): exact string-cast `pdays_str`, `age_str`, `previous_str` (kept exclusively for CatBoost CTRs).
- `G6c_nested_te` (7 feats) & `G_poutcome_housing` (1 feat): nested out-of-fold smoothed (`m = 20`) target encodings and explicit `poutcome × housing` interaction (kept for PyTorch ResNet).

---

## Calibration, Thresholding & Drift Verification

- **Post-Ensemble Calibration Audit (`none` Kept):** Nested 5-fold comparison of `none` (`LL = 0.312161`, `Brier = 0.089061`), Platt scaling (`0.312167`, `0.089059`), temperature scaling (`0.312171`, `0.089062`), and isotonic regression (`0.312984`, `0.089161`) confirmed that raw ensemble probabilities are already tightly calibrated (`mean(oof_prob) = 0.115260` vs `0.116160` base rate, diff `-0.000900`, 15-bin `ECE = 0.003544`).
- **Nested 3-Rule Threshold Selection & Bootstrap Plateau:**
  - `t_cv` (empirical argmax): Nested F1 `0.392512 ± 0.014746`, fold threshold `0.1946 ± 0.00329`, full-OOF lock `0.1940`.
  - **`t_pi` (`F1* / 2` plug-in, SELECTED):** Nested F1 **`0.392739 ± 0.015368`** (Precision `0.39625`, Recall `0.38929`, Accuracy `0.86016`), lowest fold threshold variance **`0.1969 ± 0.00180`**, full-OOF lock **`t_final = 0.1968`**.
  - `t_avg` (`0.5 * (t_cv + t_pi)`): Nested F1 `0.392900 ± 0.014790`, fold threshold `0.1957 ± 0.00226`, full-OOF lock `0.1954`.
  - **1,000-Sample Multinomial Bootstrap:** Verified a wide, flat `±0.001` F1 plateau spanning **`[0.1910, 0.2040]`** (width `0.0130`, bootstrap argmax mean `0.1972`), with `t_final = 0.1968` centered inside the plateau.
- **Full-100% 5-Seed Refit vs K-Fold Drift Audit (`PASS`):**
  - Full-100% refit (`ensemble_full100`, mean `0.115973`) matched K-fold test average (`ensemble_kfold`, mean `0.115613`) with **`Pearson r = 0.999565`** and **`MAD = 0.002224`**.
  - At `t_final = 0.1968`, `ensemble_full100` predicts **`2,280 / 20,000` positives (`11.400%`, `17,720` negatives)** vs `2,278` (`11.390%`) for K-fold test (`+0.010 pp` shift) and `5,705 / 50,000` (`11.410%`) on OOF (`-0.010 pp` shift — 100× tighter than the `±1.0 pp` safety gate).

---

## Diagnostic Visualizations

### Model & Ensemble Progression Across Locked 5-Fold CV
![Model Comparison](outputs/model_comparison.png)

### Nested Threshold Optimization & 1,000-Sample Bootstrap Plateau
![Threshold Analysis](outputs/threshold_analysis.png)

<details>
<summary><b>More Diagnostic Plots (Precision-Recall Curves, Feature Importance, OOF Correlation Heatmap & Confusion Matrix)</b></summary>

#### Out-of-Fold Precision-Recall Curves & Iso-F1 Contours
![Precision-Recall Curve](outputs/pr_curve.png)

#### Top 25 Features by Gain Importance (`p5_10f3s_lgb_et`, 5-Seed Full-100% Refit)
![Feature Importance](outputs/feature_importance.png)

#### Model Diversity Audit (OOF Spearman & Pearson Correlations)
![OOF Correlation Heatmap](outputs/oof_correlation_heatmap.png)

#### Out-of-Fold Confusion Matrix at Locked `t_final = 0.1968`
![Confusion Matrix](outputs/confusion_matrix.png)

</details>

---

## Quick Start (`main.py` CLI)

Place `train.csv` and `test.csv` inside `data/`, install pinned dependencies, and run either `train` or standalone `predict`:

```bash
pip install -r requirements.txt

# 1. Train all 6 champion families x 5 seeds (30 models) on 100% of data/train.csv,
#    serialize fitted models + stateful preprocessors to models/saved_ensemble/,
#    and write verified predictions to outputs/submission.csv:
python -u main.py train

# 2. Standalone inference from models/saved_ensemble/ (~10.1s on CPU, no retraining,
#    applies locked threshold t_final = 0.1968):
python -u main.py predict --input data/test.csv --output outputs/submission.csv
```

*(Optional CLI flags: `main.py train` accepts `--train`, `--test`, `--model-dir`, `--output`; `main.py predict` accepts `--input`, `--output`, `--model-dir`, `--threshold`.)*

<details>
<summary><b>Full Research Pipeline Reproduction (Phases 1–7)</b></summary>

To reproduce every EDA check, feature group ablation, model family benchmark, Optuna study, 10-fold × 3-seed upgrade, nested ensemble audit, and diagnostic plot from scratch:

```bash
# Phase 1: Data audit, adversarial validation (ROC-AUC 0.4939), fold locking & raw baseline
python -u src/phase1_audit_baseline.py

# Phase 2: Solo, greedy forward, leave-one-group-out & synergy feature ablations
python -u src/phase2_feature_ablation.py

# Phase 3: Diverse model families + PyTorch Tabular ResNet
python -u src/phase3_models.py
python -u src/phase3_nn.py

# Phase 4: Optuna hyperparameter optimization (LightGBM, LightGBM-ET, XGBoost, CatBoost)
python -u src/phase4_optuna_hpo.py

# Phase 5: 10-fold x 3-seed top-3 upgrade, diversity audit, nested CV ensembling & calibration
python -u src/phase5_ensemble.py --upgrade-10fold

# Phase 6: 3-rule nested threshold tuning, safe 100% 5-seed refit & drift audit
python -u src/phase6_refit_threshold.py

# Phase 7: Strict submission verification, CV log update & diagnostic plots
python -u src/phase7_report_plots.py
```

</details>

---

## Project Structure

```text
.
├── main.py                        # Standalone production CLI (`train` & `predict` modes)
├── src/
│   ├── utils.py                   # Seeding, I/O, CV logging & submission verification
│   ├── evaluate.py                # Exact vectorized F1 sweep, nested CV & multinomial bootstrap
│   ├── feature_engineering.py     # Leak-free fold-safe feature pipeline (G1–G6c + interactions)
│   ├── phase1_audit_baseline.py   # Data audit, adversarial validation, locked folds & baseline
│   ├── phase2_feature_ablation.py # Solo, forward, LOGO & synergy feature group ablations
│   ├── phase3_models.py           # Diverse tree/linear model families & family-specific ablations
│   ├── phase3_nn.py               # PyTorch Tabular ResNet with entity embeddings
│   ├── phase4_optuna_hpo.py       # Optuna TPE studies + controlled class-weight experiment
│   ├── phase5_ensemble.py         # 10f×3s upgrade, correlation audit, nested blending & calibration
│   ├── phase6_refit_threshold.py  # 3-rule nested thresholding, 100% 5-seed refit & drift audit
│   └── phase7_report_plots.py     # Submission assertions, 6 diagnostic plots & packaging
├── outputs/
│   ├── submission.csv             # Verified final predictions (`id,y`, 20,000 rows)
│   ├── validation_results.csv     # Complete 61-run CV metric table across Phases 1–7
│   ├── *.png                      # 6 diagnostic visualizations (150 DPI)
│   └── *.json / *.csv             # Phase summaries, correlation matrices & threshold curves
├── requirements.txt               # Pinned package versions (Python 3.12.4)
└── README.md
```

*(Raw data under `data/` and binary artifacts under `models/` — including `models/folds.npy`, `models/oof/`, `models/test/`, and `models/saved_ensemble/` — are excluded via `.gitignore`.)*

---

## Design Tradeoffs, Limitations & Next Steps

- **Equal Weighting vs. Simplex Optimization Variance:** Across the 6 deduplicated family champions, equal `1/6` probability weighting achieved slightly better nested CV Log-Loss (`0.312161`) and ROC-AUC (`0.730779`) than unconstrained probability SLSQP (`0.312199`), logit SLSQP (`0.312197`), and L2 meta-stacking (`0.312186`). When base models are well-calibrated and within `~0.0018` Log-Loss of each other, per-fold simplex optimization incurs `±0.03–0.06` weight estimation noise that slightly outweighs unequal weighting on held-out folds.
- **Controlled Negative Experiments (Rejected via CV):**
  - *Class weighting (`scale_pos_weight = 2.0`, `p4_lgb_et_scale_pos_w2`):* Shifted mean OOF probability to `0.16595` (`+0.04979` bias), degraded Log-Loss from `0.312586` to `0.331749`, and lowered nested F1 from `0.390878` to `0.379172` — confirming that decoupling calibrated probability estimation from post-hoc F1 thresholding is strictly superior.
  - *High-cardinality numeric-as-categorical on split trees (`G6b_num_as_cat`):* Degraded LightGBM Log-Loss by `+0.002085` due to greedy categorical partition overfitting, while improving CatBoost (`-0.000184` LL) via ordered CTR target statistics.
- **Limitations & Next Steps:**
  - Exact feature-duplicate groups exist in the synthetic data (`1,749` duplicate covariate groups in `train.csv` with `16.98%` label conflict, and `8.86%` exact covariate overlap in `test.csv`), bounding achievable Bayes Log-Loss and F1 (`~0.39–0.40` without leaked call `duration`).
  - Promising next extensions include 10-fold × 3-seed upgrades for CatBoost and PyTorch Tabular ResNet, testing RealMLP / TabM neural architectures for stronger non-tree diversity, and L2-shrunk (Dirichlet-prior) simplex blending between uniform `1/6` and unconstrained SLSQP.
