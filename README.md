# Bank Marketing Term Deposit Prediction

End-to-end, leak-free tabular ML pipeline predicting binary term-deposit subscription (`y ∈ {0, 1}`, base rate `11.616%`) on `50,000` training and `20,000` test customers. Models are trained and blended strictly on **Binary Log-Loss** across locked 5-fold Stratified CV, with **Class-1 F1** optimized via strictly nested out-of-fold threshold selection.

## Results Summary

| Stage / Model | Log-Loss ↓ | Brier ↓ | ROC-AUC ↑ | PR-AUC ↑ | Nested CV F1 (± std) ↑ | Threshold (`t`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 1 Baseline (`baseline_raw`, LightGBM, 11 raw feats) | `0.313669` | `0.089475` | `0.726147` | `0.346678` | `0.382206 ± 0.0155` | `0.1810` |
| Phase 2 Feature Selection (`p2_fwd_02_add_G5_group_aggs`, 28 feats) | `0.313345` | `0.089418` | `0.728013` | `0.346549` | `0.385836 ± 0.0160` | `0.1960` |
| Phase 3 Best Neural Model (`p3_pytorch_resnet`, 51 feats) | `0.313756` | `0.089470` | `0.727269` | `0.348509` | `0.388313 ± 0.0141` | `0.1930` |
| Phase 4 Best Single 5-Fold (`p4_tuned_lgb_et`, Optuna HPO) | `0.312586` | `0.089170` | `0.729439` | `0.350076` | `0.390878 ± 0.0118` | `0.2110` |
| Phase 5 Best Single 10f×3s (`p5_10f3s_lgb_et` / `p5_10f3s_lgb`) | `0.312397` | `0.089111` | `0.730023` | `0.353010` | `0.392944 ± 0.0119` | `0.1967` |
| **Final Ensemble (`ens_equal_diverse`, 6 families, cal=`none`, `t_pi`)** | **`0.312161`** | **`0.089061`** | **`0.730779`** | **`0.351797`** | **`0.392739 ± 0.0154`** | **`0.1968`** |

- **Ensemble Architecture:** Equal-weight (`1/6` each) blend of 6 diverse family champions — `p5_10f3s_lgb_et` (LightGBM Extra-Trees), `p5_10f3s_lgb` (LightGBM), `p5_10f3s_xgb` (XGBoost), `p4_tuned_catboost` (CatBoost + `G6b_num_as_cat`), `p3_pytorch_resnet` (PyTorch Tabular ResNet + `G6c_nested_te`), and `p3_hgb_core` (HistGradientBoosting).
- **Calibration & Threshold Stability:** Raw ensemble probabilities are already calibrated (`mean(oof_prob) = 0.11526` vs base rate `0.11616`, ECE `0.00354`). Locked `t_final = 0.1968` (`t_pi = F1*/2`, lowest fold threshold std `±0.00180`) sits centrally within the 1,000-sample bootstrap `±0.001` F1 plateau `[0.1910, 0.2040]`.
- **Full-100% 5-Seed Refit & Verified Submission:** All 6 members refitted on 100% of `train.csv` (5 seeds, zero early stopping) showed `+0.010 pp` drift vs K-fold (`r = 0.999565`), producing `outputs/submission.csv` with `20,000` verified predictions (`0`: `17,720`, `1`: `2,280`, positive rate `11.40%`).

---

## Diagnostic Visualizations

### Model & Ensemble Comparison
![Model Comparison](outputs/model_comparison.png)

### Threshold Optimization & Bootstrap Plateau
![Threshold Analysis](outputs/threshold_analysis.png)

### Out-of-Fold Precision-Recall Curves
![Precision-Recall Curve](outputs/pr_curve.png)

### Top 25 Feature Importances (Strongest GBDT: `p5_10f3s_lgb_et`)
![Feature Importance](outputs/feature_importance.png)

### Model Diversity Audit (OOF Spearman & Pearson Correlations)
![OOF Correlation Heatmap](outputs/oof_correlation_heatmap.png)

*(See also the OOF confusion matrix at `t_final = 0.1968` in [outputs/confusion_matrix.png](outputs/confusion_matrix.png) and full 61-run CV log in [outputs/validation_results.csv](outputs/validation_results.csv).)*

---

## Project Structure

```text
.
├── main.py                        # Production CLI (`train` & `predict` modes for 6-family ensemble)
├── src/
│   ├── utils.py                   # Seeding, I/O, logging, submission verification
│   ├── evaluate.py                # Vectorized exact F1 curve, nested CV & multinomial bootstrap
│   ├── feature_engineering.py     # Leak-free fold-safe feature pipeline (G1–G6c + interactions)
│   ├── phase1_audit_baseline.py   # Data audit, adversarial validation, locked folds & raw baseline
│   ├── phase2_feature_ablation.py # Solo, forward, LOGO & synergy feature group ablations
│   ├── phase3_models.py           # Diverse model families & family-specific feature ablations
│   ├── phase3_nn.py               # PyTorch Tabular ResNet with entity embeddings
│   ├── phase4_optuna_hpo.py       # Optuna HPO for LightGBM, LightGBM-ET, XGBoost & CatBoost
│   ├── phase5_ensemble.py         # 10f×3s upgrade, diversity audit, nested CV ensembling & calibration
│   ├── phase6_refit_threshold.py  # 3-rule nested threshold tuning, 100% 5-seed refit & drift audit
│   └── phase7_report_plots.py     # Strict submission verification, diagnostic plots & packaging
├── outputs/
│   ├── submission.csv             # Strictly verified final predictions (id,y)
│   ├── validation_results.csv     # Complete CV log across Phases 1–7
│   └── *.png / *.json / *.csv     # Diagnostic plots, correlation matrices & phase summaries
├── requirements.txt
└── README.md
```

*(Note: raw datasets under `data/` and saved model artifacts under `models/` — including `models/saved_ensemble/` — are excluded via `.gitignore`.)*

---

## Quick Start (`main.py` Train & Predict CLI)

Place `train.csv` and `test.csv` inside `data/` and install dependencies:

```bash
pip install -r requirements.txt

# 1. Train the winning 6-model ensemble (5 seeds on 100% of data/train.csv),
#    save fitted models + preprocessors to models/saved_ensemble/, and write outputs/submission.csv:
python main.py train

# 2. Generate predictions from saved artifacts without retraining (locked threshold t_final = 0.1968):
python main.py predict --input data/test.csv --output outputs/submission.csv
```

---

## Full Research Pipeline Reproduction (Phases 1–7)

To reproduce every ablation, hyperparameter search, nested CV check, and diagnostic plot from scratch:

```bash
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
