# Iteration 2.1 Model Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve validation F1 while maintaining recall >= 0.75 for churn screening.

**Architecture:** Keep the existing Telco cleaning, feature, and evaluation pipeline. Add a small, deterministic tuning layer that compares Logistic Regression and XGBoost hyperparameter candidates on the validation split, selects by recall-constrained F1, then reports final test metrics once.

**Tech Stack:** Python, pandas, scikit-learn, XGBoost, matplotlib, seaborn, SHAP, unittest.

---

### Task 1: Add Feature Engineering Support

**Files:**
- Modify: `src/churn_prediction/features.py`
- Test: `tests/test_features.py`

- [ ] Add `add_engineered_features(df)` that returns a copy with:
  - `tenure_group`: `new`, `established`, `loyal`
  - `charges_per_tenure`: `total_charges / tenure`, using `monthly_charges` when tenure is 0
  - `has_long_term_contract`: 1 for `One year` or `Two year`, otherwise 0
- [ ] Update feature lists so engineered features are included in model preprocessing.
- [ ] Add tests for engineered feature values and model feature inclusion.
- [ ] Run `PYTHONPATH=src python3 -m unittest tests.test_features -v`.

### Task 2: Add Recall-Constrained Tuning Utilities

**Files:**
- Modify: `src/churn_prediction/modeling.py`
- Test: `tests/test_modeling.py`

- [ ] Add deterministic hyperparameter grids for Logistic Regression and XGBoost.
- [ ] Add `build_tuned_candidate_models(random_state=42)` returning named candidate pipelines.
- [ ] Add `select_best_candidate(results, recall_floor=0.75)` that chooses highest validation F1 among candidates that meet recall floor.
- [ ] Add tests confirming tuned candidates exist and selection follows recall-constrained F1.
- [ ] Run `PYTHONPATH=src python3 -m unittest tests.test_modeling -v`.

### Task 3: Update Iteration 2 Output Workflow

**Files:**
- Modify: `scripts/generate_iteration2_outputs.py`
- Modify generated outputs:
  - `reports/modeling_summary.md`
  - `reports/model_comparison.csv`
  - `reports/threshold_analysis.csv`
  - `reports/tuning_results.csv`
  - `reports/figures/model_comparison.png`
  - `reports/figures/tuning_recall_f1.png`
  - `reports/figures/confusion_matrix.png`
  - `reports/figures/precision_recall_curve.png`
  - `reports/figures/contract_actual_vs_predicted.png`
  - `reports/figures/shap_summary.png`

- [ ] Use engineered features before splitting features and target.
- [ ] Train the tuned candidate set instead of only default models.
- [ ] Save full candidate rows to `reports/tuning_results.csv`.
- [ ] Keep test evaluation limited to the validation-selected candidate.
- [ ] Add a tuning recall/F1 figure.
- [ ] Run `MPLCONFIGDIR=/private/tmp/churn_mpl PYTHONPATH=src python3 scripts/generate_iteration2_outputs.py`.

### Task 4: Update Portfolio Documentation

**Files:**
- Modify: `README.md`
- Modify: `notebooks/02_modeling_explainability.ipynb`

- [ ] Update README results if validation-selected model, threshold, or test metrics change.
- [ ] Note that Iteration 2.1 tunes hyperparameters and adds small explainable features under the same recall floor.
- [ ] Ensure the modeling notebook still reproduces the output script.
- [ ] Run notebook JSON validation.

### Task 5: Verify and Commit

**Files:**
- All modified files from previous tasks

- [ ] Run `MPLCONFIGDIR=/private/tmp/churn_mpl PYTHONPATH=src python3 -m unittest discover -s tests -v`.
- [ ] Run `PYTHONPYCACHEPREFIX=/private/tmp/churn_pycache python3 -m py_compile src/churn_prediction/*.py scripts/*.py`.
- [ ] Run `python3 -m json.tool notebooks/01_data_cleaning_eda.ipynb >/private/tmp/churn_nb1.json`.
- [ ] Run `python3 -m json.tool notebooks/02_modeling_explainability.ipynb >/private/tmp/churn_nb2.json`.
- [ ] Commit with message `Tune recall-constrained churn models`.
