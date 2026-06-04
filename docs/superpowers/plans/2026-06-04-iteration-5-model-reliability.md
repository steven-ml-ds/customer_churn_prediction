# Iteration 5 Model Reliability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evaluate probability reliability and add local customer-level explanations.

**Architecture:** Add reliability helpers in `src/churn_prediction/reliability.py`, generate calibration and local explanation reports through `scripts/generate_iteration5_outputs.py`, and keep the deployed API model unchanged unless a future review intentionally switches to calibrated probabilities.

**Tech Stack:** Python, pandas, scikit-learn, SHAP, matplotlib, seaborn, unittest.

---

### Task 1: Reliability Utilities

**Files:**
- Create: `src/churn_prediction/reliability.py`
- Create: `tests/test_reliability.py`

- [ ] Add Brier score and expected calibration error tests.
- [ ] Add local contribution formatting tests.
- [ ] Implement calibration metrics and contribution helpers.

### Task 2: Iteration 5 Outputs

**Files:**
- Create: `scripts/generate_iteration5_outputs.py`
- Generate:
  - `reports/calibration_analysis.md`
  - `reports/customer_case_studies.md`
  - `reports/calibration_comparison.csv`
  - calibration and local explanation figures

### Task 3: README Update

**Files:**
- Modify: `README.md`

- [ ] Add model reliability deliverables.
- [ ] Clarify probability interpretation and calibration status.

### Task 4: Verify and PR

**Files:**
- All modified files

- [ ] Run unit tests.
- [ ] Run Python compile.
- [ ] Run Iteration 5 script.
- [ ] Commit, push, and open PR.
