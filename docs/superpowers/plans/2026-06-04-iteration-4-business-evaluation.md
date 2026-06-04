# Iteration 4 Business Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn model outputs into business decision support through error analysis, cost-sensitive threshold evaluation, retention ROI simulation, and README business framing.

**Architecture:** Add reusable business evaluation utilities in `src/churn_prediction/business.py`, generate reports through `scripts/generate_iteration4_outputs.py`, and keep all outputs reproducible from the cleaned Telco data and selected Iteration 2.1 model.

**Tech Stack:** Python, pandas, scikit-learn, matplotlib, seaborn, unittest.

---

### Task 1: Business Evaluation Utilities

**Files:**
- Create: `src/churn_prediction/business.py`
- Create: `tests/test_business.py`

- [ ] Add tests for prediction segmentation, threshold value tables, and retention ROI tables.
- [ ] Implement outcome labels: true_positive, false_positive, true_negative, false_negative.
- [ ] Implement configurable cost matrix threshold evaluation.
- [ ] Implement top-risk retention campaign simulation.

### Task 2: Iteration 4 Report Script

**Files:**
- Create: `scripts/generate_iteration4_outputs.py`

- [ ] Train selected model on the same train split used by Iteration 2.1.
- [ ] Score the held-out test split.
- [ ] Generate error analysis tables and figures.
- [ ] Generate cost-sensitive threshold analysis CSV/report/figure.
- [ ] Generate retention strategy simulation CSV/report/figure.

### Task 3: README Business Update

**Files:**
- Modify: `README.md`

- [ ] Add business evaluation deliverables to project highlights.
- [ ] Add cost-sensitive threshold and retention ROI summary.
- [ ] Add command to regenerate Iteration 4 outputs.

### Task 4: Verify and PR

**Files:**
- All modified files

- [ ] Run unit tests.
- [ ] Run Python compile.
- [ ] Run Iteration 4 script.
- [ ] Commit, push, and open PR.
