# Iteration 3 API Serving Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local FastAPI prediction service for the selected churn model.

**Architecture:** Keep the trained artifact out of git and provide a reproducible training script that writes `models/churn_model.joblib`. The API loads that artifact lazily through a small serving module, exposes `/health` and `/predict`, and returns churn probability, threshold, binary prediction, and risk label.

**Tech Stack:** Python, pandas, scikit-learn, joblib, FastAPI, Pydantic, unittest.

---

### Task 1: Serving Utilities

**Files:**
- Create: `src/churn_prediction/serving.py`
- Create: `tests/test_serving.py`

- [ ] Add tests for training a selected pipeline, saving/loading a model bundle, and predicting one payload.
- [ ] Implement `train_selected_model`, `save_model_bundle`, `load_model_bundle`, and `predict_churn`.
- [ ] Verify `PYTHONPATH=src python3 -m unittest tests.test_serving -v`.

### Task 2: FastAPI App

**Files:**
- Create: `src/churn_prediction/api.py`
- Create: `tests/test_api.py`

- [ ] Add tests for `/health`, `/predict`, and missing model behavior.
- [ ] Implement a `create_app(model_path=None)` app factory plus module-level `app`.
- [ ] Verify `PYTHONPATH=src python3 -m unittest tests.test_api -v`.

### Task 3: Training Script and Example Payload

**Files:**
- Create: `scripts/train_model.py`
- Create: `examples/predict_request.json`

- [ ] Add a script that trains the selected model on cleaned Telco data and writes `models/churn_model.joblib`.
- [ ] Add one realistic prediction JSON payload.
- [ ] Run the script once locally to confirm artifact generation, while keeping the artifact ignored.

### Task 4: Documentation

**Files:**
- Modify: `README.md`

- [ ] Add API setup, training, run, health, and prediction curl commands.
- [ ] Clarify that `models/churn_model.joblib` is generated locally and intentionally not committed.

### Task 5: Verification

**Files:**
- All modified files

- [ ] Run full unit tests.
- [ ] Run Python compile.
- [ ] Validate example JSON.
- [ ] Confirm `models/churn_model.joblib` is ignored.
- [ ] Commit and open PR.
