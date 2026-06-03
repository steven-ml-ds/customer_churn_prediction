# Iteration 1 Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the initial project foundation for customer churn analysis by organizing data, adding tested data utilities, and preparing the repository for EDA.

**Architecture:** Raw CSV files live under `data/raw/`, while reusable Python utilities live under `src/churn_prediction/`. The first implementation focuses on data loading, column standardization, and dataset validation so notebooks can stay clean and analysis-focused.

**Tech Stack:** Python 3.9, pandas, unittest, scikit-learn, matplotlib, seaborn, shap, FastAPI.

---

### Task 1: Project Structure and Raw Data

**Files:**
- Create: `data/raw/.gitkeep`
- Create: `data/processed/.gitkeep`
- Create: `models/.gitkeep`
- Create: `notebooks/.gitkeep`
- Create: `reports/figures/.gitkeep`
- Move: `customer_churn_dataset-training-master.csv` to `data/raw/customer_churn_dataset-training-master.csv`
- Move: `customer_churn_dataset-testing-master.csv` to `data/raw/customer_churn_dataset-testing-master.csv`

- [ ] **Step 1: Create project directories**

Run:

```bash
mkdir -p data/raw data/processed models notebooks reports/figures src/churn_prediction tests
```

Expected: directories exist under the project root.

- [ ] **Step 2: Move raw CSV files**

Run:

```bash
mv customer_churn_dataset-training-master.csv data/raw/customer_churn_dataset-training-master.csv
mv customer_churn_dataset-testing-master.csv data/raw/customer_churn_dataset-testing-master.csv
```

Expected: both CSV files are under `data/raw/`.

### Task 2: Data Utility Tests

**Files:**
- Create: `tests/test_data_utils.py`

- [ ] **Step 1: Write tests for column cleaning and validation**

Test behaviors:

- `clean_column_name("Usage Frequency")` returns `usage_frequency`
- `standardize_columns()` converts all sample columns to snake case
- `validate_churn_dataset()` reports row count, churn counts, missing values, and duplicate customer IDs

- [ ] **Step 2: Run tests and verify they fail before implementation**

Run:

```bash
python3 -m unittest tests.test_data_utils -v
```

Expected: tests fail because `churn_prediction.data` does not exist yet.

### Task 3: Data Utilities

**Files:**
- Create: `src/churn_prediction/__init__.py`
- Create: `src/churn_prediction/data.py`

- [ ] **Step 1: Implement data utilities**

Functions:

- `clean_column_name(column: str) -> str`
- `standardize_columns(df: pandas.DataFrame) -> pandas.DataFrame`
- `validate_churn_dataset(df: pandas.DataFrame) -> dict`
- `load_raw_data(data_dir: Path | str = Path("data/raw")) -> tuple[pandas.DataFrame, pandas.DataFrame]`

- [ ] **Step 2: Run tests and verify they pass**

Run:

```bash
PYTHONPATH=src python3 -m unittest tests.test_data_utils -v
```

Expected: all tests pass.

### Task 4: Project Metadata and Notebook Placeholders

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `notebooks/01_data_cleaning_eda.ipynb`
- Create: `notebooks/02_modeling_explainability.ipynb`

- [ ] **Step 1: Add dependencies**

Dependencies:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- shap
- fastapi
- uvicorn
- joblib
- jupyter
- pytest

- [ ] **Step 2: Add notebook placeholders**

Create minimal valid notebooks with markdown cells describing their planned purpose.

### Task 5: README Status Update

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update current status**

Reflect that the project structure, raw data placement, and data utilities were created during Iteration 1.

- [ ] **Step 2: Verify README references current paths**

Run:

```bash
rg -n "customer_churn_dataset|data/raw|Current Status" README.md
```

Expected: README points to `data/raw/` paths.
