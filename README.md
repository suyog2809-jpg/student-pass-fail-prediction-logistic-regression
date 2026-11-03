# 🎓 Student Pass/Fail Prediction System Using Logistic Regression

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Logistic%20Regression-green.svg)](https://scikit-learn.org/)
[![Framework](https://img.shields.io/badge/Framework-Streamlit-red.svg)](https://streamlit.io/)
[![Interface](https://img.shields.io/badge/Visualization-Plotly-purple.svg)](https://plotly.com/)
[![Curriculum](https://img.shields.io/badge/Academic-BCA%20Major%20Project-orange.svg)](https://en.wikipedia.org/wiki/Bachelor_of_Computer_Application)

An end-to-end, academic yet industry-grade Machine Learning project and interactive Streamlit web dashboard. The application trains, evaluates, and deploys a **Logistic Regression** binary classifier to predict whether a student is likely to **PASS** or **FAIL** based on three academic performance indicators.

---

## 📑 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Algorithm & Mathematical Formulation](#4-algorithm--mathematical-formulation)
5. [Dataset Description & Transparency](#5-dataset-description--transparency)
6. [Technology Stack](#6-technology-stack)
7. [Project Folder Structure](#7-project-folder-structure)
8. [Installation & Setup Guide](#8-installation--setup-guide)
9. [Execution Instructions](#9-execution-instructions)
10. [Model Training Workflow](#10-model-training-workflow)
11. [Evaluation Metrics](#11-evaluation-metrics)
12. [Streamlit Dashboard Features](#12-streamlit-dashboard-features)
13. [Automated Testing Suite](#13-automated-testing-suite)
14. [Prediction Examples](#14-prediction-examples)
15. [Limitations & Disclaimers](#15-limitations--disclaimers)

---

## 1. Project Overview

This is **Project 02** in the BCA Machine Learning series — a complete binary classification system built independently from the previous Simple Linear Regression project.

**Key Highlights:**
- **Algorithm:** Logistic Regression (scikit-learn's `LogisticRegression`)
- **Task:** Binary Classification (PASS = 1, FAIL = 0)
- **Features:** 3 independent variables (Study Hours, Attendance %, Previous Marks)
- **Target:** 1 binary dependent variable (Result)
- **Pipeline:** StandardScaler → LogisticRegression (prevents data leakage)
- **Interface:** Professional 6-page Streamlit dashboard
- **Dataset:** 3,500 synthetic student records

---

## 2. Problem Statement

Given a student's daily study hours, class attendance percentage, and marks in a previous examination, predict the probability that the student will **PASS** or **FAIL** their upcoming examination using a trained Logistic Regression classifier.

---

## 3. Objectives

1. Build a complete ML classification pipeline from data generation to deployment.
2. Train a Logistic Regression model with proper preprocessing (scaling, stratified splitting).
3. Evaluate using industry-standard classification metrics (Accuracy, Precision, Recall, F1, ROC-AUC, Log Loss).
4. Deploy an interactive Streamlit dashboard for real-time predictions with probability estimates.
5. Provide comprehensive educational content for BCA curriculum and viva preparation.

---

## 4. Algorithm & Mathematical Formulation

**Logistic Regression** predicts the probability of a binary outcome using the sigmoid function.

**Step 1 — Linear combination (logit):**

z = β₀ + β₁·Study_Hours + β₂·Attendance_% + β₃·Previous_Marks

**Step 2 — Sigmoid transformation:**

σ(z) = 1 / (1 + e⁻ᶻ)

**Step 3 — Classification (default threshold = 0.50):**

- If σ(z) ≥ 0.50 → **PASS** (class = 1)
- If σ(z) < 0.50 → **FAIL** (class = 0)

**Optimization:** The model parameters (β₀, β₁, β₂, β₃) are learned by minimizing the **Binary Cross-Entropy (Log Loss)** on the training data using the L-BFGS solver.

---

## 5. Dataset Description & Transparency

### ⚠️ SYNTHETIC DATA DISCLAIMER

> **All 3,500 student records in this project are entirely SYNTHETIC**, generated using documented probabilistic formulas for academic ML demonstration. They do **NOT** represent real students, real academic institutions, or verified empirical records.

| Column | Type | Description | Range |
|---|---|---|---|
| `Student_ID` | String | Unique identifier | STU0001 – STU3500 |
| `Study_Hours` | Float | Average daily study hours | 0.00 – 12.00 |
| `Attendance_Percentage` | Float | Class attendance percentage | 0.00 – 100.00 |
| `Previous_Marks` | Float | Previous exam marks | 0.00 – 100.00 |
| `Result` | Integer | Examination outcome | 0 (FAIL) or 1 (PASS) |

**Class Distribution:** ~64% PASS, ~36% FAIL (with realistic overlap between classes).

---

## 6. Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Language | Python 3.10+ | Core development |
| ML Framework | Scikit-learn | Logistic Regression, Pipeline, Metrics |
| Data Processing | Pandas, NumPy | Data manipulation and numerical operations |
| Visualization | Plotly | Interactive charts and plots |
| Web Dashboard | Streamlit | Multi-page application interface |
| Model Storage | Joblib | Model serialization and persistence |
| Testing | pytest / custom | Automated validation suite |

---

## 7. Project Folder Structure

```
Student_Pass_Fail_Prediction_Logistic_Regression/
├── app.py                              # Streamlit dashboard (6 pages)
├── generate_data.py                    # Synthetic dataset generator
├── train_model.py                      # ML training pipeline
├── student_pass_fail_dataset.csv       # Generated dataset (3,500 records)
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation (this file)
├── TESTING_REPORT.md                   # QA testing & verification report
├── final_completion_report.md          # Comprehensive completion report
├── .gitignore                          # Git ignore patterns
│
├── artifacts/
│   ├── logistic_regression_model.pkl   # Trained Pipeline (Scaler + Classifier)
│   ├── model_metadata.json             # Coefficients, metrics, curves
│   └── test_results.csv                # Test set predictions & probabilities
│
├── utils/
│   ├── __init__.py
│   └── data_preprocessing.py           # Data loading, validation, Pipeline builder
│
└── tests/
    ├── __init__.py
    └── test_prediction.py              # 15 automated verification tests
```

---

## 8. Installation & Setup Guide

### Prerequisites
- Python 3.10 or higher
- pip or uv package manager

### macOS / Linux

```bash
# 1. Navigate to project directory
cd Student_Pass_Fail_Prediction_Logistic_Regression

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Windows

```bash
# 1. Navigate to project directory
cd Student_Pass_Fail_Prediction_Logistic_Regression

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Using uv (Faster Alternative)

```bash
uv venv venv
source venv/bin/activate   # macOS/Linux
uv pip install -r requirements.txt
```

---

## 9. Execution Instructions

### Step 1: Generate Dataset (Optional — auto-generated during training)

```bash
python generate_data.py
```

### Step 2: Train the Model

```bash
python train_model.py
```

This will:
- Load and validate the dataset
- Train the Logistic Regression Pipeline
- Save model artifact, metadata JSON, and test results CSV to `artifacts/`

### Step 3: Run Automated Tests

```bash
python tests/test_prediction.py
```

Or using pytest:

```bash
pytest tests/test_prediction.py -v
```

### Step 4: Launch the Streamlit Application

```bash
streamlit run app.py
```

Access the dashboard at: **http://localhost:8501**

---

## 10. Model Training Workflow

1. **Load** 3,500 synthetic student records from CSV.
2. **Validate** schema, missing values, duplicates, and value ranges.
3. **Separate** 3 independent features (X) and 1 binary target (y).
4. **Split** into 80% training (2,800) and 20% testing (700) with `stratify=y`.
5. **Build Pipeline:** StandardScaler → LogisticRegression (solver='lbfgs', seed=42).
6. **Fit** Pipeline on training data only (scaler fits on training, preventing leakage).
7. **Predict** on held-out test set using `predict()` and `predict_proba()`.
8. **Evaluate** with Accuracy, Precision, Recall, F1, ROC-AUC, Log Loss, Confusion Matrix.
9. **Serialize** trained Pipeline (.pkl), metadata (.json), and test results (.csv).

---

## 11. Evaluation Metrics

| Metric | Value | Description |
|---|---|---|
| **Accuracy** | ~81% | Proportion of correct predictions |
| **Precision** | ~83% | Of predicted PASS, how many actually passed |
| **Recall** | ~89% | Of actual PASS, how many were correctly identified |
| **F1 Score** | ~0.86 | Harmonic mean of Precision and Recall |
| **ROC-AUC** | ~0.86 | Area under the ROC curve |
| **Log Loss** | ~0.43 | Cross-entropy loss (lower is better) |

> Exact values are computed during training and stored in `artifacts/model_metadata.json`.

---

## 12. Streamlit Dashboard Features

| Page | Description |
|---|---|
| 🏠 **Home Dashboard** | Project overview, KPI cards, class distribution chart |
| 🔮 **Student Result Prediction** | Interactive 3-feature input, probability display, gauge chart |
| 📊 **Data Analysis (EDA)** | Feature distributions, scatter plots, correlation heatmap |
| 🎯 **Model Performance** | Metrics cards, confusion matrix, ROC curve, PR curve |
| 📁 **Dataset Explorer** | Search, filter, download CSV, data dictionary |
| 📘 **BCA Educational Guide** | 17 ML topics + 15 viva questions with answers |

---

## 13. Automated Testing Suite

15 automated tests covering:

| # | Test | Description |
|---|---|---|
| 1 | Dataset schema | Verifies columns and minimum 3,200 records |
| 2 | Data ranges | Validates Study_Hours, Attendance, Marks, Result bounds |
| 3 | Missing values | Confirms zero null values |
| 4 | Duplicate IDs | Confirms unique Student_IDs |
| 5 | Class distribution | Both PASS and FAIL have ≥ 15% representation |
| 6 | Preprocessing | Tests load_and_clean() and check_data_quality() |
| 7 | Model architecture | Verifies Pipeline with StandardScaler + LogisticRegression (3 features) |
| 8 | Prediction output | Validates binary predictions and probability shape |
| 9 | Probability constraints | Verifies probabilities in [0,1] and sum to 1 |
| 10 | Boundary inputs | Tests extreme values (0, 12, 0%, 100%, 0, 100) |
| 11 | Metadata validation | Checks JSON structure, metric bounds, confusion matrix totals |
| 12 | Test results CSV | Validates columns, probability sums, correctness flags |
| 13 | Threshold adjustment | Verifies dynamic classification when threshold changes |
| 14 | Invalid & edge inputs | Tests min/max boundaries and mixed extreme combinations |
| 15 | Metrics consistency | Confirms confusion matrix and accuracy consistency |

---

## 14. Prediction Examples

| Study Hours | Attendance | Previous Marks | Prediction | Probability |
|---|---|---|---|---|
| 8.0 hrs | 90% | 80 | PASS ✅ | ~95% |
| 2.0 hrs | 40% | 35 | FAIL ❌ | ~85% fail probability |
| 5.0 hrs | 70% | 55 | PASS ✅ | ~60% |

> These are illustrative examples. Actual predictions depend on the trained model.

---

## 15. Limitations & Disclaimers

1. **Synthetic Data:** All student records are generated — not real academic data.
2. **Three Features Only:** Real academic outcomes depend on many more factors.
3. **Linear Decision Boundary:** Logistic Regression assumes a linear relationship in log-odds space.
4. **Educational Tool:** This system is NOT an official examination result predictor.
5. **Probabilistic Estimates:** Predicted probabilities are model outputs, not guarantees.
6. **Threshold Sensitivity:** The default 0.50 threshold may not be optimal for all use cases.

---

**BCA Machine Learning Project • Python • Scikit-learn • Streamlit • Plotly**
