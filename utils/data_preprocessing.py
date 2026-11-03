"""Data Preprocessing and Validation Utility Module for Student Pass/Fail Prediction System.

This module provides robust, modular data engineering functions for:
- Dataset loading and CSV parsing
- Schema verification and column validation
- Missing value, duplicate, and anomalous data detection
- Range validation and type coercion
- Scikit-learn Pipeline construction with StandardScaler and LogisticRegression
  (preventing data leakage by encapsulating scaling inside the pipeline)
- Descriptive statistics and class distribution summaries
"""

from pathlib import Path
from typing import Dict, List, Tuple, Union, Any
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Core Project Constants - Enforces strict 3-feature binary classification
REQUIRED_COLUMNS = [
    "Student_ID",
    "Study_Hours",
    "Attendance_Percentage",
    "Previous_Marks",
    "Result",
]
FEATURE_COLUMNS = ["Study_Hours", "Attendance_Percentage", "Previous_Marks"]
TARGET_COLUMN = "Result"

# Academic physical bounds
HOURS_MIN = 0.0
HOURS_MAX = 12.0
ATTENDANCE_MIN = 0.0
ATTENDANCE_MAX = 100.0
MARKS_MIN = 0.0
MARKS_MAX = 100.0
VALID_TARGET_CLASSES = [0, 1]

# Human-readable labels
CLASS_LABELS = {0: "FAIL", 1: "PASS"}


def validate_schema(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Verify that the dataframe contains all required columns.

    Args:
        df: Input pandas DataFrame.

    Returns:
        Tuple of (is_valid: bool, missing_columns: list).
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    return (len(missing) == 0, missing)


def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform a comprehensive data quality and integrity audit.

    Args:
        df: Input pandas DataFrame.

    Returns:
        Dictionary containing quality metrics, null counts, duplicate counts,
        and validity flags.
    """
    is_valid_schema, missing_cols = validate_schema(df)
    if not is_valid_schema:
        return {
            "is_clean": False,
            "error": f"Schema mismatch. Missing: {missing_cols}",
            "missing_columns": missing_cols,
        }

    null_counts = df[REQUIRED_COLUMNS].isna().sum().to_dict()
    total_nulls = sum(null_counts.values())

    dup_ids = int(df["Student_ID"].duplicated().sum())
    dup_rows = int(df.duplicated(subset=REQUIRED_COLUMNS).sum())

    # Range checks
    hours_valid = df["Study_Hours"].between(HOURS_MIN, HOURS_MAX).all()
    att_valid = df["Attendance_Percentage"].between(ATTENDANCE_MIN, ATTENDANCE_MAX).all()
    marks_valid = df["Previous_Marks"].between(MARKS_MIN, MARKS_MAX).all()
    target_valid = df[TARGET_COLUMN].isin(VALID_TARGET_CLASSES).all()

    all_ranges_valid = bool(hours_valid and att_valid and marks_valid and target_valid)
    is_clean = (total_nulls == 0) and (dup_ids == 0) and (dup_rows == 0) and all_ranges_valid

    return {
        "is_clean": is_clean,
        "total_records": len(df),
        "total_nulls": total_nulls,
        "null_counts": null_counts,
        "duplicate_ids": dup_ids,
        "duplicate_rows": dup_rows,
        "hours_valid": bool(hours_valid),
        "attendance_valid": bool(att_valid),
        "marks_valid": bool(marks_valid),
        "target_valid": bool(target_valid),
    }


def load_and_clean(
    csv_path: Union[str, Path]
) -> Tuple[pd.DataFrame, Dict[str, Union[int, float]]]:
    """Load dataset from disk, validate schema, remove anomalies, and clean records.

    Preprocessing Steps:
    1. Confirm file presence and parse CSV.
    2. Confirm required schema (5 specific columns).
    3. Type coercion to numeric for numerical features and binary target.
    4. Remove null/NaN rows.
    5. Deduplicate records.
    6. Filter out-of-bound records across all physical constraints.
    7. Reset DataFrame index.

    Args:
        csv_path: Path to student_pass_fail_dataset.csv.

    Returns:
        Tuple of (cleaned_df: pd.DataFrame, audit_report: dict).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path.resolve()}")

    df_raw = pd.read_csv(path)
    rows_initial = len(df_raw)

    is_valid, missing_cols = validate_schema(df_raw)
    if not is_valid:
        raise ValueError(
            f"Schema validation failed. Missing required column(s): {missing_cols}"
        )

    # Work on a copy of required columns
    df = df_raw[REQUIRED_COLUMNS].copy()

    # Numeric coercion for features and target
    for col in FEATURE_COLUMNS + [TARGET_COLUMN]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Detect and drop nulls
    nulls_detected = int(df.isna().any(axis=1).sum())
    df = df.dropna()

    # Detect and drop duplicates
    duplicates_detected = int(df.duplicated(subset=["Student_ID"]).sum())
    df = df.drop_duplicates(subset=["Student_ID"])

    # Range and target bound filtering
    valid_hours = df["Study_Hours"].between(HOURS_MIN, HOURS_MAX)
    valid_att = df["Attendance_Percentage"].between(ATTENDANCE_MIN, ATTENDANCE_MAX)
    valid_marks = df["Previous_Marks"].between(MARKS_MIN, MARKS_MAX)
    valid_target = df[TARGET_COLUMN].isin(VALID_TARGET_CLASSES)

    valid_mask = valid_hours & valid_att & valid_marks & valid_target
    out_of_bounds_detected = int((~valid_mask).sum())
    df = df[valid_mask].copy().reset_index(drop=True)

    # Ensure target column is integer type
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    rows_final = len(df)
    rows_removed = rows_initial - rows_final

    audit_report = {
        "rows_initial": rows_initial,
        "rows_final": rows_final,
        "rows_removed": rows_removed,
        "nulls_detected": nulls_detected,
        "duplicates_detected": duplicates_detected,
        "out_of_bounds_detected": out_of_bounds_detected,
    }

    return df, audit_report


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate comprehensive descriptive statistics and class distributions.

    Args:
        df: Cleaned pandas DataFrame.

    Returns:
        Dictionary of key statistics, mean values, std, ranges, and class balance.
    """
    total = len(df)
    pass_mask = df[TARGET_COLUMN] == 1
    fail_mask = df[TARGET_COLUMN] == 0

    pass_count = int(pass_mask.sum())
    fail_count = int(fail_mask.sum())
    pass_pct = (pass_count / total * 100.0) if total > 0 else 0.0
    fail_pct = (fail_count / total * 100.0) if total > 0 else 0.0

    return {
        "total_records": total,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "pass_pct": round(pass_pct, 2),
        "fail_pct": round(fail_pct, 2),
        # Study Hours
        "hours_mean": float(df["Study_Hours"].mean()),
        "hours_std": float(df["Study_Hours"].std()),
        "hours_min": float(df["Study_Hours"].min()),
        "hours_max": float(df["Study_Hours"].max()),
        "hours_median": float(df["Study_Hours"].median()),
        # Attendance Percentage
        "attendance_mean": float(df["Attendance_Percentage"].mean()),
        "attendance_std": float(df["Attendance_Percentage"].std()),
        "attendance_min": float(df["Attendance_Percentage"].min()),
        "attendance_max": float(df["Attendance_Percentage"].max()),
        "attendance_median": float(df["Attendance_Percentage"].median()),
        # Previous Marks
        "marks_mean": float(df["Previous_Marks"].mean()),
        "marks_std": float(df["Previous_Marks"].std()),
        "marks_min": float(df["Previous_Marks"].min()),
        "marks_max": float(df["Previous_Marks"].max()),
        "marks_median": float(df["Previous_Marks"].median()),
        # Subgroup stats: PASS vs FAIL
        "pass_hours_mean": float(df.loc[pass_mask, "Study_Hours"].mean()) if pass_count > 0 else 0.0,
        "fail_hours_mean": float(df.loc[fail_mask, "Study_Hours"].mean()) if fail_count > 0 else 0.0,
        "pass_attendance_mean": float(df.loc[pass_mask, "Attendance_Percentage"].mean()) if pass_count > 0 else 0.0,
        "fail_attendance_mean": float(df.loc[fail_mask, "Attendance_Percentage"].mean()) if fail_count > 0 else 0.0,
        "pass_marks_mean": float(df.loc[pass_mask, "Previous_Marks"].mean()) if pass_count > 0 else 0.0,
        "fail_marks_mean": float(df.loc[fail_mask, "Previous_Marks"].mean()) if fail_count > 0 else 0.0,
    }


def create_classification_pipeline(
    random_state: int = 42,
    C: float = 1.0,
    max_iter: int = 1000,
    solver: str = "lbfgs",
) -> Pipeline:
    """Build a Scikit-learn Pipeline with StandardScaler and LogisticRegression.

    Encapsulating the scaler inside the Pipeline guarantees that:
    1. Feature scaling is fitted exclusively on the training partition during fit().
    2. Test samples and unseen single student predictions are transformed using
       the training distribution parameters (mu, sigma) without any data leakage.

    Args:
        random_state: Seed for reproducible initialization.
        C: Inverse regularization strength (default: 1.0, standard L2 penalty).
        max_iter: Maximum number of solver iterations.
        solver: Optimization algorithm ('lbfgs' is standard for binary classification).

    Returns:
        sklearn.pipeline.Pipeline ready for fit() or predict().
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                random_state=random_state,
                C=C,
                max_iter=max_iter,
                solver=solver,
            ),
        ),
    ])
