"""Automated Verification and Smoke Test Suite for Student Pass/Fail Prediction System.

This suite performs end-to-end validation across:
1. Dataset existence, schema integrity, and record count.
2. Missing value, duplicate, and data range validation.
3. PASS/FAIL class distribution balance.
4. Preprocessing pipeline (load_and_clean) execution and data quality check.
5. Model artifact loading and Pipeline architecture verification.
6. Exactly THREE independent input features (Logistic Regression, not SLR).
7. Prediction output validity (binary class, valid probabilities).
8. Probability constraints (values between 0 and 1, sum to 1).
9. Model metadata structure and evaluation metric consistency.
10. Boundary input testing (extreme valid inputs).
"""

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "student_pass_fail_dataset.csv"
MODEL_PATH = ROOT / "artifacts" / "logistic_regression_model.pkl"
META_PATH = ROOT / "artifacts" / "model_metadata.json"
TEST_RESULTS_PATH = ROOT / "artifacts" / "test_results.csv"

# Ensure project root is importable
sys.path.insert(0, str(ROOT))


def test_dataset_exists_and_schema():
    """Verify dataset presence, schema, column names, and minimum record count."""
    assert DATA_PATH.exists(), f"Dataset not found at {DATA_PATH}"
    df = pd.read_csv(DATA_PATH)

    expected_cols = ["Student_ID", "Study_Hours", "Attendance_Percentage", "Previous_Marks", "Result"]
    assert list(df.columns) == expected_cols, (
        f"Schema mismatch. Expected {expected_cols}, got {list(df.columns)}"
    )
    assert len(df) >= 3200, f"Record count {len(df)} is below required minimum of 3,200"
    print("PASS: test_dataset_exists_and_schema")


def test_dataset_ranges_and_types():
    """Verify that all feature values fall within documented physical bounds."""
    df = pd.read_csv(DATA_PATH)

    assert df["Study_Hours"].between(0.0, 12.0).all(), "Study_Hours contains out-of-range values"
    assert df["Attendance_Percentage"].between(0.0, 100.0).all(), "Attendance_Percentage out of range"
    assert df["Previous_Marks"].between(0.0, 100.0).all(), "Previous_Marks out of range"
    assert df["Result"].isin([0, 1]).all(), "Result contains non-binary values"

    # Type checks
    assert pd.api.types.is_float_dtype(df["Study_Hours"]), "Study_Hours should be float"
    assert pd.api.types.is_float_dtype(df["Attendance_Percentage"]), "Attendance should be float"
    assert pd.api.types.is_float_dtype(df["Previous_Marks"]), "Previous_Marks should be float"
    assert pd.api.types.is_integer_dtype(df["Result"]), "Result should be integer"
    print("PASS: test_dataset_ranges_and_types")


def test_no_missing_values():
    """Verify the dataset has zero missing values across all columns."""
    df = pd.read_csv(DATA_PATH)
    null_total = df.isna().sum().sum()
    assert null_total == 0, f"Found {null_total} missing values in the dataset"
    print("PASS: test_no_missing_values")


def test_no_duplicate_student_ids():
    """Verify that Student_ID values are unique (no duplicate records)."""
    df = pd.read_csv(DATA_PATH)
    dup_count = df["Student_ID"].duplicated().sum()
    assert dup_count == 0, f"Found {dup_count} duplicate Student_ID values"
    print("PASS: test_no_duplicate_student_ids")


def test_class_distribution():
    """Verify PASS/FAIL class balance is reasonable (not degenerate)."""
    df = pd.read_csv(DATA_PATH)
    pass_pct = (df["Result"] == 1).mean() * 100
    fail_pct = (df["Result"] == 0).mean() * 100

    # Both classes should be meaningfully represented (at least 15% each)
    assert pass_pct >= 15.0, f"PASS class is severely underrepresented: {pass_pct:.1f}%"
    assert fail_pct >= 15.0, f"FAIL class is severely underrepresented: {fail_pct:.1f}%"
    print(f"PASS: test_class_distribution (PASS={pass_pct:.1f}%, FAIL={fail_pct:.1f}%)")


def test_preprocessing_module():
    """Verify that utils.data_preprocessing functions execute properly."""
    from utils.data_preprocessing import load_and_clean, check_data_quality

    df, audit = load_and_clean(DATA_PATH)
    assert len(df) > 0, "Cleaned dataset is empty"
    assert audit["rows_final"] == len(df), "Audit report rows_final does not match DataFrame length"
    assert audit["nulls_detected"] == 0, "Unexpected nulls detected during preprocessing"

    quality = check_data_quality(df)
    assert quality["is_clean"] is True, f"Data quality check failed: {quality}"
    print("PASS: test_preprocessing_module")


def test_model_loading_and_architecture():
    """Verify trained model artifact loads and confirms Logistic Regression pipeline architecture."""
    assert MODEL_PATH.exists(), f"Model artifact not found at {MODEL_PATH}"
    pipeline = joblib.load(MODEL_PATH)

    # Must be a sklearn Pipeline
    from sklearn.pipeline import Pipeline
    assert isinstance(pipeline, Pipeline), f"Expected Pipeline, got {type(pipeline)}"

    # Must contain 'scaler' and 'classifier' steps
    step_names = [name for name, _ in pipeline.steps]
    assert "scaler" in step_names, "Pipeline must contain a 'scaler' step"
    assert "classifier" in step_names, "Pipeline must contain a 'classifier' step"

    # Classifier must be LogisticRegression
    from sklearn.linear_model import LogisticRegression
    classifier = pipeline.named_steps["classifier"]
    assert isinstance(classifier, LogisticRegression), (
        f"Expected LogisticRegression, got {type(classifier)}"
    )

    # Must have exactly THREE coefficients (3 features)
    assert classifier.coef_.shape == (1, 3), (
        f"Expected coef_ shape (1, 3) for 3 features, got {classifier.coef_.shape}"
    )
    print("PASS: test_model_loading_and_architecture")


def test_prediction_output_validity():
    """Verify prediction outputs are valid binary classes with valid probabilities."""
    pipeline = joblib.load(MODEL_PATH)

    test_inputs = pd.DataFrame({
        "Study_Hours": [4.0, 7.0, 2.5],
        "Attendance_Percentage": [65.0, 85.0, 45.0],
        "Previous_Marks": [55.0, 75.0, 35.0],
    })

    predictions = pipeline.predict(test_inputs)
    probabilities = pipeline.predict_proba(test_inputs)

    assert len(predictions) == 3, f"Expected 3 predictions, got {len(predictions)}"
    assert all(p in [0, 1] for p in predictions), "Predictions must be binary (0 or 1)"

    assert probabilities.shape == (3, 2), (
        f"Expected probability shape (3, 2), got {probabilities.shape}"
    )
    print("PASS: test_prediction_output_validity")


def test_probability_constraints():
    """Verify that predicted probabilities are in [0, 1] and each row sums to 1."""
    pipeline = joblib.load(MODEL_PATH)

    test_inputs = pd.DataFrame({
        "Study_Hours": [1.0, 5.0, 9.0, 0.0, 12.0],
        "Attendance_Percentage": [30.0, 70.0, 95.0, 0.0, 100.0],
        "Previous_Marks": [20.0, 60.0, 90.0, 0.0, 100.0],
    })

    probabilities = pipeline.predict_proba(test_inputs)

    # All probabilities in [0, 1]
    assert (probabilities >= 0.0).all(), "Some probabilities are below 0"
    assert (probabilities <= 1.0).all(), "Some probabilities exceed 1"

    # Each row sums to 1.0 (within floating point tolerance)
    row_sums = probabilities.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, rtol=1e-5, err_msg="Probability rows do not sum to 1")
    print("PASS: test_probability_constraints")


def test_boundary_inputs():
    """Test model with extreme boundary input values and verify valid outputs."""
    pipeline = joblib.load(MODEL_PATH)

    boundary_cases = pd.DataFrame({
        "Study_Hours": [0.0, 12.0, 0.0, 12.0, 6.0, 0.0],
        "Attendance_Percentage": [0.0, 100.0, 100.0, 0.0, 50.0, 0.0],
        "Previous_Marks": [0.0, 100.0, 0.0, 100.0, 50.0, 0.0],
    })

    predictions = pipeline.predict(boundary_cases)
    probabilities = pipeline.predict_proba(boundary_cases)

    # Outputs should be valid even at extreme boundaries
    assert len(predictions) == len(boundary_cases), "Boundary prediction count mismatch"
    assert all(p in [0, 1] for p in predictions), "Boundary predictions must be binary"
    assert (probabilities >= 0.0).all(), "Boundary probabilities below 0"
    assert (probabilities <= 1.0).all(), "Boundary probabilities above 1"
    np.testing.assert_allclose(
        probabilities.sum(axis=1), 1.0, rtol=1e-5,
        err_msg="Boundary probability rows do not sum to 1",
    )
    print("PASS: test_boundary_inputs")


def test_metadata_structure_and_metrics():
    """Verify model metadata JSON structure, keys, and valid metric bounds."""
    assert META_PATH.exists(), f"Metadata JSON not found at {META_PATH}"
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Required top-level keys
    required_keys = [
        "algorithm", "features", "target", "total_records", "train_records",
        "test_records", "random_state", "intercept", "coefficients", "metrics",
    ]
    for k in required_keys:
        assert k in meta, f"Missing metadata key: '{k}'"

    # Algorithm verification
    assert meta["algorithm"] == "Logistic Regression", (
        f"Expected 'Logistic Regression', got '{meta['algorithm']}'"
    )

    # Feature verification
    assert len(meta["features"]) == 3, f"Expected 3 features, got {len(meta['features'])}"
    assert meta["target"] == "Result", f"Expected target 'Result', got '{meta['target']}'"

    # Metric bounds
    metrics = meta["metrics"]
    assert 0.0 <= metrics["accuracy"] <= 1.0, "Accuracy out of [0, 1]"
    assert 0.0 <= metrics["precision"] <= 1.0, "Precision out of [0, 1]"
    assert 0.0 <= metrics["recall"] <= 1.0, "Recall out of [0, 1]"
    assert 0.0 <= metrics["f1_score"] <= 1.0, "F1 Score out of [0, 1]"
    assert 0.0 <= metrics["roc_auc"] <= 1.0, "ROC-AUC out of [0, 1]"
    assert metrics["log_loss"] >= 0.0, "Log Loss must be non-negative"

    # Confusion matrix validity
    cm = metrics["confusion_matrix"]
    assert all(v >= 0 for v in cm.values()), "Confusion matrix values must be non-negative"
    total_cm = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
    assert total_cm == meta["test_records"], (
        f"Confusion matrix total {total_cm} != test records {meta['test_records']}"
    )
    print("PASS: test_metadata_structure_and_metrics")


def test_test_results_csv():
    """Verify test_results.csv structure and content integrity."""
    assert TEST_RESULTS_PATH.exists(), f"Test results CSV not found at {TEST_RESULTS_PATH}"
    df = pd.read_csv(TEST_RESULTS_PATH)

    expected_cols = [
        "Student_ID", "Study_Hours", "Attendance_Percentage", "Previous_Marks",
        "Actual_Result", "Predicted_Result", "Prob_Pass", "Prob_Fail",
        "Classification_Confidence", "Is_Correct",
    ]
    assert list(df.columns) == expected_cols, (
        f"Test results schema mismatch: {list(df.columns)}"
    )

    # Validate probability sums (within tolerance)
    prob_sums = df["Prob_Pass"] + df["Prob_Fail"]
    np.testing.assert_allclose(
        prob_sums.values, 1.0, atol=0.002,
        err_msg="Prob_Pass + Prob_Fail should approximately equal 1",
    )

    # Validate correctness flags
    correct_check = (df["Actual_Result"] == df["Predicted_Result"]).astype(int)
    assert (df["Is_Correct"] == correct_check).all(), "Is_Correct flag is inconsistent"
    print("PASS: test_test_results_csv")


def test_threshold_adjustment():
    """Verify that adjusting the classification threshold correctly changes predictions."""
    pipeline = joblib.load(MODEL_PATH)

    # Use a moderate input likely to have a probability near the boundary
    test_input = pd.DataFrame({
        "Study_Hours": [5.0],
        "Attendance_Percentage": [65.0],
        "Previous_Marks": [55.0],
    })

    probabilities = pipeline.predict_proba(test_input)[0]
    prob_pass = probabilities[1]

    # At threshold = 0.01, almost everything should be PASS
    prediction_low = 1 if prob_pass >= 0.01 else 0
    assert prediction_low == 1, "At threshold 0.01, most students should be classified PASS"

    # At threshold = 0.99, almost everything should be FAIL
    prediction_high = 1 if prob_pass >= 0.99 else 0
    assert prediction_high == 0, "At threshold 0.99, most students should be classified FAIL"

    # Probabilities must remain unchanged regardless of threshold
    probabilities2 = pipeline.predict_proba(test_input)[0]
    np.testing.assert_allclose(
        probabilities, probabilities2, rtol=1e-10,
        err_msg="Probabilities should not change with threshold",
    )
    print("PASS: test_threshold_adjustment")


def test_invalid_and_edge_inputs():
    """Verify model handles edge case inputs gracefully (NaN, negative values are not injected)."""
    pipeline = joblib.load(MODEL_PATH)

    # Test single-value minimum inputs
    min_input = pd.DataFrame({
        "Study_Hours": [0.0],
        "Attendance_Percentage": [0.0],
        "Previous_Marks": [0.0],
    })
    pred = pipeline.predict(min_input)
    proba = pipeline.predict_proba(min_input)
    assert pred[0] in [0, 1], "Min-boundary prediction must be binary"
    assert proba.shape == (1, 2), "Min-boundary probability shape must be (1, 2)"

    # Test single-value maximum inputs
    max_input = pd.DataFrame({
        "Study_Hours": [12.0],
        "Attendance_Percentage": [100.0],
        "Previous_Marks": [100.0],
    })
    pred_max = pipeline.predict(max_input)
    proba_max = pipeline.predict_proba(max_input)
    assert pred_max[0] in [0, 1], "Max-boundary prediction must be binary"
    np.testing.assert_allclose(
        proba_max.sum(axis=1), 1.0, rtol=1e-5,
        err_msg="Max-boundary probability rows must sum to 1",
    )

    # Test mixed typical and extreme values
    mixed_input = pd.DataFrame({
        "Study_Hours": [0.0, 6.0, 12.0],
        "Attendance_Percentage": [100.0, 50.0, 0.0],
        "Previous_Marks": [50.0, 0.0, 100.0],
    })
    preds = pipeline.predict(mixed_input)
    probas = pipeline.predict_proba(mixed_input)
    assert len(preds) == 3, "Mixed input should produce 3 predictions"
    assert all(p in [0, 1] for p in preds), "All predictions must be binary"
    assert (probas >= 0).all() and (probas <= 1).all(), "All probabilities in [0, 1]"
    print("PASS: test_invalid_and_edge_inputs")


def test_evaluation_metrics_consistency():
    """Verify that evaluation metrics in metadata are consistent with test results CSV."""
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    test_df = pd.read_csv(TEST_RESULTS_PATH)
    metrics = meta["metrics"]
    cm = metrics["confusion_matrix"]

    # Verify confusion matrix sums to test set size
    cm_total = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
    assert cm_total == meta["test_records"], (
        f"Confusion matrix total {cm_total} != test_records {meta['test_records']}"
    )
    assert cm_total == len(test_df), (
        f"Confusion matrix total {cm_total} != test_results rows {len(test_df)}"
    )

    # Verify accuracy matches confusion matrix
    expected_accuracy = (cm["tp"] + cm["tn"]) / cm_total
    assert abs(metrics["accuracy"] - expected_accuracy) < 1e-4, (
        f"Accuracy mismatch: metadata={metrics['accuracy']:.4f}, computed={expected_accuracy:.4f}"
    )

    # Verify Is_Correct column matches accuracy
    csv_accuracy = test_df["Is_Correct"].mean()
    assert abs(csv_accuracy - metrics["accuracy"]) < 1e-4, (
        f"CSV accuracy {csv_accuracy:.4f} != metadata accuracy {metrics['accuracy']:.4f}"
    )
    print("PASS: test_evaluation_metrics_consistency")


# ---------------------------------------------------------------------------
# Main runner - Execute all tests
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_functions = [
        test_dataset_exists_and_schema,
        test_dataset_ranges_and_types,
        test_no_missing_values,
        test_no_duplicate_student_ids,
        test_class_distribution,
        test_preprocessing_module,
        test_model_loading_and_architecture,
        test_prediction_output_validity,
        test_probability_constraints,
        test_boundary_inputs,
        test_metadata_structure_and_metrics,
        test_test_results_csv,
        test_threshold_adjustment,
        test_invalid_and_edge_inputs,
        test_evaluation_metrics_consistency,
    ]

    passed = 0
    failed = 0
    errors = []

    print("=" * 65)
    print("STUDENT PASS/FAIL PREDICTION SYSTEM — AUTOMATED TEST SUITE")
    print("=" * 65)

    for test_fn in test_functions:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            errors.append((test_fn.__name__, str(e)))
            print(f"FAIL: {test_fn.__name__} — {e}")

    print("=" * 65)
    print(f"RESULTS: {passed} passed, {failed} failed out of {len(test_functions)} tests")
    print("=" * 65)

    if errors:
        print("\nFailed tests:")
        for name, err in errors:
            print(f"  ✗ {name}: {err}")
        sys.exit(1)
    else:
        print("\n✅ All tests passed successfully!")
        sys.exit(0)
