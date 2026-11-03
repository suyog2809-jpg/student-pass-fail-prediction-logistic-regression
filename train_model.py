"""Model Training Pipeline for Student Pass/Fail Prediction System.

This script executes the complete end-to-end Machine Learning training workflow:
1. Loads and validates the student pass/fail dataset using modular preprocessing.
2. Isolates exactly THREE independent variables: Study_Hours, Attendance_Percentage, Previous_Marks.
3. Isolates ONE binary dependent target: Result (0=FAIL, 1=PASS).
4. Performs an 80/20 train-test split with stratified sampling (stratify=y) and fixed random seed (42).
5. Fits a Scikit-learn Pipeline with StandardScaler and LogisticRegression (preventing data leakage).
6. Generates predictions and probability estimates on the held-out test split.
7. Computes comprehensive classification evaluation metrics:
   Accuracy, Precision, Recall, F1 Score, ROC-AUC, Log Loss, and Confusion Matrix.
8. Serializes all artifacts to the artifacts/ directory:
   - logistic_regression_model.pkl (serialized Pipeline)
   - model_metadata.json (model coefficients, parameters, and evaluation metrics)
   - test_results.csv (held-out test set predictions, probabilities, and correctness flags)
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split

from utils.data_preprocessing import (
    load_and_clean,
    create_classification_pipeline,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "student_pass_fail_dataset.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "logistic_regression_model.pkl"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
TEST_RESULTS_PATH = ARTIFACTS_DIR / "test_results.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
DEFAULT_THRESHOLD = 0.50


def train():
    """Execute data ingestion, preprocessing, training, evaluation, and artifact serialization."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Ensure dataset exists or generate it
    if not DATA_PATH.exists():
        print(f"Dataset not found at {DATA_PATH}. Generating synthetic dataset...")
        from generate_data import generate_dataset
        generate_dataset(output_path=DATA_PATH)

    # Step 2: Load and preprocess data via modular preprocessor
    print(f"Loading and preprocessing data from {DATA_PATH}...")
    df, audit = load_and_clean(DATA_PATH)
    print(f"Loaded {audit['rows_final']:,} valid records ({audit['rows_removed']} invalid records removed).")

    # Step 3: Feature separation - Exactly THREE independent features and ONE binary target
    X = df[FEATURE_COLUMNS]  # Shape (N, 3)
    y = df[TARGET_COLUMN]    # Shape (N,)

    # Step 4: 80% Training, 20% Testing Split with Stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Step 5 & 6: Fit Classification Pipeline (StandardScaler + LogisticRegression)
    print("Training Logistic Regression Pipeline (StandardScaler + LogisticRegression)...")
    pipeline = create_classification_pipeline(random_state=RANDOM_STATE)
    pipeline.fit(X_train, y_train)

    # Step 7: Generate predictions & probability estimates on held-out test split
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)
    prob_fail = y_proba[:, 0]
    prob_pass = y_proba[:, 1]

    # Step 8: Calculate comprehensive classification metrics
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, prob_pass))
    loss = float(log_loss(y_test, y_proba))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    report_dict = classification_report(
        y_test, y_pred, target_names=["FAIL (0)", "PASS (1)"], output_dict=True, zero_division=0
    )

    # ROC curve points
    fpr, tpr, roc_thresh = roc_curve(y_test, prob_pass)
    # PR curve points
    pr_precision, pr_recall, pr_thresh = precision_recall_curve(y_test, prob_pass)

    # Extract pipeline parameters for explainability
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["classifier"]

    coefficients = {
        FEATURE_COLUMNS[i]: float(classifier.coef_[0][i])
        for i in range(len(FEATURE_COLUMNS))
    }
    intercept = float(classifier.intercept_[0])

    scaler_means = {
        FEATURE_COLUMNS[i]: float(scaler.mean_[i])
        for i in range(len(FEATURE_COLUMNS))
    }
    scaler_scales = {
        FEATURE_COLUMNS[i]: float(scaler.scale_[i])
        for i in range(len(FEATURE_COLUMNS))
    }

    print("-" * 65)
    print("LOGISTIC REGRESSION TRAINING & EVALUATION SUMMARY")
    print("-" * 65)
    print(f"Algorithm            : Logistic Regression (Binary Classification)")
    print(f"Pipeline Architecture: StandardScaler -> LogisticRegression(solver='lbfgs')")
    print(f"Features (3)         : {FEATURE_COLUMNS}")
    print(f"Target Variable      : {TARGET_COLUMN} (0=FAIL, 1=PASS)")
    print(f"Total Dataset Size   : {len(df):,} records")
    print(f"Training Split (80%) : {len(X_train):,} records (Stratified)")
    print(f"Testing Split (20%)  : {len(X_test):,} records (Stratified)")
    print(f"Random Seed          : {RANDOM_STATE}")
    print(f"Learned Intercept    : {intercept:.4f}")
    for feat, coef in coefficients.items():
        print(f"Learned Weight ({feat:21s}): {coef:+.4f} (Odds Ratio: {np.exp(coef):.4f})")
    print("-" * 65)
    print(f"Accuracy             : {acc:.4f} ({acc*100:.2f}%)")
    print(f"Precision            : {prec:.4f} ({prec*100:.2f}%)")
    print(f"Recall (Sensitivity) : {rec:.4f} ({rec*100:.2f}%)")
    print(f"Specificity (TNR)    : {specificity:.4f} ({specificity*100:.2f}%)")
    print(f"F1 Score             : {f1:.4f}")
    print(f"ROC-AUC Score        : {roc_auc:.4f}")
    print(f"Log Loss (Cross-Ent) : {loss:.4f}")
    print(f"Confusion Matrix     : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("-" * 65)

    # Step 9: Serialize trained pipeline with Joblib
    joblib.dump(pipeline, MODEL_PATH)
    print(f"✅ Saved trained Pipeline artifact to: {MODEL_PATH}")

    # Step 10: Serialize metadata JSON
    metadata = {
        "project_title": "Student Pass/Fail Prediction System Using Logistic Regression",
        "algorithm": "Logistic Regression",
        "model_type": "Binary Classification",
        "framework": "Scikit-learn",
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "total_records": len(df),
        "train_records": len(X_train),
        "test_records": len(X_test),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratified": True,
        "default_threshold": DEFAULT_THRESHOLD,
        "intercept": intercept,
        "coefficients": coefficients,
        "scaler_means": scaler_means,
        "scaler_scales": scaler_scales,
        "metrics": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "log_loss": loss,
            "specificity": specificity,
            "confusion_matrix": {
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            },
            "classification_report": report_dict,
        },
        "roc_curve": {
            "fpr": [round(float(v), 5) for v in fpr],
            "tpr": [round(float(v), 5) for v in tpr],
            "thresholds": [round(float(v), 5) for v in roc_thresh],
        },
        "precision_recall_curve": {
            "precision": [round(float(v), 5) for v in pr_precision],
            "recall": [round(float(v), 5) for v in pr_recall],
            "thresholds": [round(float(v), 5) for v in pr_thresh],
        },
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"✅ Saved model metadata to: {METADATA_PATH}")

    # Step 11: Save test predictions and diagnostic details to CSV
    test_student_ids = df.loc[X_test.index, "Student_ID"].values
    confidence = np.maximum(prob_pass, prob_fail)
    is_correct = (y_pred == y_test.values).astype(int)

    test_results_df = pd.DataFrame({
        "Student_ID": test_student_ids,
        "Study_Hours": X_test["Study_Hours"].values,
        "Attendance_Percentage": X_test["Attendance_Percentage"].values,
        "Previous_Marks": X_test["Previous_Marks"].values,
        "Actual_Result": y_test.values,
        "Predicted_Result": y_pred,
        "Prob_Pass": np.round(prob_pass, 4),
        "Prob_Fail": np.round(prob_fail, 4),
        "Classification_Confidence": np.round(confidence, 4),
        "Is_Correct": is_correct,
    })

    test_results_df.to_csv(TEST_RESULTS_PATH, index=False)
    print(f"✅ Saved test predictions ({len(test_results_df):,} rows) to: {TEST_RESULTS_PATH}")

    return pipeline, metadata, test_results_df


if __name__ == "__main__":
    train()
