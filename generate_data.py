"""Synthetic Educational Dataset Generator for Student Pass/Fail Prediction System.

This script generates synthetic, realistic educational demonstration data
modeling the relationship between three student performance indicators
(Study_Hours, Attendance_Percentage, Previous_Marks) and examination outcome (Result: 0=FAIL, 1=PASS).

DISCLOSURE AND TRANSPARENCY STATEMENT:
--------------------------------------
All records produced by this script are entirely SYNTHETIC and generated strictly
for academic demonstration, machine learning education, and curriculum projects.
They DO NOT represent actual student performance, real academic institutions,
or verified empirical records. Academic performance in the real world is multifactorial
and cannot be determined solely by synthetic logistic formulas.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_PATH = ROOT / "student_pass_fail_dataset.csv"

# Configuration constants
DEFAULT_NUM_RECORDS = 3500  # >= 3,200 as required
DEFAULT_RANDOM_SEED = 42

# Physical boundary constraints
MIN_HOURS = 0.0
MAX_HOURS = 12.0
MIN_ATTENDANCE = 0.0
MAX_ATTENDANCE = 100.0
MIN_MARKS = 0.0
MAX_MARKS = 100.0


def generate_dataset(
    n_samples: int = DEFAULT_NUM_RECORDS,
    random_seed: int = DEFAULT_RANDOM_SEED,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Generate synthetic student records with realistic probabilistic PASS/FAIL outcomes.

    The data generation uses a latent academic capability factor coupled with realistic
    educational variability, followed by a logistic response function with Gaussian disturbance:
        z = beta_0 + beta_1 * Study_Hours + beta_2 * Attendance + beta_3 * Previous_Marks + epsilon
        p(PASS) = 1 / (1 + exp(-z))
        Result ~ Bernoulli(p(PASS))

    This guarantees:
    1. Realistic overlap between PASS and FAIL students (no trivial step function).
    2. Plausible positive correlations among study habits and historical performance.
    3. Proper class representation with ~60% PASS and ~40% FAIL.

    Args:
        n_samples: Total number of student records to generate (default: 3500).
        random_seed: Random seed for deterministic reproducibility (default: 42).
        output_path: Destination filepath for the CSV dataset.

    Returns:
        pd.DataFrame containing columns: Student_ID, Study_Hours, Attendance_Percentage,
        Previous_Marks, Result.
    """
    rng = np.random.default_rng(random_seed)

    # Latent academic preparedness / consistency factor (standard normal)
    latent_factor = rng.normal(loc=0.0, scale=1.0, size=n_samples)

    # 1. Study Hours (mean ~ 5.3 hours, standard deviation ~ 2.4, bounded in [0.0, 12.0])
    raw_hours = 5.3 + (1.9 * latent_factor) + rng.normal(loc=0.0, scale=1.3, size=n_samples)
    study_hours = np.clip(raw_hours, MIN_HOURS, MAX_HOURS)

    # 2. Attendance Percentage (mean ~ 73%, standard deviation ~ 14%, bounded in [0.0, 100.0])
    raw_attendance = 73.0 + (11.5 * latent_factor) + rng.normal(loc=0.0, scale=7.5, size=n_samples)
    attendance = np.clip(raw_attendance, MIN_ATTENDANCE, MAX_ATTENDANCE)

    # 3. Previous Examination Marks (mean ~ 63, standard deviation ~ 16, bounded in [0.0, 100.0])
    raw_marks = 63.0 + (13.5 * latent_factor) + rng.normal(loc=0.0, scale=8.5, size=n_samples)
    previous_marks = np.clip(raw_marks, MIN_MARKS, MAX_MARKS)

    # Latent logit calculation for logistic probability:
    # Baseline intercept: -7.60
    # Coefficients:
    #   Study_Hours: +0.40 per daily hour
    #   Attendance_Percentage: +0.046 per percentage point
    #   Previous_Marks: +0.052 per mark point
    # Gaussian noise epsilon: captures unobserved external factors (exam stress, sleep, question luck)
    epsilon = rng.normal(loc=0.0, scale=0.72, size=n_samples)
    z = (
        -7.60
        + (0.40 * study_hours)
        + (0.046 * attendance)
        + (0.052 * previous_marks)
        + epsilon
    )

    # Sigmoid function maps logit to passing probability in (0, 1)
    prob_pass = 1.0 / (1.0 + np.exp(-z))

    # Probabilistic classification outcome via Bernoulli trial
    result = (rng.random(size=n_samples) < prob_pass).astype(int)

    # Construct clean structured DataFrame
    df = pd.DataFrame({
        "Student_ID": [f"STU{i:04d}" for i in range(1, n_samples + 1)],
        "Study_Hours": np.round(study_hours, 2),
        "Attendance_Percentage": np.round(attendance, 2),
        "Previous_Marks": np.round(previous_marks, 2),
        "Result": result,
    })

    # Validate output integrity
    assert len(df) == n_samples, f"Sample count mismatch: {len(df)} != {n_samples}"
    assert df["Result"].isin([0, 1]).all(), "Target variable contains non-binary values"
    assert df["Study_Hours"].between(MIN_HOURS, MAX_HOURS).all(), "Study_Hours out of bounds"
    assert df["Attendance_Percentage"].between(MIN_ATTENDANCE, MAX_ATTENDANCE).all(), "Attendance out of bounds"
    assert df["Previous_Marks"].between(MIN_MARKS, MAX_MARKS).all(), "Previous_Marks out of bounds"
    assert df.isna().sum().sum() == 0, "Null values detected in generated data"
    assert df.duplicated(subset=["Student_ID"]).sum() == 0, "Duplicate Student_IDs detected"

    # Persist dataset to CSV
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"✅ Successfully generated {len(df):,} synthetic student records.")
    print(f"📁 Destination: {output_path.resolve()}")
    pass_count = int((df['Result'] == 1).sum())
    fail_count = int((df['Result'] == 0).sum())
    print(f"📊 Class Distribution: PASS = {pass_count:,} ({pass_count/len(df)*100:.1f}%), FAIL = {fail_count:,} ({fail_count/len(df)*100:.1f}%)")

    return df


def parse_args():
    """Parse command line arguments for dataset generation."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic student pass/fail dataset for Logistic Regression."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_NUM_RECORDS,
        help=f"Number of student records to generate (default: {DEFAULT_NUM_RECORDS}, min: 3200)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed for deterministic reproducibility (default: {DEFAULT_RANDOM_SEED})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output CSV destination filepath",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_dataset(
        n_samples=args.samples,
        random_seed=args.seed,
        output_path=Path(args.output),
    )
