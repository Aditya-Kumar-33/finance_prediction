# Responsibilities:
#  - Load CSV data
#  - Clean and coerce column types
#  - Generate rule-based health labels ("good", "ok", "at_risk")
#  - Split into train / validation / test sets

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from config import RANDOM_SEED, CLASSES


# ------------------------- FEATURE SETUP -------------------------

# Numerical features (direct input into model)
NUMERIC_COLS = [
    "age",
    "monthly_income_usd",
    "monthly_expenses_usd",
    "savings_usd",
    "loan_amount_usd",
    "loan_term_months",
    "monthly_emi_usd",
    "loan_interest_rate_pct",
    "credit_score",
    "savings_to_income_ratio",
    # engineered features
    "spend_ratio",
    "dti_norm"
]

# Categorical features
CATEGORICAL_COLS = [
    "education_level",
    "employment_status",
    "has_loan",
    "loan_type",
    "region"
]

# Short free-text column (optional)
TEXT_COL = "job_title"

# Columns to drop 
DROP_COLS = ["user_id", "record_date", "gender"]


# ------------------------- CLEANING -------------------------

def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure each column has a consistent type (numeric, string, datetime)."""

    # Convert numeric fields to floats (invalid → NaN)
    for c in [
        "age", "monthly_income_usd", "monthly_expenses_usd", "savings_usd",
        "loan_amount_usd", "loan_term_months", "monthly_emi_usd",
        "loan_interest_rate_pct", "debt_to_income_ratio",
        "credit_score", "savings_to_income_ratio"
    ]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Convert categorical/text fields to string, fill missing with "Unknown"
    for c in ["education_level", "employment_status", "job_title",
              "has_loan", "loan_type", "region"]:
        if c in df.columns:
            df[c] = df[c].astype(str).fillna("Unknown")

    return df


# ------------------------- FEATURE ENGINEERING -------------------------

def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive useful financial ratios and handle missing values."""

    eps = 1e-6  # to avoid division by zero

    # Spending ratio = expenses / income (capped at 2 for stability)
    df["spend_ratio"] = (df["monthly_expenses_usd"] / (df["monthly_income_usd"] + eps)).clip(0, 2)

    # Normalize debt-to-income ratio (handles % vs ratio inconsistencies)
    if "debt_to_income_ratio" in df.columns:
        dti = df["debt_to_income_ratio"].copy()
        dti = np.where(dti > 2, dti / 100.0, dti)  # e.g. "94" → 0.94
        df["dti_norm"] = pd.Series(dti).fillna(0).clip(0, 2)
    else:
        df["dti_norm"] = 0.0

    # Fix / impute savings-to-income ratio
    if "savings_to_income_ratio" in df.columns:
        mask = df["savings_to_income_ratio"].isna() | (df["savings_to_income_ratio"] <= 0)
        approx = (df["savings_usd"] / (12.0 * (df["monthly_income_usd"] + eps))).clip(0, 10)
        df.loc[mask, "savings_to_income_ratio"] = approx[mask]
    else:
        df["savings_to_income_ratio"] = (df["savings_usd"] / (12.0 * (df["monthly_income_usd"] + eps))).clip(0, 10)

    # Handle missing numeric values (set to 0, safe default in finance context)
    for c in NUMERIC_COLS:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = df[c].fillna(0.0)

    # Handle missing categoricals
    for c in CATEGORICAL_COLS + [TEXT_COL]:
        if c not in df.columns:
            df[c] = "Unknown"
        df[c] = df[c].replace({"nan": "Unknown", "None": "Unknown"}).fillna("Unknown")

    return df


# ------------------------- LABEL CREATION -------------------------

def _rule_based_health_label(row) -> str:
    """
    Rule-based labels for financial health:
      - 'good': strong credit, low spending, healthy savings, safe DTI
      - 'at_risk': poor credit OR overspending OR risky DTI
      - 'ok': everything else
    """

    credit = row["credit_score"]
    spend = row["spend_ratio"]
    savings_ratio = row["savings_to_income_ratio"]
    dti = row["dti_norm"]
    has_loan = str(row["has_loan"]).lower().startswith("y")  # normalize Yes/No

    good = (credit >= 720) and (spend <= 0.6) and (savings_ratio >= 0.20) and (dti <= 0.40)
    risk = (credit < 600) or (spend > 0.9) or (dti > 0.6) or (has_loan and dti > 0.5)

    if good:
        return "good"
    if risk:
        return "at_risk"
    return "ok"


# ------------------------- PIPELINE ENTRY -------------------------

def load_and_prepare(csv_path) -> pd.DataFrame:
    """
    Full preprocessing pipeline:
      - Load dataset
      - Coerce column types
      - Engineer ratios and features
      - Drop irrelevant cols
      - Add health label
      - Return cleaned DataFrame
    """
    df = pd.read_csv(csv_path)
    df = _coerce_types(df)
    df = _engineer_features(df)

    # Drop IDs, dates, and gender
    for c in DROP_COLS:
        if c in df.columns:
            df = df.drop(columns=[c])

    # Generate target labels
    df["health_label"] = df.apply(_rule_based_health_label, axis=1)

    # Keep only features relevant for modeling
    cols = NUMERIC_COLS + CATEGORICAL_COLS + [TEXT_COL, "health_label"]
    df = df[cols].copy()

    return df


def split_train_val_test(df: pd.DataFrame, stratify_col="health_label"):
    """
    Split dataset into:
      - Train (70%)
      - Validation (15%)
      - Test (15%)
    Stratified to preserve class balance.
    """
    # Train vs Temp (70/30 split)
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=RANDOM_SEED, stratify=df[stratify_col]
    )

    # Temp → Validation/Test (50/50)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_df[stratify_col]
    )

    # Reset indices for cleanliness
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )
