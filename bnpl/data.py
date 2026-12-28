"""Load, validate and transform the BNPL dataset.

`build_features` is used by both training and the Streamlit app, so a customer
entered in the dashboard is prepared exactly like the training data.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "BNPL_dataset.csv"
TARGET = "default_flag"

NUMERIC = [
    "monthly_income",
    "credit_score",
    "purchase_amount",
    "bnpl_installments",
    "repayment_delay_days",
    "missed_payments",
    "app_usage_frequency",
    "debt_to_income_ratio",
]
# Known only once a customer has started repaying.
REPAYMENT_BEHAVIOUR = ["repayment_delay_days", "missed_payments"]

# First level of each list is the baseline that one-hot encoding drops.
CATEGORIES = {
    "employment_type": ["Salaried", "Self-Employed", "Student", "Unemployed"],
    "product_category": ["Beauty", "Electronics", "Fashion", "Home", "Sports"],
}

# Columns left out of the model, and why.
EXCLUDED = {
    "user_id": "identifier",
    "transaction_date": "no business meaning as day/month/year numbers",
    "risk_score": "exact formula of credit_score, missed_payments and repayment_delay_days",
    "customer_segment": "a label derived from other risk fields",
    "age": "protected attribute; removing it does not reduce ROC-AUC",
    "location": "country proxy; removing it does not reduce ROC-AUC",
}

RANGES = {
    "age": (18, 100),
    "monthly_income": (1, None),
    "credit_score": (300, 850),
    "purchase_amount": (0, None),
    "bnpl_installments": (1, 24),
    "repayment_delay_days": (0, None),
    "missed_payments": (0, None),
    "debt_to_income_ratio": (0, None),
}


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def expected_risk_score(df: pd.DataFrame) -> pd.Series:
    """Formula recovered from the data; it reproduces `risk_score` exactly."""
    score = (
        340
        - 0.4 * df["credit_score"]
        + 20 * df["missed_payments"]
        + 2 * df["repayment_delay_days"]
    )
    return score.clip(lower=0)


def validate(df: pd.DataFrame) -> dict[str, bool]:
    """Return every data-quality check with a pass/fail result."""
    required = {TARGET, *NUMERIC, *CATEGORIES, *EXCLUDED}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    dti = df["purchase_amount"] / df["monthly_income"]
    checks = {
        "no missing values": not df.isna().any().any(),
        "user_id is unique": df["user_id"].is_unique,
        "target is 0 or 1": df[TARGET].isin([0, 1]).all(),
        "transaction dates parse": pd.to_datetime(
            df["transaction_date"], errors="coerce"
        ).notna().all(),
        "debt_to_income_ratio = purchase_amount / monthly_income": (
            (df["debt_to_income_ratio"] - dti).abs().max() < 1e-6
        ),
        "risk_score matches its formula": (
            (df["risk_score"] - expected_risk_score(df)).abs().max() < 1e-6
        ),
    }
    for column, levels in CATEGORIES.items():
        checks[f"{column} has only known categories"] = df[column].isin(levels).all()
    for column, (low, high) in RANGES.items():
        in_range = df[column].ge(low)
        if high is not None:
            in_range &= df[column].le(high)
        checks[f"{column} is within {low} to {high or 'any'}"] = in_range.all()
    return {name: bool(ok) for name, ok in checks.items()}


def build_features(df: pd.DataFrame, numeric: list[str] = NUMERIC) -> pd.DataFrame:
    """Select model inputs and one-hot encode categories in a fixed column order."""
    features = df[numeric].astype(float).copy()
    for column, levels in CATEGORIES.items():
        for level in levels[1:]:
            features[f"{column}_{level}"] = (df[column] == level).astype(float)
    return features
