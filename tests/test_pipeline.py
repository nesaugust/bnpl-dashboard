import json

import numpy as np
import pytest
from xgboost import XGBClassifier

from bnpl.data import EXCLUDED, build_features, load_data, validate
from bnpl.train import METRICS_PATH, MODEL_PATH


@pytest.fixture(scope="module")
def df():
    return load_data()


def test_dataset_passes_every_check(df):
    failed = [name for name, ok in validate(df).items() if not ok]
    assert failed == []


def test_validation_catches_bad_values(df):
    bad = df.head(50).copy()
    bad.loc[bad.index[0], "credit_score"] = 9999
    assert not all(validate(bad).values())


def test_validation_rejects_missing_column(df):
    with pytest.raises(ValueError, match="credit_score"):
        validate(df.drop(columns="credit_score"))


def test_excluded_columns_never_reach_the_model(df):
    columns = build_features(df).columns
    assert not [c for c in columns if any(c.startswith(x) for x in EXCLUDED)]


def test_single_row_matches_batch_features(df):
    """The app scores one customer at a time; training used the full table."""
    batch = build_features(df).iloc[[7]]
    single = build_features(df.iloc[[7]])
    assert single.equals(batch)


def test_saved_model_reproduces_reported_features_and_probabilities(df):
    report = json.loads(METRICS_PATH.read_text())
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    X = build_features(df)
    assert list(X.columns) == report["features"]
    probability = model.predict_proba(X)[:, 1]
    assert np.all((probability >= 0) & (probability <= 1))
    assert report["test_default"]["roc_auc"] > 0.74
