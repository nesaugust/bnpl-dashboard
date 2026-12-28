"""Train and evaluate the BNPL default model.

Run from the repository root:
    python -m bnpl.train
"""

import json
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from bnpl.data import (
    NUMERIC,
    REPAYMENT_BEHAVIOUR,
    ROOT,
    TARGET,
    build_features,
    load_data,
    validate,
)

SEED = 42
FINAL_MODEL = "XGBoost"
TARGET_RECALL = 0.80  # aim to catch four in five defaults
MODEL_PATH = ROOT / "models" / "bnpl_xgboost.json"
METRICS_PATH = ROOT / "reports" / "metrics.json"
README_PATH = ROOT / "README.md"


def candidates() -> dict:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=4, random_state=SEED
        ),
        "Neural Network": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32), early_stopping=True, random_state=SEED
            ),
        ),
    }


def threshold_for_recall(y: pd.Series, probability: np.ndarray, target: float) -> float:
    """Highest threshold that still catches the target share of defaults."""
    _, recall, thresholds = precision_recall_curve(y, probability)
    return float(thresholds[recall[:-1] >= target].max())


def score(y: pd.Series, probability: np.ndarray, threshold: float) -> dict:
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction).ravel()
    return {
        "threshold": round(threshold, 3),
        "roc_auc": round(roc_auc_score(y, probability), 4),
        "pr_auc": round(average_precision_score(y, probability), 4),
        "accuracy": round(accuracy_score(y, prediction), 4),
        "precision": round(precision_score(y, prediction), 4),
        "recall": round(recall_score(y, prediction), 4),
        "f1": round(f1_score(y, prediction), 4),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        },
    }


def results_markdown(report: dict) -> str:
    lines = [
        "| Model | ROC-AUC (5-fold mean ± SD) |",
        "|---|---:|",
    ]
    for name, cv in report["cross_validation"].items():
        label = f"**{name} (used)**" if name == FINAL_MODEL else name
        lines.append(f"| {label} | {cv['mean']:.4f} ± {cv['sd']:.4f} |")
    lines += [
        "",
        f"Held-out test set, {report['test_rows']:,} customers "
        f"({report['default_rate']:.1%} default rate overall):",
        "",
        "| Decision threshold | ROC-AUC | Accuracy | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (("default", "test_default"), ("set for 80% recall", "test_tuned")):
        m = report[key]
        name = f"{m['threshold']:.2f} ({label})"
        lines.append(
            f"| {name} | {m['roc_auc']:.4f} | {m['accuracy']:.3f} | "
            f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |"
        )
    lines += [
        "",
        "Using only information known **before** the first repayment, the same model "
        f"scores {report['application_time_cv_auc']['mean']:.4f} in cross-validation.",
    ]
    return "\n".join(lines)


def update_readme(markdown: str) -> None:
    """Refresh the results block so the README cannot drift from the model."""
    text = README_PATH.read_text(encoding="utf-8")
    block = f"<!-- RESULTS:START -->\n{markdown}\n<!-- RESULTS:END -->"
    text = re.sub(
        r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", lambda _: block, text, flags=re.S
    )
    README_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    df = load_data()
    checks = validate(df)
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise SystemExit("Data validation failed; model was not trained.")

    X, y = build_features(df), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # Models are compared on training folds only; the test set is used once, below.
    cross_validation = {}
    for name, model in candidates().items():
        auc = cross_val_score(model, X_train, y_train, cv=folds, scoring="roc_auc")
        cross_validation[name] = {
            "mean": round(auc.mean(), 4), "sd": round(auc.std(), 4)
        }
        print(f"{name:20s} {auc.mean():.4f} ± {auc.std():.4f}")
    cross_validation = dict(
        sorted(cross_validation.items(), key=lambda item: -item[1]["mean"])
    )

    before_repayment = [c for c in NUMERIC if c not in REPAYMENT_BEHAVIOUR]
    application_auc = cross_val_score(
        candidates()[FINAL_MODEL],
        build_features(df.loc[X_train.index], before_repayment),
        y_train, cv=folds, scoring="roc_auc",
    )

    out_of_fold = cross_val_predict(
        candidates()[FINAL_MODEL], X_train, y_train, cv=folds, method="predict_proba"
    )[:, 1]
    threshold = threshold_for_recall(y_train, out_of_fold, TARGET_RECALL)

    model = candidates()[FINAL_MODEL].fit(X_train, y_train)
    probability = model.predict_proba(X_test)[:, 1]
    report = {
        "rows": len(df),
        "test_rows": len(X_test),
        "default_rate": round(float(y.mean()), 4),
        "final_model": FINAL_MODEL,
        "features": list(X.columns),
        "cross_validation": cross_validation,
        "application_time_cv_auc": {
            "mean": round(application_auc.mean(), 4), "sd": round(application_auc.std(), 4)
        },
        "test_default": score(y_test, probability, 0.5),
        "test_tuned": score(y_test, probability, threshold),
        "validation": checks,
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.parent.mkdir(exist_ok=True)
    model.save_model(MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    update_readme(results_markdown(report))
    print(json.dumps(report["test_tuned"], indent=2))


if __name__ == "__main__":
    main()
