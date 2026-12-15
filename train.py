
# AI-assisted (ChatGPT), checked by me.
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from prep import load_raw, clean_customers


# 1. Feature definitions
NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]

CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


# 2. Split data into training and testing rows
def split_data(df, features=FEATURES):
    X = df[features]
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42,
    )


# 3. Build preprocessing and model pipeline
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


# 4. Evaluate model predictions
def evaluate(pipe, X_test, y_test):
    predictions = pipe.predict(X_test)

    return {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "precision": round(
            precision_score(y_test, predictions, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, predictions, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, predictions, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
    }


# 5. Compare performance across customer groups
def group_report(y_true, y_pred, groups):
    results = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups),
    })

    rows = []

    for group_name, group in results.groupby("group", sort=True):
        actual = group["actual"]
        predicted = group["predicted"]

        churners = int((actual == 1).sum())
        true_positives = int(
            ((actual == 1) & (predicted == 1)).sum()
        )

        recall = (
            true_positives / churners
            if churners > 0 else 0.0
        )

        rows.append({
            "group": group_name,
            "customers": len(group),
            "actual_churn_pct": round(actual.mean() * 100, 1),
            "predicted_churn_pct": round(predicted.mean() * 100, 1),
            "recall": round(recall, 3),
        })

    return pd.DataFrame(rows).set_index("group")


# 6. Main execution
def main():
    raw = load_raw("data/customers.csv")
    df = clean_customers(raw)

    X_train, X_test, y_train, y_test = split_data(df)

    print(f"Train rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),
        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42,
        ),
    }

    results = {}
    fitted_models = {}

    # Train and evaluate all four models
    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        results[name] = evaluate(pipe, X_test, y_test)
        fitted_models[name] = pipe

        print(f"{name}: {results[name]}")

    # Five-fold cross-validation on training rows only
    balanced_pipe = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    cv_scores = cross_val_score(
        balanced_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
    )

    print(
        f"Balanced Logistic CV F1: "
        f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}"
    )

    # Leakage experiment: add final_bill_raised
    leakage_categorical = CATEGORICAL + ["final_bill_raised"]
    leakage_features = NUMERIC + leakage_categorical

    X_train_leak, X_test_leak, y_train_leak, y_test_leak = (
        split_data(df, features=leakage_features)
    )

    leakage_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        categorical=leakage_categorical,
    )

    leakage_pipe.fit(X_train_leak, y_train_leak)
    results["leakage"] = evaluate(
        leakage_pipe, X_test_leak, y_test_leak
    )

    print(f"leakage: {results['leakage']}")

    # Fairness report for balanced logistic regression
    balanced_predictions = fitted_models[
        "logistic_balanced"
    ].predict(X_test)

    groups = df.loc[X_test.index, "area_type"]

    print("\nFairness report:")
    print(group_report(y_test, balanced_predictions, groups))

    # Save all five model results
    output_dir = Path("out")
    output_dir.mkdir(exist_ok=True)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nSaved results to out/metrics.json")


if __name__ == "__main__":
    main()
