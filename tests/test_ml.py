
import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733

def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_rejects_unknown_value():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])
        
def test_scaler_fits_training_rows_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    a, b, c, d, scaler = ml_utils.split_and_scale(X, y)

    X_train, X_test, y_train, y_test = train.train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    assert len(a) == 30
    assert len(b) == 10
    assert sum(d) == 3
    assert list(scaler.mean_) == pytest.approx(
        __import__("numpy").array(X_train).mean(axis=0)
    )
    
def test_confusion_counts():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)
    
def test_precision_recall():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    precision, recall = ml_utils.precision_recall(y_true, y_pred)

    assert precision == pytest.approx(0.667, abs=0.001)
    assert recall == pytest.approx(0.5)


def test_precision_recall_zero_division():
    y_true = [1, 1, 0]
    y_pred = [0, 0, 0]

    assert ml_utils.precision_recall(y_true, y_pred) == (0.0, 0.0)
    
def test_f1_score():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572


def test_f1_zero_values():
    assert ml_utils.f1(0.0, 0.0) == 0.0


def test_threshold_multiple_probabilities():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]


def test_clean_text_collapses_whitespace():
    assert tickets.clean_text("  INTERNET   NOT   WORKING  ") == "internet not working"


def test_confusion_counts_all_correct_predictions():
    assert ml_utils.confusion_counts([0, 0, 1, 1], [0, 0, 1, 1]) == (2, 0, 0, 2)