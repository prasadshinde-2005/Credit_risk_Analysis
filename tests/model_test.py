import os
import pytest
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


MODEL_PATH = "models/final_XGBoost.pkl"


# Load trained model
@pytest.fixture(scope="module")
def model():

    return joblib.load(MODEL_PATH)


# Load test dataset
@pytest.fixture(scope="module")
def test_dataset():

    x_test = pd.read_csv(
        "data/processed/x_test.csv"
    )

    y_test = pd.read_csv(
        "data/processed/y_test.csv"
    )["loan_status"]

    return x_test, y_test


# Generate predictions once
@pytest.fixture(scope="module")
def predictions(model, test_dataset):

    x_test, y_test = test_dataset

    y_prob = model.predict_proba(x_test)[:, 1]

    threshold = model.risk_threshold

    y_pred = (y_prob >= threshold).astype(int)

    return y_test, y_pred, y_prob


# Test 1 - Model file exists
def test_model_exists():

    assert os.path.exists(MODEL_PATH)


# Test 2 - Model loads successfully
def test_model_loading(model):

    assert model is not None


# Test 3 - Check model pipeline
def test_model_pipeline(model):

    assert isinstance(model, Pipeline)

    assert "preprocessor" in model.named_steps

    assert "classifier" in model.named_steps


# Test 4 - Check model threshold
def test_model_threshold(model):

    assert hasattr(model, "risk_threshold")

    assert 0 < model.risk_threshold < 1


# Test 5 - Prediction shape
def test_prediction_shape(predictions):

    y_test, y_pred, y_prob = predictions

    assert len(y_pred) == len(y_test)

    assert len(y_prob) == len(y_test)


# Test 6 - Prediction classes
def test_prediction_classes(predictions):

    _, y_pred, _ = predictions

    assert set(np.unique(y_pred)).issubset({0, 1})


# Test 7 - Probability range
def test_probability_range(predictions):

    _, _, y_prob = predictions

    assert np.all(y_prob >= 0)

    assert np.all(y_prob <= 1)


# Test 8 - Missing predictions
def test_missing_predictions(predictions):

    _, _, y_prob = predictions

    assert np.isfinite(y_prob).all()


# Test 9 - Model accuracy
def test_model_accuracy(predictions):

    y_test, y_pred, _ = predictions

    accuracy = accuracy_score(y_test, y_pred)

    assert accuracy >= 0.90, f"Low accuracy: {accuracy}"


# Test 10 - Model precision
def test_model_precision(predictions):

    y_test, y_pred, _ = predictions

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    assert precision >= 0.80, f"Low precision: {precision}"


# Test 11 - Model recall
def test_model_recall(predictions):

    y_test, y_pred, _ = predictions

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    assert recall >= 0.75, f"Low recall: {recall}"


# Test 12 - Model F1 score
def test_model_f1_score(predictions):

    y_test, y_pred, _ = predictions

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    assert f1 >= 0.80, f"Low F1 score: {f1}"


# Test 13 - ROC-AUC
def test_model_roc_auc(predictions):

    y_test, _, y_prob = predictions

    roc_auc = roc_auc_score(y_test, y_prob)

    assert roc_auc >= 0.85, f"Low ROC-AUC: {roc_auc}"


# Test 14 - Average precision
def test_average_precision(predictions):

    y_test, _, y_prob = predictions

    ap_score = average_precision_score(
        y_test,
        y_prob
    )

    assert ap_score >= 0.80, f"Low AP score: {ap_score}"


# Test 15 - Prediction consistency
def test_prediction_consistency(model, test_dataset):

    x_test, _ = test_dataset

    sample = x_test.iloc[:10]

    prediction_1 = model.predict_proba(sample)

    prediction_2 = model.predict_proba(sample)

    np.testing.assert_allclose(
        prediction_1,
        prediction_2
    )


# Test 16 - Missing value handling
def test_missing_value_handling(model, test_dataset):

    x_test, _ = test_dataset

    sample = x_test.iloc[:5].copy()

    sample["loan_int_rate"] = np.nan

    predictions = model.predict_proba(sample)

    assert np.isfinite(predictions).all()


# Test 17 - Unknown category handling
def test_unknown_category(model, test_dataset):

    x_test, _ = test_dataset

    sample = x_test.iloc[:5].copy()

    sample["loan_intent"] = "UNKNOWN_CATEGORY"

    predictions = model.predict_proba(sample)

    assert np.isfinite(predictions).all()


# Test 18 - Probability sum
def test_probability_sum(model, test_dataset):

    x_test, _ = test_dataset

    probabilities = model.predict_proba(x_test.iloc[:20])

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )