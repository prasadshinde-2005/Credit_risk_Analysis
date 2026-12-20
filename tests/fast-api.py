import pytest
import joblib
import dagshub

from unittest.mock import patch
from fastapi.testclient import TestClient


# Prevent DagsHub authentication during import
with patch.object(dagshub, "init"):
    from app import app


# Load local model for API testing
@pytest.fixture(scope="module")
def client():

    model = joblib.load("models/final_XGBoost.pkl")

    with patch("app.load_model", return_value=model):

        with TestClient(app) as test_client:

            yield test_client


# Sample input data
@pytest.fixture
def sample_data():

    return {

        "person_age": 25,
        "person_income": 50000,
        "person_home_ownership": "RENT",
        "person_emp_length": 3,
        "loan_intent": "EDUCATION",
        "loan_grade": "B",
        "loan_amnt": 10000,
        "loan_int_rate": 11.5,
        "loan_percent_income": 0.20,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 4

    }


# Test 1 - Home endpoint
def test_home(client):

    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


# Test 2 - Health endpoint
def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


# Test 3 - Prediction endpoint
def test_prediction(client, sample_data):

    response = client.post(
        "/predict",
        json=sample_data
    )

    assert response.status_code == 200

    result = response.json()

    assert "prediction" in result
    assert "risk_category" in result
    assert "risk_score" in result
    assert "threshold" in result


# Test 4 - Prediction values
def test_prediction_values(client, sample_data):

    response = client.post(
        "/predict",
        json=sample_data
    )

    result = response.json()

    assert result["prediction"] in [0, 1]

    assert result["risk_category"] in [
        "Low Risk",
        "High Risk"
    ]

    assert 0 <= result["risk_score"] <= 1

    assert 0 < result["threshold"] < 1


# Test 5 - Invalid age
def test_invalid_age(client, sample_data):

    sample_data["person_age"] = 15

    response = client.post(
        "/predict",
        json=sample_data
    )

    assert response.status_code == 422


# Test 6 - Negative income
def test_negative_income(client, sample_data):

    sample_data["person_income"] = -50000

    response = client.post(
        "/predict",
        json=sample_data
    )

    assert response.status_code == 422


# Test 7 - Missing feature
def test_missing_feature(client, sample_data):

    del sample_data["loan_amnt"]

    response = client.post(
        "/predict",
        json=sample_data
    )

    assert response.status_code == 422


# Test 8 - Empty input
def test_empty_input(client):

    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


# Test 9 - Invalid data type
def test_invalid_data_type(client, sample_data):

    sample_data["person_age"] = "hello"

    response = client.post(
        "/predict",
        json=sample_data
    )

    assert response.status_code == 422


# Test 10 - Invalid loan amount
def test_negative_loan(client, sample_data):

    sample_data["loan_amnt"] = -10000

    response = client.post(
        "/predict",
        json=sample_data
    )

    assert response.status_code == 422


# Test 11 - Check risk category mapping
def test_risk_category(client, sample_data):

    response = client.post(
        "/predict",
        json=sample_data
    )

    result = response.json()

    if result["prediction"] == 1:

        assert result["risk_category"] == "High Risk"

    else:

        assert result["risk_category"] == "Low Risk"


# Test 12 - Static files
def test_static_files(client):

    css_response = client.get("/static/style.css")

    js_response = client.get("/static/script.js")

    assert css_response.status_code == 200
    assert js_response.status_code == 200