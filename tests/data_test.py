import pandas as pd
import pytest


# Load processed data
@pytest.fixture(scope="module")
def load_data():

    x_train = pd.read_csv("data/processed/x_train.csv")
    x_test = pd.read_csv("data/processed/x_test.csv")

    y_train = pd.read_csv(
        "data/processed/y_train.csv"
    )["loan_status"]

    y_test = pd.read_csv(
        "data/processed/y_test.csv"
    )["loan_status"]

    return x_train, x_test, y_train, y_test


# Test 1 - Dataset should not be empty
def test_data_not_empty(load_data):

    x_train, x_test, y_train, y_test = load_data

    assert not x_train.empty
    assert not x_test.empty
    assert not y_train.empty
    assert not y_test.empty


# Test 2 - Check feature columns
def test_feature_columns(load_data):

    x_train, x_test, _, _ = load_data

    expected_columns = {
        "person_age",
        "person_income",
        "person_home_ownership",
        "person_emp_length",
        "loan_intent",
        "loan_grade",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_default_on_file",
        "cb_person_cred_hist_length"
    }

    assert set(x_train.columns) == expected_columns
    assert set(x_test.columns) == expected_columns


# Test 3 - Check target values
def test_target_values(load_data):

    _, _, y_train, y_test = load_data

    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}


# Test 4 - Check feature and target length
def test_data_length(load_data):

    x_train, x_test, y_train, y_test = load_data

    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)


# Test 5 - Check age range
def test_age_range(load_data):

    x_train, x_test, _, _ = load_data

    assert x_train["person_age"].between(18, 100).all()
    assert x_test["person_age"].between(18, 100).all()


# Test 6 - Check income
def test_income(load_data):

    x_train, x_test, _, _ = load_data

    assert (x_train["person_income"] > 0).all()
    assert (x_test["person_income"] > 0).all()


# Test 7 - Check loan amount
def test_loan_amount(load_data):

    x_train, x_test, _, _ = load_data

    assert (x_train["loan_amnt"] > 0).all()
    assert (x_test["loan_amnt"] > 0).all()


# Test 8 - Check missing target values
def test_missing_target(load_data):

    _, _, y_train, y_test = load_data

    assert y_train.isnull().sum() == 0
    assert y_test.isnull().sum() == 0


# Test 9 - Check class distribution
def test_class_distribution(load_data):

    _, _, y_train, y_test = load_data

    train_ratio = y_train.mean()
    test_ratio = y_test.mean()

    assert abs(train_ratio - test_ratio) < 0.02


# Test 10 - Check target leakage
def test_target_leakage(load_data):

    x_train, x_test, _, _ = load_data

    assert "loan_status" not in x_train.columns
    assert "loan_status" not in x_test.columns


# Test 11 - Check duplicate records
def test_duplicate_records(load_data):

    x_train, x_test, y_train, y_test = load_data

    train = x_train.assign(loan_status=y_train)
    test = x_test.assign(loan_status=y_test)

    complete_data = pd.concat(
        [train, test],
        ignore_index=True
    )

    assert complete_data.duplicated().sum() == 0


# Test 12 - Check categorical values
def test_categorical_values(load_data):

    x_train, x_test, _, _ = load_data

    allowed_values = {

        "person_home_ownership": {
            "RENT", "OWN", "MORTGAGE", "OTHER"
        },

        "loan_grade": {
            "A", "B", "C", "D", "E", "F", "G"
        },

        "loan_intent": {
            "EDUCATION",
            "MEDICAL",
            "PERSONAL",
            "VENTURE",
            "HOMEIMPROVEMENT",
            "DEBTCONSOLIDATION"
        },

        "cb_person_default_on_file": {"Y", "N"}
    }

    for column, values in allowed_values.items():

        assert x_train[column].dropna().isin(values).all()
        assert x_test[column].dropna().isin(values).all()