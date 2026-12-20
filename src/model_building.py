import os
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

import yaml

with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

THRESHOLD = params["decision"]["threshold"]

# Configuration
PROCESSED_DATA_PATH = "data/processed"
MODEL_PATH = "models"

# Load training data
def load_data():

    try:
        x_train = pd.read_csv(
            os.path.join(PROCESSED_DATA_PATH, "x_train.csv")
        )

        y_train = pd.read_csv(
            os.path.join(PROCESSED_DATA_PATH, "y_train.csv")
        )["loan_status"]

        print("Training data loaded successfully")
        print("X_train shape:", x_train.shape)
        print("Y_train shape:", y_train.shape)

        return x_train, y_train

    except Exception as e:
        print("Error loading data:", e)
        raise


# Create preprocessing pipeline
def create_preprocessor():

    # Numerical columns
    num_cols = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length"
    ]

    # Categorical columns
    cat_cols = [
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file"
    ]

    # Numerical pipeline
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # Categorical pipeline
    cat_pipeline = Pipeline([

        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Missing"
        )),

        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    # Column Transformer
    preprocessor_xgb = ColumnTransformer([

        ("num", num_pipeline, num_cols),

        ("cat", cat_pipeline, cat_cols)

    ])

    return preprocessor_xgb


# Train XGBoost model
def train_model(x_train, y_train):

    try:
        preprocessor_xgb = create_preprocessor()

        # Best parameters from Hyperopt
        best_params = params["model"]
        # Final XGBoost pipeline
        final_XGBoost = Pipeline(steps=[
            ("preprocessor", preprocessor_xgb),
            ("classifier", XGBClassifier(**best_params))
        ])

        print("Model training started...")

        final_XGBoost.fit(x_train, y_train)

        # Store decision threshold
        final_XGBoost.risk_threshold = THRESHOLD

        print("Model training completed successfully")

        return final_XGBoost

    except Exception as e:
        print("Error training model:", e)
        raise


# Save trained model
def save_model(model):

    try:
        os.makedirs(MODEL_PATH, exist_ok=True)

        model_file = os.path.join(
            MODEL_PATH,
            "final_XGBoost.pkl"
        )

        joblib.dump(model, model_file)

        print("Model saved successfully")
        print("Model path:", model_file)

    except Exception as e:
        print("Error saving model:", e)
        raise


# Main function
def main():

    x_train, y_train = load_data()

    model = train_model(x_train, y_train)

    save_model(model)


if __name__ == "__main__":
    main()