import pandas as pd
import mlflow
import mlflow.sklearn
import dagshub

from mlflow.tracking import MlflowClient


# Configuration
MODEL_NAME = "Credit_Risk_Analysis"
MODEL_ALIAS = "champion"


# Connect DagsHub
dagshub.init(
    repo_owner="prasadshinde-2005",
    repo_name="Credit_risk_Analysis",
    mlflow=True
)


# Create MLflow client
client = MlflowClient()


# Load champion model
def load_model():

    try:
        champion = client.get_model_version_by_alias(
            MODEL_NAME,
            MODEL_ALIAS
        )

        print("Champion Version:", champion.version)

        model = mlflow.sklearn.load_model(
            f"models:/{MODEL_NAME}/{champion.version}"
        )

        print("Model loaded successfully")

        return model

    except Exception as e:
        print("Error loading model:", e)
        raise


# Predict credit risk
def predict_credit_risk(model, input_data):

    try:
        # Convert dictionary into DataFrame
        df = pd.DataFrame([input_data])

        # Get saved threshold
        threshold = model.risk_threshold

        # Predict risk score
        risk_score = float(
            model.predict_proba(df)[0, 1]
        )

        # Apply threshold
        prediction = int(risk_score >= threshold)

        # Risk classification
        if prediction == 1:
            risk = "High Risk"
        else:
            risk = "Low Risk"

        # Final result
        result = {
            "prediction": prediction,
            "risk_category": risk,
            "risk_score": round(risk_score, 4),
            "threshold": threshold
        }

        return result

    except Exception as e:
        print("Error during prediction:", e)
        raise


# Main function
def main():

    # Load champion model
    model = load_model()

    # Sample customer data
    input_data = {

        "person_age": 25,

        "person_income": 9600,

        "person_home_ownership": "MORTGAGE",

        "person_emp_length": 1,

        "loan_intent": "MEDICAL",

        "loan_grade": "C",

        "loan_amnt": 5500,

        "loan_int_rate": 12.87,

        "loan_percent_income": 0.57,

        "cb_person_default_on_file": "N",

        "cb_person_cred_hist_length": 3
    }

    # Make prediction
    result = predict_credit_risk(model, input_data)

    print("\nCredit Risk Prediction")

    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
