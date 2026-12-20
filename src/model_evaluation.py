import os
import json
import joblib
import mlflow
import mlflow.sklearn
import dagshub
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)


# Configuration
MODEL_PATH = "models/final_XGBoost.pkl"
DATA_PATH = "data/processed"
REPORT_PATH = "reports"

EXPERIMENT_NAME = "Credit_Risk_Analysis"


# Connect DagsHub
dagshub.init(
    repo_owner="prasadshinde-2005",
    repo_name="Credit_risk_Analysis",
    mlflow=True
)

mlflow.set_experiment(EXPERIMENT_NAME)


# Load model and test data
def load_data():

    try:
        model = joblib.load(MODEL_PATH)

        x_test = pd.read_csv(
            os.path.join(DATA_PATH, "x_test.csv")
        )

        y_test = pd.read_csv(
            os.path.join(DATA_PATH, "y_test.csv")
        )["loan_status"]

        print("Model and test data loaded successfully")

        return model, x_test, y_test

    except Exception as e:
        print("Error loading data:", e)
        raise


# Evaluate model
def evaluate_model(model, x_test, y_test):

    try:
        threshold = model.risk_threshold

        # Predict probabilities
        y_prob = model.predict_proba(x_test)[:, 1]

        # Apply saved threshold
        y_pred = (y_prob >= threshold).astype(int)

        # Confusion matrix values
        tn, fp, fn, tp = confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).ravel()

        # Evaluation metrics
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),

            "precision": precision_score(
                y_test, y_pred, zero_division=0
            ),

            "recall": recall_score(
                y_test, y_pred, zero_division=0
            ),

            "f1_score": f1_score(
                y_test, y_pred, zero_division=0
            ),

            "f2_score": fbeta_score(
                y_test, y_pred, beta=2, zero_division=0
            ),

            "roc_auc": roc_auc_score(y_test, y_prob),

            "average_precision": average_precision_score(
                y_test, y_prob
            ),

            "true_positive": int(tp),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),

            "threshold": threshold
        }

        print("\nModel Evaluation Metrics")

        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")

        # Classification report
        report = classification_report(
            y_test,
            y_pred,
            digits=4,
            zero_division=0
        )

        print("\nClassification Report")
        print(report)

        # Save metrics
        with open("reports/metrics.json", "w") as file:
            json.dump(metrics, file, indent=4)

        # Save classification report
        with open("reports/classification_report.txt", "w") as file:
            file.write(report)

        return metrics, y_pred, y_prob

    except Exception as e:
        print("Error evaluating model:", e)
        raise


# Plot confusion matrix
def plot_confusion_matrix(y_test, y_pred):

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-Default", "Default"],
        yticklabels=["Non-Default", "Default"]
    )

    plt.title("XGBoost Confusion Matrix")
    plt.xlabel("Predicted Values")
    plt.ylabel("Actual Values")

    plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png")
    plt.close()


# Plot ROC curve
def plot_roc_curve(y_test, y_prob):

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    auc_score = roc_auc_score(y_test, y_prob)

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        color="blue",
        label=f"ROC-AUC = {auc_score:.4f}"
    )

    plt.plot([0, 1], [0, 1], "k--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    plt.tight_layout()
    plt.savefig("reports/roc_curve.png")
    plt.close()


# Plot Precision-Recall curve
def plot_precision_recall_curve(y_test, y_prob):

    precision, recall, thresholds = precision_recall_curve(
        y_test,
        y_prob
    )

    ap_score = average_precision_score(y_test, y_prob)

    plt.figure(figsize=(7, 5))

    plt.plot(
        recall,
        precision,
        color="green",
        label=f"Average Precision = {ap_score:.4f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()

    plt.tight_layout()
    plt.savefig("reports/precision_recall_curve.png")
    plt.close()


# MLflow experiment tracking
def log_mlflow(model, metrics):

    
        with mlflow.start_run(
            run_name="Final_XGBoost"
        ) as run:

            # Extract XGBoost hyperparameters
            params = model.named_steps[
                "classifier"
            ].get_params()

            # Log hyperparameters
            mlflow.log_params(params)

            # Log evaluation metrics
            mlflow.log_metrics(metrics)

            # Log reports and graphs
            mlflow.log_artifacts(
                REPORT_PATH,
                artifact_path="reports"
            )

            # Log complete trained pipeline
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                skops_trusted_types=[
                    "numpy.dtype",
                    "xgboost.core.Booster",
                    "xgboost.sklearn.XGBClassifier"
                ]
            )

            # Save actual model URI
            with open("models/model_uri.txt", "w") as file:
                file.write(model_info.model_uri)

            # Save Run ID
            with open("models/model_run_id.txt", "w") as file:
                file.write(run.info.run_id)

            print("Model URI:", model_info.model_uri)
            print("Run ID:", run.info.run_id)
      

# Main function
def main():

    os.makedirs(REPORT_PATH, exist_ok=True)

    model, x_test, y_test = load_data()

    metrics, y_pred, y_prob = evaluate_model(
        model,
        x_test,
        y_test
    )

    plot_confusion_matrix(y_test, y_pred)

    plot_roc_curve(y_test, y_prob)

    plot_precision_recall_curve(y_test, y_prob)

    log_mlflow(model, metrics)

    print("Model evaluation completed successfully")


if __name__ == "__main__":
    main()