import mlflow
import dagshub

from mlflow.tracking import MlflowClient


# Configuration
MODEL_NAME = "Credit_Risk_Analysis"
RUN_ID_PATH = "models/run_id.txt"


# Connect DagsHub
dagshub.init(
    repo_owner="prasadshinde-2005",
    repo_name="Credit_risk_Analysis",
    mlflow=True
)


# Create MLflow client
client = MlflowClient()


# Load Run ID
def load_run_id():

    try:
        with open(RUN_ID_PATH, "r") as file:
            run_id = file.read().strip()

        print("Run ID:", run_id)

        return run_id

    except Exception as e:
        print("Error loading Run ID:", e)
        raise


# Register new model
def register_model(run_id):

    try:
        # Load actual model URI
        with open("models/model_uri.txt", "r") as file:
            model_uri = file.read().strip()

        print("Model URI:", model_uri)

        # Register model
        registered_model = mlflow.register_model(
            model_uri=model_uri,
            name=MODEL_NAME
        )

        print("Model registered successfully")
        print("Model Name:", registered_model.name)
        print("Model Version:", registered_model.version)

        return registered_model.version

    except Exception as e:
        print("Error registering model:", e)
        raise
    except Exception as e:
        print("Error registering model:", e)
        raise


# Fetch model metrics
def get_model_metrics(version):

    model_version = client.get_model_version(
        name=MODEL_NAME,
        version=version
    )

    run = client.get_run(model_version.run_id)

    metrics = run.data.metrics

    return metrics


# Promote model to champion
def promote_to_champion(new_version):

    try:
        # Get registered model information
        registered_model = client.get_registered_model(
            MODEL_NAME
        )

        # Get existing champion version
        champion_version = registered_model.aliases.get(
            "champion"
        )

        # First model registration
        if champion_version is None:

            client.set_registered_model_alias(
                MODEL_NAME,
                "champion",
                new_version
            )

            print("First model promoted to champion")
            print("Champion Version:", new_version)

            return

        # Fetch existing and new model metrics
        champion_metrics = get_model_metrics(
            champion_version
        )

        new_metrics = get_model_metrics(
            new_version
        )

        # Compare metrics
        print("\nExisting Champion Model")

        print("Version:", champion_version)
        print("Precision:", champion_metrics["precision"])
        print("Recall:", champion_metrics["recall"])
        print("F1 Score:", champion_metrics["f1_score"])

        print("\nNew Model")

        print("Version:", new_version)
        print("Precision:", new_metrics["precision"])
        print("Recall:", new_metrics["recall"])
        print("F1 Score:", new_metrics["f1_score"])

        # Promotion condition
        if (
            new_metrics["f1_score"] > champion_metrics["f1_score"]
            and
            new_metrics["recall"] >= champion_metrics["recall"]
        ):

            client.set_registered_model_alias(
                MODEL_NAME,
                "champion",
                new_version
            )

            print("\nNew model promoted to champion")
            print("Champion Version:", new_version)

        else:

            print("\nExisting champion retained")
            print("Champion Version:", champion_version)

    except Exception as e:
        print("Error promoting model:", e)
        raise


# Main function
def main():

    run_id = load_run_id()

    new_version = register_model(run_id)

    promote_to_champion(new_version)


if __name__ == "__main__":
    main()