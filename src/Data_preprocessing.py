import pandas as pd
import boto3
import os
import yaml

from sklearn.model_selection import train_test_split

# Load parameters
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)


# Configuration
BUCKET_NAME = "credit-data-bucket-29"
REGION = "eu-north-1"
S3_FILE_PATH = "raw/credit_risk_dataset.csv"

PROCESSED_DATA_PATH = "data/processed"


# Fetch data from S3
def load_data():

    try:
        s3 = boto3.client(
            "s3",
            region_name=REGION
        )

        response = s3.get_object(
            Bucket=BUCKET_NAME,
            Key=S3_FILE_PATH
        )

        df = pd.read_csv(response["Body"])

        print("Data fetched successfully from S3")
        print("Original shape:", df.shape)

        return df

    except Exception as e:
        print("Error fetching data:", e)
        raise


# Data cleaning
def clean_data(df):

    try:
        # Remove duplicate records
        df = df.drop_duplicates()

        # Remove age outliers
        df = df[df["person_age"] >= 18]
        df = df[df["person_age"] <= 100]

        # Remove employment length outliers
        df = df[df["person_emp_length"] < 100]

        print("Data cleaning completed")
        print("Cleaned shape:", df.shape)

        return df

    except Exception as e:
        print("Error cleaning data:", e)
        raise


# Train-test split
def split_data(df):

    try:
        X = df.drop(columns=["loan_status"])
        y = df["loan_status"]

        x_train, x_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size = params["split"]["test_size"],
            random_state = params["split"]["random_state"],
            stratify=y
        )
        print("Train shape:", x_train.shape)
        print("Test shape:", x_test.shape)

        return x_train, x_test, y_train, y_test

    except Exception as e:
        print("Error splitting data:", e)
        raise


# Save processed data
def save_data(x_train, x_test, y_train, y_test):

    try:
        os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)

        x_train.to_csv(
            os.path.join(PROCESSED_DATA_PATH, "x_train.csv"),
            index=False
        )

        x_test.to_csv(
            os.path.join(PROCESSED_DATA_PATH, "x_test.csv"),
            index=False
        )

        y_train.to_csv(
            os.path.join(PROCESSED_DATA_PATH, "y_train.csv"),
            index=False
        )

        y_test.to_csv(
            os.path.join(PROCESSED_DATA_PATH, "y_test.csv"),
            index=False
        )

        print("Processed data saved successfully")

    except Exception as e:
        print("Error saving data:", e)
        raise


# Main function
def main():

    df = load_data()

    df = clean_data(df)

    x_train, x_test, y_train, y_test = split_data(df)

    save_data(x_train, x_test, y_train, y_test)


if __name__ == "__main__":
    main()