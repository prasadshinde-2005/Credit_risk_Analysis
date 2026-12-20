import boto3
import os

import yaml

with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

LOCAL_FILE_PATH = "data/raw/credit_risk_dataset.csv"
BUCKET_NAME = params["s3"]["bucket"]
REGION = params["s3"]["region"]
S3_FILE_PATH = params["s3"]["key"]

def upload_data_to_s3():

    try:
        # Connect to AWS S3
        s3 = boto3.client(
            "s3",
            region_name=REGION
        )

        # Check local file
        if not os.path.exists(LOCAL_FILE_PATH):
            raise FileNotFoundError("Dataset not found")

        # Upload dataset
        s3.upload_file(
            LOCAL_FILE_PATH,
            BUCKET_NAME,
            S3_FILE_PATH
        )

        print("Dataset uploaded successfully")

        print(f"S3 Path: s3://{BUCKET_NAME}/{S3_FILE_PATH}")

    except Exception as e:
        print("Error uploading dataset:", e)
        raise


if __name__ == "__main__":
    upload_data_to_s3()