import datetime
import os
import subprocess
import sys
import uuid

from google.cloud import aiplatform
from . import config


def run_command(command):
    """Executes a shell command and prints the output."""
    try:
        print(f"Executing: {' '.join(command)}")
        process = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        print(process.stdout)
        if process.stderr:
            print("Error:", process.stderr)
    except subprocess.CalledProcessError as e:
        print(f"Command failed with error: {e.stderr}")
        sys.exit(1)


def enable_services():
    """Enables the required Google Cloud services."""
    print("--- Enabling Vertex AI and Compute Engine APIs ---")
    run_command(
        [
            "gcloud",
            "services",
            "enable",
            "aiplatform.googleapis.com",
            "compute.googleapis.com",
            f"--project={config.PROJECT_ID}",
        ]
    )


def setup_bucket():
    """Creates or verifies the Google Cloud Storage bucket."""
    print("\n--- Setting up GCS Bucket ---")
    bucket_name = "/".join(config.BUCKET_URI.split("/")[:3])
    
    # Check if the bucket exists
    result = subprocess.run(
        ["gsutil", "ls", "-b", bucket_name],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        print(f"Bucket {bucket_name} not found. Creating it in {config.REGION}...")
        run_command(["gsutil", "mb", "-l", config.REGION, bucket_name])
    else:
        print(f"Bucket {bucket_name} already exists. Verifying region...")
        shell_output = subprocess.check_output(
            ["gsutil", "ls", "-Lb", bucket_name], text=True
        )
        location_line = [
            line for line in shell_output.split("\n") if "Location constraint:" in line
        ][0]
        bucket_region = location_line.split(":")[1].strip().lower()
        if bucket_region != config.REGION:
            raise ValueError(
                f"Bucket region '{bucket_region}' is different from notebook region '{config.REGION}'"
            )
    print(f"Using GCS Bucket: {config.BUCKET_URI}")


def setup_service_account():
    """Grants the necessary IAM roles to the service account."""
    print("\n--- Configuring Service Account Permissions ---")
    if not config.SERVICE_ACCOUNT:
        print("SERVICE_ACCOUNT not found in config. Skipping permissions setup.")
        return

    print(f"Using Service Account: {config.SERVICE_ACCOUNT}")
    bucket_name = "/".join(config.BUCKET_URI.split("/")[:3])

    # Grant Storage Admin role for the bucket
    run_command(
        [
            "gsutil",
            "iam",
            "ch",
            f"serviceAccount:{config.SERVICE_ACCOUNT}:roles/storage.admin",
            bucket_name,
        ]
    )

    # Grant Storage Admin and AI Platform User roles for the project
    run_command(
        [
            "gcloud",
            "projects",
            "add-iam-policy-binding",
            config.PROJECT_ID,
            f"--member=serviceAccount:{config.SERVICE_ACCOUNT}",
            "--role=roles/storage.admin",
            "--no-user-output-enabled",
            "--condition=None",
        ]
    )
    run_command(
        [
            "gcloud",
            "projects",
            "add-iam-policy-binding",
            config.PROJECT_ID,
            f"--member=serviceAccount:{config.SERVICE_ACCOUNT}",
            "--role=roles/aiplatform.user",
            "--no-user-output-enabled",
            "--condition=None",
        ]
    )


def copy_model_artifacts():
    """Copies the prebuilt TimesFM model artifacts to the local GCS bucket."""
    print("\n--- Copying TimesFM Model Artifacts ---")
    source_path = os.path.join(
        config.VERTEX_AI_MODEL_GARDEN_TIMESFM, config.MODEL_VARIANT
    )
    destination_path = config.MODEL_BUCKET
    print(f"Copying from {source_path} to {destination_path}...")
    run_command(["gcloud", "storage", "cp", "-R", source_path, destination_path])


def run_setup():
    """Runs the complete Google Cloud environment setup."""
    if not config.PROJECT_ID or not config.REGION:
        raise ValueError(
            "PROJECT_ID and REGION must be set in src/config.py or environment variables."
        )

    aiplatform.init(
        project=config.PROJECT_ID,
        location=config.REGION,
        staging_bucket=config.STAGING_BUCKET,
    )
    print(f"Vertex AI initialized for project {config.PROJECT_ID} in {config.REGION}.")

    enable_services()
    setup_bucket()
    setup_service_account()
    copy_model_artifacts()
    print("\n✅ Google Cloud setup complete.")


if __name__ == "__main__":
    run_setup()
