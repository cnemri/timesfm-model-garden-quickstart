import json
import os
import subprocess
import sys

from google.cloud import aiplatform
from . import config


def run_command(command):
    """Executes a shell command and handles errors."""
    try:
        print(f"Executing: {' '.join(command)}")
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        # Don't exit on error, just print it, as some resources might already be deleted.
        print(f"Command failed: {e.stderr}")


def clean_all_resources(deployment_info_path="deployment_info.json", delete_bucket=False):
    """Deletes the endpoint, model, and optionally the GCS bucket."""
    print("--- Starting Cleanup Process ---")

    try:
        with open(deployment_info_path, "r") as f:
            info = json.load(f)
    except FileNotFoundError:
        print(f"Warning: {deployment_info_path} not found. Cannot delete model/endpoint.")
        info = {}

    if not config.PROJECT_ID or not config.REGION:
        raise ValueError(
            "PROJECT_ID and REGION must be set in src/config.py or environment variables."
        )

    aiplatform.init(project=config.PROJECT_ID, location=config.REGION)

    # Delete Endpoint
    if "endpoint_id" in info:
        try:
            print(f"Deleting endpoint: {info['endpoint_id']}")
            endpoint = aiplatform.Endpoint(info["endpoint_id"])
            endpoint.delete(force=True)
            print("Endpoint deleted successfully.")
        except Exception as e:
            print(f"Error deleting endpoint: {e}")
    
    # Delete Model
    if "model_id" in info:
        try:
            print(f"Deleting model: {info['model_id']}")
            model = aiplatform.Model(info["model_id"])
            model.delete()
            print("Model deleted successfully.")
        except Exception as e:
            print(f"Error deleting model: {e}")

    # Delete GCS Bucket
    if delete_bucket:
        print(f"Deleting GCS bucket: {config.BUCKET_URI}")
        run_command(["gsutil", "-m", "rm", "-r", config.BUCKET_URI])
        print("GCS bucket deleted.")
    else:
        print("Skipping GCS bucket deletion.")
        
    # Clean up local info file
    if os.path.exists(deployment_info_path):
        os.remove(deployment_info_path)
        print(f"Removed {deployment_info_path}.")

    print("\n✅ Cleanup complete.")


if __name__ == "__main__":
    # Example of how to run cleanup directly.
    # In a real application, you might pass --delete-bucket as a command-line arg.
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--delete-bucket",
        action="store_true",
        help="Also delete the GCS bucket.",
    )
    args = parser.parse_args()
    
    clean_all_resources(delete_bucket=args.delete_bucket)
