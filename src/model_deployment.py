import datetime
import json
import os
from typing import Tuple

from google.cloud import aiplatform
from . import config


def get_job_name_with_datetime(prefix: str):
    """Gets a job name with current date and time."""
    return f"{prefix}-{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"


def deploy_model(
    model_name: str,
    base_model_id: str,
    checkpoint_path: str,
    machine_type: str,
    accelerator_type: str,
    accelerator_count: int,
) -> Tuple[aiplatform.Model, aiplatform.Endpoint]:
    """Creates a Vertex AI Endpoint and deploys TimesFM to it."""
    model_name_with_time = get_job_name_with_datetime(model_name)
    
    print(f"--- Creating Endpoint for {model_name_with_time} ---")
    endpoint = aiplatform.Endpoint.create(
        display_name=f"{model_name_with_time}-endpoint",
        dedicated_endpoint_enabled=config.USE_DEDICATED_ENDPOINT,
    )

    if accelerator_type == "ACCELERATOR_TYPE_UNSPECIFIED":
        timesfm_backend = "cpu"
        accelerator_type_for_upload = None
    elif accelerator_type.startswith("NVIDIA"):
        timesfm_backend = "gpu"
        accelerator_type_for_upload = accelerator_type
    else:
        # Assuming TPU, though not explicitly handled in the original notebook's main path
        timesfm_backend = "tpu"
        accelerator_type_for_upload = accelerator_type

    env_vars = {
        "MODEL_ID": base_model_id,
        "DEPLOY_SOURCE": "refactored-script",
        "TIMESFM_HORIZON": str(config.HORIZON),
        "TIMESFM_BACKEND": timesfm_backend,
        "TIMESFM_CONTEXT": str(config.MAX_CONTEXT),
    }

    print(f"--- Uploading Model {model_name_with_time} ---")
    model = aiplatform.Model.upload(
        display_name=model_name_with_time,
        artifact_uri=checkpoint_path,
        serving_container_image_uri=config.SERVE_DOCKER_URI,
        serving_container_ports=[8080],
        serving_container_predict_route="/predict",
        serving_container_health_route="/health",
        serving_container_environment_variables=env_vars,
        model_garden_source_model_name="publishers/google/models/timesfm2",
    )

    print(
        f"--- Deploying Model to Endpoint --- \n"
        f"Machine: {machine_type}, Accelerator: {accelerator_type}, Count: {accelerator_count}"
    )
    model.deploy(
        endpoint=endpoint,
        machine_type=machine_type,
        accelerator_type=accelerator_type_for_upload,
        accelerator_count=accelerator_count,
        deploy_request_timeout=1800,
        service_account=config.SERVICE_ACCOUNT,
        enable_access_logging=True,
        min_replica_count=1,
        sync=True,
    )
    return model, endpoint


def run_deployment():
    """Runs the complete model deployment process."""
    if not config.PROJECT_ID or not config.REGION:
        raise ValueError(
            "PROJECT_ID and REGION must be set in src/config.py or environment variables."
        )

    aiplatform.init(
        project=config.PROJECT_ID,
        location=config.REGION,
        staging_bucket=config.STAGING_BUCKET,
    )

    # Determine checkpoint path
    if config.CUSTOM_TIMESFM_MODEL_URI == "gs://" or not config.CUSTOM_TIMESFM_MODEL_URI:
        print("Deploying prebuilt TimesFM model.")
        # The artifact_uri should point to the parent directory where the model variant was copied.
        checkpoint_path = config.MODEL_BUCKET
    else:
        print("Deploying custom TimesFM model.")
        checkpoint_path = config.CUSTOM_TIMESFM_MODEL_URI
    print(f"Loading checkpoint from {checkpoint_path}.")

    # Determine machine and accelerator settings
    if config.ACCELERATOR_TYPE == "NVIDIA_L4":
        machine_type = "g2-standard-8"
        accelerator_count = 1
    elif config.ACCELERATOR_TYPE == "CPU":
        machine_type = "n1-standard-8"
        accelerator_count = 0
    else:
        raise ValueError(f"Unsupported accelerator type: {config.ACCELERATOR_TYPE}")
    
    accelerator_type_for_deploy = (
        "ACCELERATOR_TYPE_UNSPECIFIED" if config.ACCELERATOR_TYPE == "CPU" else config.ACCELERATOR_TYPE
    )

    model, endpoint = deploy_model(
        model_name=f"timesfm-{config.MODEL_VARIANT}",
        base_model_id=config.HF_MODEL_ID,
        checkpoint_path=checkpoint_path,
        machine_type=machine_type,
        accelerator_type=accelerator_type_for_deploy,
        accelerator_count=accelerator_count,
    )

    # Save deployment info
    deployment_info = {
        "model_id": model.resource_name,
        "endpoint_id": endpoint.resource_name,
        "model_name": model.display_name,
        "endpoint_name": endpoint.display_name,
    }
    with open("deployment_info.json", "w") as f:
        json.dump(deployment_info, f, indent=4)

    print("\n✅ Deployment successful.")
    print(f"Deployment info saved to deployment_info.json: {deployment_info}")
    return model, endpoint


if __name__ == "__main__":
    run_deployment()
