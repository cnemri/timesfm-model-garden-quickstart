import os
from dotenv import load_dotenv

load_dotenv()

# --- Project Setup ---
BUCKET_URI = os.getenv("BUCKET_URI", "gs://your-default-bucket")
REGION = ""  # Leave blank to auto-detect from environment

# --- Model Configuration ---
# The public GCS bucket containing the prebuilt TimesFM checkpoints
VERTEX_AI_MODEL_GARDEN_TIMESFM = "gs://vertex-model-garden-public-us/timesfm"
MODEL_VARIANT = "timesfm-2.0-500m-jax"
HF_MODEL_ID = "google/" + MODEL_VARIANT

# --- Deployment Settings ---
# Set to "gs://" or an empty string to use the prebuilt checkpoint copied to your bucket.
# Or, specify the GCS URI to your own custom checkpoint.
CUSTOM_TIMESFM_MODEL_URI = "gs://"

# Deployment hardware
ACCELERATOR_TYPE = "CPU"  # Options: "CPU", "NVIDIA_L4"

# Model serving parameters
HORIZON = 128
MAX_CONTEXT = 512
USE_DEDICATED_ENDPOINT = True

# --- Derived Configuration (do not change) ---
PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
if not REGION:
    REGION = os.environ.get("GOOGLE_CLOUD_REGION", "")

# Staging and model buckets
STAGING_BUCKET = os.path.join(BUCKET_URI, "temporal")
MODEL_BUCKET = os.path.join(BUCKET_URI, "timesfm")

# Service Account
try:
    shell_output = os.popen(f"gcloud projects describe {PROJECT_ID}").read().strip().split("\n")
    project_number = [line for line in shell_output if "projectNumber" in line][0].split(":")[1].strip().replace("'", "")
    SERVICE_ACCOUNT = f"{project_number}-compute@developer.gserviceaccount.com"
except (IndexError, FileNotFoundError):
    project_number = ""
    SERVICE_ACCOUNT = ""

# Docker URI for serving
SERVE_DOCKER_URI = "us-docker.pkg.dev/vertex-ai-restricted/vertex-vision-model-garden-dockers/timesfm-serve-v2:latest"
