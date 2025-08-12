# TimesFM Forecasting Project

This project provides a modular and configurable command-line tool to deploy the TimesFM forecasting model from the **Vertex AI Model Garden** to a Google Cloud Vertex AI Endpoint and run predictions using simulated restaurant sales data.

## Overview

The **Vertex AI Model Garden** is a central library of AI/ML models that allows you to discover, test, customize, and deploy models from Google and its partners. This project leverages the Model Garden to access the pre-trained TimesFM model.

The primary goal of this project is to provide a streamlined, end-to-end workflow for:
1.  **Setting up** a Google Cloud environment.
2.  **Deploying** the pre-trained TimesFM model from the Model Garden to a Vertex AI Endpoint.
3.  **Generating** realistic, complex time series data with multiple covariates.
4.  **Running** forecasting predictions on the deployed model.
5.  **Visualizing** the forecast results.
6.  **Cleaning up** all created cloud resources.

## Project Structure

The project is organized into a `src` directory containing several modules, each with a distinct responsibility:

-   `main.py`: The main entry point and CLI orchestrator.
-   `src/config.py`: Centralized configuration for all project and cloud settings.
-   `src/gcloud_setup.py`: Handles environment setup on Google Cloud.
-   `src/model_deployment.py`: Manages the model upload and deployment to Vertex AI.
-   `src/data_generator.py`: Creates simulated daily sales data for a French taco restaurant, complete with static and dynamic covariates.
-   `src/prediction.py`: Runs predictions on the deployed endpoint using the generated data.
-   `src/visualization.py`: A helper module for plotting the forecast results.
-   `src/cleanup.py`: A script to tear down all created cloud resources.

## How to Use

This project is designed to be run from the command line using the `main.py` script.

### Prerequisites

1.  **Google Cloud SDK**: Make sure you have the `gcloud` CLI installed and authenticated (`gcloud auth login`).
2.  **Python Environment**: It is recommended to use a virtual environment.
3.  **Dependencies**: Install the required Python packages:
    ```bash
    uv pip install -r requirements.txt 
    ```
    *(Note: You will need to create a `requirements.txt` file from `pyproject.toml` if you don't have one)*

### Running the Workflow

The `main.py` script accepts different actions to run specific parts of the workflow.

1.  **Run the Full Workflow (Setup, Deploy, Predict)**
    ```bash
    uv run python main.py all
    ```

2.  **Run Individual Steps**

    *   **Setup the Environment**:
        ```bash
        uv run python main.py setup
        ```
    *   **Deploy the Model**:
        ```bash
        uv run python main.py deploy
        ```
    *   **Run Predictions**:
        ```bash
        uv run python main.py predict
        ```

3.  **Clean Up Resources**

    *   To delete the model and endpoint:
        ```bash
        uv run python main.py cleanup
        ```
    *   To also delete the GCS bucket, add the `--delete-bucket` flag:
        ```bash
        uv run python main.py cleanup --delete-bucket
        ```

## Configuration

All project settings, such as your `BUCKET_URI` and `PROJECT_ID`, can be configured in the `src/config.py` file. It is recommended to set up a `.env` file for your Google Cloud project ID.
