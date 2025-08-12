import argparse
import sys

from src import gcloud_setup, model_deployment, prediction, cleanup

def main():
    """
    Main entry point for the TimesFM deployment and prediction workflow.
    
    This script orchestrates the entire process, from setting up the Google Cloud
    environment to deploying the model, running predictions, and cleaning up resources.
    """
    parser = argparse.ArgumentParser(
        description="A CLI tool to manage the deployment and prediction of the TimesFM model on Vertex AI.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        "action",
        choices=["setup", "deploy", "predict", "cleanup", "all"],
        help="""The action to perform:
  - setup:    Prepare the GCP environment (enable APIs, create bucket, set permissions).
  - deploy:   Deploy the TimesFM model to a Vertex AI Endpoint.
  - predict:  Run prediction examples on the deployed endpoint.
  - cleanup:  Delete the endpoint, model, and optionally the GCS bucket.
  - all:      Run the full workflow: setup -> deploy -> predict.
"""
    )
    
    parser.add_argument(
        "--delete-bucket",
        action="store_true",
        help="Used with the 'cleanup' action. If set, the GCS bucket will also be deleted."
    )

    args = parser.parse_args()

    try:
        if args.action == "setup":
            print("--- Running Action: Setup ---")
            gcloud_setup.run_setup()

        elif args.action == "deploy":
            print("--- Running Action: Deploy ---")
            model_deployment.run_deployment()

        elif args.action == "predict":
            print("--- Running Action: Predict ---")
            prediction.run_all_predictions()

        elif args.action == "cleanup":
            print("--- Running Action: Cleanup ---")
            cleanup.clean_all_resources(delete_bucket=args.delete_bucket)

        elif args.action == "all":
            print("--- Running Full Workflow: All ---")
            gcloud_setup.run_setup()
            model_deployment.run_deployment()
            prediction.run_all_predictions()
            print("\nFull workflow (setup, deploy, predict) complete.")
            print("Run `python main.py cleanup` to delete the created resources.")

    except Exception as e:
        print(f"\nAn error occurred during the '{args.action}' action: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"\n✅ Action '{args.action}' completed successfully.")


if __name__ == "__main__":
    main()
