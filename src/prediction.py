import json
import sys
import datetime

import numpy as np
from google.cloud import aiplatform

from . import config
from .visualization import Visualizer
from .data_generator import generate_restaurant_data
from .data_fetcher import fetch_market_data


def get_endpoint(deployment_info_path="deployment_info.json"):
    """Retrieves the deployed Vertex AI Endpoint from a saved info file."""
    try:
        with open(deployment_info_path, "r") as f:
            info = json.load(f)
        print(f"--- Loading Endpoint from {deployment_info_path} ---")
        endpoint = aiplatform.Endpoint(info["endpoint_id"])
        print(f"Successfully loaded endpoint: {endpoint.display_name}")
        return endpoint
    except FileNotFoundError:
        print(f"Error: {deployment_info_path} not found.", file=sys.stderr)
        print("Please run the deployment script first (`uv run main.py deploy`).", file=sys.stderr)
        sys.exit(1)


def predict_restaurant_sales(endpoint: aiplatform.Endpoint):
    """
    Generates restaurant sales data, runs prediction, and visualizes the results.
    """
    print("\n--- Running Prediction on Simulated Restaurant Data ---")
    
    # 1. Generate data
    history_days = 90
    forecast_days = 14
    df = generate_restaurant_data(
        history_days=history_days, forecast_days=forecast_days
    )

    # 2. Prepare instances for the API call
    instances = []
    all_items = df["item_id"].unique()

    for item_id in all_items:
        item_df = df[df["item_id"] == item_id]
        
        # History and future data for the item
        history_df = item_df.iloc[:history_days]
        full_df = item_df.iloc[: history_days + forecast_days]

        # --- FIX DATA LEAKAGE: Use Lagged Covariates for unknown future data ---
        # Covariates not known in advance (weather, exchange rates) must be lagged.
        unknown_covariates = ["temperature", "eur_usd_ratio", "weather_condition"]
        lagged_covariates = full_df[unknown_covariates].shift(1)
        lagged_covariates.bfill(inplace=True)

        # Covariates known in advance (promotions, day of week) can be used directly.
        known_covariates = {
            "day_of_week": full_df["day_of_week"].tolist(),
            "is_promotion": full_df["is_promotion"].tolist(),
        }

        instance = {
            "input": history_df["sales"].tolist(),
            "timestamp": [d.strftime("%Y-%m-%d") for d in history_df["timestamp"]],
            "timestamp_format": "%Y-%m-%d",
            "horizon": forecast_days,
            "dynamic_numerical_covariates": {
                "temperature": lagged_covariates["temperature"].tolist(),
                "eur_usd_ratio": lagged_covariates["eur_usd_ratio"].tolist(),
                "day_of_week": known_covariates["day_of_week"],
            },
            "dynamic_categorical_covariates": {
                "weather_condition": lagged_covariates["weather_condition"].tolist(),
                "is_promotion": known_covariates["is_promotion"],
            },
            "static_numerical_covariates": {
                "price": history_df["price"].iloc[0],
            },
            "static_categorical_covariates": {
                "category": history_df["category"].iloc[0],
                "is_spicy": str(history_df["is_spicy"].iloc[0]),
            },
        }
        instances.append(instance)

    # 3. Call the endpoint
    print(f"\n--- Calling prediction endpoint for {len(instances)} items ---")
    response = endpoint.predict(instances=instances).predictions
    print("✅ Prediction complete.")

    # 4. Visualize results for a few items
    print("\n--- Visualizing Forecasts ---")
    num_to_visualize = min(len(all_items), 4)
    viz = Visualizer(nrows=2, ncols=2)

    for i in range(num_to_visualize):
        item_id = all_items[i]
        
        # Get historical data and ground truth for plotting
        item_df = df[df["item_id"] == item_id]
        context = item_df.iloc[:history_days]["sales"].tolist()
        ground_truth = item_df.iloc[history_days : history_days + forecast_days]["sales"].tolist()
        
        # Get the full date range for the x-axis
        full_timestamps = item_df.iloc[: history_days + forecast_days]["timestamp"].tolist()

        # Get forecast from response
        forecast = response[i]["point_forecast"]
        
        viz.visualize_forecast(
            context=context,
            horizon_mean=forecast,
            timestamps=full_timestamps,
            ground_truth=ground_truth,
            title=f"Sales Forecast for {item_id}",
            ylabel="Daily Sales",
        )
    viz.show()


def predict_bitcoin_price(endpoint: aiplatform.Endpoint):
    """
    Fetches Bitcoin and market data, runs prediction, and visualizes the results.
    """
    print("\n--- Running Prediction on Bitcoin (BTC-USD) Data ---")

    # 1. Fetch data
    history_days = 365
    forecast_days = 30
    df = fetch_market_data(history_days=history_days, forecast_days=forecast_days)

    # Ensure we have enough data
    if len(df) < history_days + forecast_days:
        print("Warning: Not enough data fetched to meet history and forecast requirements.", file=sys.stderr)
        return

    # 2. Prepare instance for the API call
    # Use the most recent data available
    history_df = df.iloc[-(history_days + forecast_days) : -forecast_days]
    full_df = df.iloc[-(history_days + forecast_days) :]

    # --- FIX DATA LEAKAGE: Use Lagged Covariates ---
    # To predict for day T, we can only use information known up to day T-1.
    # We select the relevant covariate columns, shift them by one day, and back-fill the first row.
    covariate_cols = ["sp500", "gold", "usd_index", "btc_volume", "vix", "nasdaq100"]
    lagged_covariates = full_df[covariate_cols].shift(1)
    lagged_covariates.bfill(inplace=True)

    instance = {
        "input": history_df["btc"].tolist(),
        "timestamp": [d.strftime("%Y-%m-%d") for d in history_df["Date"]],
        "timestamp_format": "%Y-%m-%d",
        "horizon": forecast_days,
        "dynamic_numerical_covariates": {
            col: lagged_covariates[col].tolist() for col in covariate_cols
        },
    }

    # 3. Call the endpoint
    print("\n--- Calling prediction endpoint for Bitcoin ---")
    response = endpoint.predict(instances=[instance]).predictions
    print("✅ Prediction complete.")

    # 4. Visualize results
    print("\n--- Visualizing Bitcoin Forecast ---")
    viz = Visualizer(nrows=1, ncols=1)

    context = history_df["btc"].tolist()
    ground_truth = df.iloc[-forecast_days:]["btc"].tolist()
    full_timestamps = full_df["Date"].dt.to_pydatetime().tolist()
    forecast = response[0]["point_forecast"]

    viz.visualize_forecast(
        context=context,
        horizon_mean=forecast,
        timestamps=full_timestamps,
        ground_truth=ground_truth,
        title="Bitcoin (BTC-USD) Price Forecast",
        ylabel="Price (USD)",
    )
    viz.show()


def predict_sp500(endpoint: aiplatform.Endpoint):
    """
    Fetches S&P 500 and market data, runs prediction, and visualizes the results.
    """
    print("\n--- Running Prediction on S&P 500 (^GSPC) Data ---")

    # 1. Fetch data
    history_days = 365
    forecast_days = 30
    df = fetch_market_data(history_days=history_days, forecast_days=forecast_days)

    if len(df) < history_days + forecast_days:
        print("Warning: Not enough data fetched for S&P 500 prediction.", file=sys.stderr)
        return

    # 2. Prepare instance for the API call
    history_df = df.iloc[-(history_days + forecast_days) : -forecast_days]
    full_df = df.iloc[-(history_days + forecast_days) :]

    # --- FIX DATA LEAKAGE: Use Lagged Covariates ---
    covariate_cols = ["gold", "usd_index", "sp500_volume", "vix", "nasdaq100"]
    lagged_covariates = full_df[covariate_cols].shift(1)
    lagged_covariates.bfill(inplace=True)

    instance = {
        "input": history_df["sp500"].tolist(),
        "timestamp": [d.strftime("%Y-%m-%d") for d in history_df["Date"]],
        "timestamp_format": "%Y-%m-%d",
        "horizon": forecast_days,
        "dynamic_numerical_covariates": {
            col: lagged_covariates[col].tolist() for col in covariate_cols
        },
    }

    # 3. Call the endpoint
    print("\n--- Calling prediction endpoint for S&P 500 ---")
    response = endpoint.predict(instances=[instance]).predictions
    print("✅ Prediction complete.")

    # 4. Visualize results
    print("\n--- Visualizing S&P 500 Forecast ---")
    viz = Visualizer(nrows=1, ncols=1)

    context = history_df["sp500"].tolist()
    ground_truth = df.iloc[-forecast_days:]["sp500"].tolist()
    full_timestamps = full_df["Date"].dt.to_pydatetime().tolist()
    forecast = response[0]["point_forecast"]

    viz.visualize_forecast(
        context=context,
        horizon_mean=forecast,
        timestamps=full_timestamps,
        ground_truth=ground_truth,
        title="S&P 500 (^GSPC) Forecast",
        ylabel="Index Value",
    )
    viz.show()


def run_all_predictions():
    """Initializes environment and runs all prediction examples."""
    aiplatform.init(project=config.PROJECT_ID, location=config.REGION)
    endpoint = get_endpoint()
    
    predict_restaurant_sales(endpoint)
    predict_bitcoin_price(endpoint)
    predict_sp500(endpoint)
    
    print("\n✅ All prediction examples complete.")


if __name__ == "__main__":
    run_all_predictions()
