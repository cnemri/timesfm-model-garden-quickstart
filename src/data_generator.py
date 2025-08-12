import pandas as pd
import numpy as np
import datetime

def generate_restaurant_data(
    history_days=365, forecast_days=30
) -> pd.DataFrame:
    """
    Generates a DataFrame of simulated daily sales data for a French taco restaurant.

    Args:
        history_days (int): The number of days of historical data to generate.
        forecast_days (int): The number of future days for which to generate covariates.

    Returns:
        pd.DataFrame: A DataFrame containing the simulated data.
    """
    food_items = {
        "Nuggets": {"category": "Side", "price": 6.50, "is_spicy": 0, "base_sales": 40, "trend": 0.02},
        "Tenders": {"category": "Side", "price": 8.00, "is_spicy": 1, "base_sales": 30, "trend": 0.03},
        "Burger": {"category": "Main", "price": 12.50, "is_spicy": 0, "base_sales": 70, "trend": 0.05},
        "French Tacos": {"category": "Main", "price": 14.00, "is_spicy": 1, "base_sales": 85, "trend": 0.06},
    }
    num_items = len(food_items)
    
    print(f"--- Generating {history_days} days of historical data for {num_items} items... ---")
    
    total_days = history_days + forecast_days
    base_date = datetime.date.today() - datetime.timedelta(days=total_days)
    dates = [base_date + datetime.timedelta(days=i) for i in range(total_days)]

    # --- Generate Shared Dynamic Covariates ---
    # These are the same for all items on a given day.
    shared_covariates = []
    eur_usd_path = 1.08 + np.cumsum(np.random.normal(0, 0.005, total_days))
    for i, date in enumerate(dates):
        shared_covariates.append({
            "timestamp": date,
            "day_of_week": date.weekday(),
            "is_promotion": 1 if (i % 10 == 0) else 0,
            "temperature": 25 + 10 * np.sin(2 * np.pi * i / 365),
            "weather_condition": np.random.choice(["Sunny", "Cloudy", "Rainy"], p=[0.6, 0.3, 0.1]),
            "eur_usd_ratio": eur_usd_path[i],
        })
    shared_df = pd.DataFrame(shared_covariates)

    # --- Generate Item-Specific Data and Merge ---
    all_items_data = []
    for item_id, details in food_items.items():
        item_df = shared_df.copy()
        item_df["item_id"] = item_id
        
        # Add static covariates
        item_df["category"] = details["category"]
        item_df["price"] = details["price"]
        item_df["is_spicy"] = details["is_spicy"]

        # Generate sales based on covariates
        base_sales = details["base_sales"]
        trend = details["trend"]
        
        # Add a slight upward trend over time
        time_trend = 1 + np.arange(total_days) * trend / 365

        weekend_boost = np.where(item_df["day_of_week"] >= 4, 1.5, 1.0)
        promotion_boost = np.where(item_df["is_promotion"] == 1, 1.8, 1.0)
        temp_effect = np.where(item_df["temperature"] > 30, 0.9, 1.0)
        weather_effect = np.select(
            [item_df["weather_condition"] == "Rainy", item_df["weather_condition"] == "Sunny"],
            [1.1, 0.95],
            default=1.0
        )
        econ_effect = 1 + (item_df["eur_usd_ratio"] - 1.08) * 0.5
        
        # Noise is proportional to the base sales volume
        noise = np.random.normal(0, base_sales * 0.1, total_days)

        sales = (
            base_sales * time_trend * weekend_boost * promotion_boost * temp_effect * weather_effect * econ_effect + noise
        )
        item_df["sales"] = sales.astype(int).clip(0)
        
        all_items_data.append(item_df)

    df = pd.concat(all_items_data, ignore_index=True)
    print("✅ Data generation complete.")
    return df

if __name__ == "__main__":
    # Example usage
    restaurant_df = generate_restaurant_data()
    print("\nGenerated DataFrame sample:")
    print(restaurant_df.head())
    print(f"\nTotal rows: {len(restaurant_df)}")
