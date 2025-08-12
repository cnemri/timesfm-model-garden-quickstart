import yfinance as yf
import pandas as pd
import datetime

def fetch_market_data(history_days=365, forecast_days=30) -> pd.DataFrame:
    """
    Fetches historical daily data for Bitcoin and other market indicators.

    Args:
        history_days (int): The number of days of historical data to fetch.
        forecast_days (int): The number of future days to project for fetching data.

    Returns:
        pd.DataFrame: A DataFrame containing the cleaned and aligned market data.
    """
    print("--- Fetching Market Data from Yahoo Finance ---")
    
    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=history_days + forecast_days + 10) # Fetch extra to be safe

    tickers = {
        "BTC-USD": "btc",
        "GOOGL": "googl", # Google Stock
        "^GSPC": "sp500", # S&P 500
        "GC=F": "gold",   # Gold
        "DX-Y.NYB": "usd_index", # US Dollar Index
        "^VIX": "vix", # Volatility Index
        "^NDX": "nasdaq100" # NASDAQ 100
    }

    # Download data
    data = yf.download(list(tickers.keys()), start=start_date, end=end_date, interval="1d")

    # Select and rename columns
    df = data['Close'].rename(columns=tickers)
    df['btc_volume'] = data['Volume']['BTC-USD']
    df['googl_volume'] = data['Volume']['GOOGL']
    df['sp500_volume'] = data['Volume']['^GSPC']
    
    # The crypto market is 24/7, but others are not. We need to align them.
    # We will forward-fill the missing values for the traditional markets.
    df.ffill(inplace=True)
    
    # Drop any remaining NaN rows (usually at the beginning)
    df.dropna(inplace=True)
    
    # Reset index to have 'Date' as a column
    df.reset_index(inplace=True)

    print("✅ Market data fetched and cleaned successfully.")
    return df

if __name__ == "__main__":
    market_data = fetch_market_data()
    print("\nFetched DataFrame sample:")
    print(market_data.head())
    print("\nDataFrame Info:")
    market_data.info()
