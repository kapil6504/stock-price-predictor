import yfinance as yf
import pandas as pd


def load_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download historical stock data and return it as a DataFrame
    sorted by date in ascending order.
    """
    df = yf.download(ticker, start=start, end=end)

    if df.empty:
        raise ValueError("No data downloaded. Check ticker symbol.")

    df = df.reset_index()          # Date becomes a column

    # Flatten MultiIndex columns (yfinance issue)
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

    df = df.sort_values("Date")    # Ensure time order
    df = df.reset_index(drop=True)

    return df


if __name__ == "__main__":
    data = load_stock_data(
        ticker="AAPL",
        start="2018-01-01",
        end="2024-01-01"
    )

    print(data.head())
    print("\nColumns:", list(data.columns))
