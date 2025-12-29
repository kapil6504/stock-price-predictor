import pandas as pd
from data_loader import load_stock_data


def add_daily_return(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a daily return feature to the DataFrame.
    daily_return = (Close_t - Close_{t-1}) / Close_{t-1}
    """
    df = df.copy()

    df["daily_return"] = df["Close"].pct_change()

    return df

def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 5-day and 10-day moving average features.
    """
    df = df.copy()

    df["ma_5"] = df["Close"].rolling(window=5).mean()
    df["ma_10"] = df["Close"].rolling(window=10).mean()

    return df

def add_momentum(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Adds momentum feature over a given window.
    """
    df = df.copy()
    df[f"momentum_{window}"] = (df["Close"] - df["Close"].shift(window)) / df["Close"].shift(window)
    return df

def add_volatility(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Adds rolling volatility based on daily returns.
    """
    df = df.copy()
    df[f"volatility_{window}"] = df["daily_return"].rolling(window).std()
    return df




if __name__ == "__main__":
    df = load_stock_data(
        ticker="AAPL",
        start="2018-01-01",
        end="2024-01-01"
    )

    df = add_daily_return(df)
    df = add_moving_averages(df)
    df = add_momentum(df, window=5)
    df = add_volatility(df, window=5)

    print(df[[
        "Date",
        "daily_return",
        "ma_5",
        "ma_10",
        "momentum_5",
        "volatility_5"
    ]].head(20))
