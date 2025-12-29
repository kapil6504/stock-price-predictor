import pandas as pd
from data_loader import load_stock_data
from feature_engineering import add_daily_return, add_moving_averages


def add_direction_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a binary direction label:
    1 -> price goes UP tomorrow
    0 -> price goes DOWN tomorrow
    """
    df = df.copy()

    df["tomorrow_close"] = df["Close"].shift(-1)
    df["direction"] = (df["tomorrow_close"] > df["Close"]).astype(int)

    return df


if __name__ == "__main__":
    df = load_stock_data(
        ticker="AAPL",
        start="2018-01-01",
        end="2024-01-01"
    )

    df = add_daily_return(df)
    df = add_moving_averages(df)
    df = add_direction_label(df)

    print(df[["Date", "Close", "tomorrow_close", "direction"]].tail(10))
