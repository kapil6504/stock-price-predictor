import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from data_loader import load_stock_data
from feature_engineering import (
    add_daily_return,
    add_moving_averages,
    add_momentum,
    add_volatility
)
from label_generator import add_direction_label


def prepare_dataset():
    df = load_stock_data(
        ticker="AAPL",
        start="2018-01-01",
        end="2024-01-01"
    )

    # Feature engineering
    df = add_daily_return(df)
    df = add_moving_averages(df)
    df = add_momentum(df, window=5)
    df = add_volatility(df, window=5)

    # ✅ ADD LABEL (THIS WAS MISSING BEFORE)
    df = add_direction_label(df)

    features = [
        "daily_return",
        "ma_5",
        "ma_10",
        "momentum_5",
        "volatility_5"
    ]
    target = "direction"

    df = df[features + [target]]
    df = df.dropna()

    return df


def train_test_split_time(df, train_ratio=0.8):
    split_index = int(len(df) * train_ratio)

    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]

    X_train = train_df.drop(columns=["direction"])
    y_train = train_df["direction"]

    X_test = test_df.drop(columns=["direction"])
    y_test = test_df["direction"]

    return X_train, X_test, y_train, y_test


def train_baseline_model(X_train, y_train, X_test, y_test):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("Baseline Logistic Regression Accuracy:", round(acc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return model


if __name__ == "__main__":
    df = prepare_dataset()

    X_train, X_test, y_train, y_test = train_test_split_time(df)

    model = train_baseline_model(X_train, y_train, X_test, y_test)

    print("\nClass balance:")
    print(df["direction"].value_counts(normalize=True))
