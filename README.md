# Stock Price Direction Predictor

This project explores predicting next-day stock price direction using historical market data and machine learning models.

## Overview
- Built an end-to-end ML pipeline for time-series stock data
- Engineered technical indicators such as returns, moving averages, momentum, and volatility
- Compared linear and non-linear models using time-safe evaluation

## Models Used
- Logistic Regression (baseline)
- Random Forest Classifier

## Key Learnings
- Short-horizon stock direction contains weak predictive signal
- Non-linear models improve recall but do not significantly outperform naive baselines
- Proper time-based splitting and honest evaluation are critical in financial ML

## Tech Stack
- Python
- NumPy, Pandas
- Scikit-learn
- Yahoo Finance API

## How to Run
```bash
pip install -r requirements.txt
python train.py
python train_rf.py
