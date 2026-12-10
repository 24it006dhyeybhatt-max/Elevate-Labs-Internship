import numpy as np
import pandas as pd
import yfinance as yf

FEATURES = ["Close", "Volume", "SMA_20", "SMA_50", "RSI_14"]

def download_stock_data(ticker, period="5y"):
    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("Enter a ticker symbol.")
    data = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if data is None or data.empty:
        raise ValueError(f"No data returned for {ticker}. Check ticker and internet connection.")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if not {"Close", "Volume"}.issubset(data.columns):
        raise ValueError("Yahoo Finance data is missing Close or Volume.")
    data = data.copy().sort_index()
    data = data[~data.index.duplicated(keep="last")]
    data["SMA_20"] = data.Close.rolling(20, min_periods=20).mean()
    data["SMA_50"] = data.Close.rolling(50, min_periods=50).mean()
    delta = data.Close.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["RSI_14"] = (100 - 100/(1+rs)).fillna(50)
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    if len(data) < 150:
        raise ValueError("At least 150 usable daily observations are recommended. Select 2y or 5y.")
    return data

def make_sequences(values, lookback=60):
    X, y, pos = [], [], []
    for i in range(lookback, len(values)):
        X.append(values[i-lookback:i, :])
        y.append(values[i, 0])
        pos.append(i)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32), np.asarray(pos)

def regression_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    return {
        "MAE": float(np.mean(np.abs(actual-predicted))),
        "RMSE": float(np.sqrt(np.mean((actual-predicted)**2))),
        "MAPE": float(np.mean(np.abs((actual-predicted)/np.maximum(np.abs(actual),1e-8)))*100),
        "Directional_Accuracy": float(np.mean(np.sign(np.diff(actual)) == np.sign(np.diff(predicted)))*100) if len(actual)>1 else float("nan")
    }
