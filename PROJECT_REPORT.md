# Project Report: Stock Price Trend Prediction Using LSTM

## 1. Introduction
Stock prices are sequential observations whose behaviour changes over time. This project demonstrates a complete machine-learning workflow that retrieves historical market data, derives technical indicators, prepares time-series sequences, trains a Long Short-Term Memory (LSTM) network and evaluates its estimates on later unseen observations.

## 2. Problem Statement
Learners need a practical way to explore historical stock data and understand how sequence models can be trained and evaluated. The project provides a reproducible educational prototype rather than a trading recommendation.

## 3. Objectives
1. Retrieve daily historical market data from Yahoo Finance.
2. Calculate SMA 20, SMA 50 and RSI 14 indicators.
3. Normalize features and create fixed-length sequences.
4. Build and train a stacked LSTM model.
5. Evaluate predictions on a chronological holdout set.
6. Compare LSTM performance with a persistence baseline.
7. Present market charts and model results in a Streamlit dashboard.

## 4. Technology Stack
Python, Pandas, NumPy, yfinance, TensorFlow/Keras, scikit-learn, Matplotlib, Plotly, Streamlit and Jupyter Notebook.

## 5. Data and Company Selection
The dashboard provides a dropdown containing ten NSE-listed companies: Reliance Industries (`RELIANCE.NS`), Tata Consultancy Services (`TCS.NS`), HDFC Bank (`HDFCBANK.NS`), ICICI Bank (`ICICIBANK.NS`), Infosys (`INFY.NS`), ITC (`ITC.NS`), State Bank of India (`SBIN.NS`), Bharti Airtel (`BHARTIARTL.NS`), Wipro (`WIPRO.NS`) and Larsen & Toubro (`LT.NS`). Historical daily data is downloaded at runtime. Availability depends on Yahoo Finance and network connectivity.

## 6. Preprocessing and Feature Engineering
The dataset is sorted by date, duplicate dates are removed and invalid rows are excluded. The model features are:
- **Close:** adjusted daily closing price returned by yfinance with auto-adjust enabled.
- **Volume:** daily traded volume.
- **SMA 20:** rolling mean of the previous 20 closing observations.
- **SMA 50:** rolling mean of the previous 50 closing observations.
- **RSI 14:** momentum indicator calculated from 14-period exponentially smoothed gains and losses.

Rows without sufficient rolling history are dropped. At least 150 usable observations are required by the data utility.

## 7. Sequence Preparation and Data Splitting
The default lookback is 60 sessions. Each input sample therefore contains 60 time steps and five features; the target is the next session's closing price. The observations are divided in chronological order into 70% training, 15% validation and 15% final testing. The MinMaxScaler is fitted only on the training portion, then applied to the full ordered dataset. This reduces information leakage from future observations into scaler fitting. Validation data guides early stopping; the final test portion is held back for evaluation.

## 8. LSTM Architecture
The network is a stacked recurrent model:

| Layer | Configuration | Purpose |
|---|---|---|
| Input | 60 time steps × 5 features | Receives the historical sequence |
| LSTM 1 | 48 units, return sequences, dropout 0.10 | Learns sequence patterns and passes a sequence onward |
| Layer Normalization | Default configuration | Stabilizes intermediate activations |
| LSTM 2 | 24 units, dropout 0.10 | Compresses the sequence into a learned representation |
| Dense | 16 units, ReLU | Learns a nonlinear combination |
| Dropout | 0.15 | Regularization during training |
| Output | 1 unit | Estimates the next adjusted close in scaled units |

The optimizer is Adam with learning rate 0.0005 and gradient clipping. Huber loss is used to reduce sensitivity to large residuals. EarlyStopping restores the best validation weights, ReduceLROnPlateau lowers the learning rate when validation loss stalls, and TerminateOnNaN stops unstable training.

## 9. Evaluation Strategy
The final chronological test set is used to calculate:
- **MAE:** mean absolute prediction error, expressed in the stock's price units.
- **RMSE:** root mean squared error, which penalizes larger errors more strongly.
- **MAPE:** mean absolute percentage error.
- **Directional accuracy:** percentage agreement between consecutive actual and estimated price movements.

The LSTM is compared with a persistence baseline that predicts the next close as the latest observed close. MAE improvement is calculated relative to that baseline. A negative value means the LSTM has a higher MAE and did not outperform the simple reference. Actual numeric results must be copied from a successful run; they are not pre-filled because they depend on the selected company, date range and training process.

## 10. Dashboard Modules
1. **Company selection:** dropdown of ten Indian companies and their Yahoo Finance symbols.
2. **Historical data:** selectable history period and data refresh control.
3. **Market overview:** adjusted closing price with SMA 20 and SMA 50.
4. **Momentum analysis:** RSI 14 with reference levels at 30 and 70.
5. **Model training:** configurable lookback and maximum epoch count.
6. **Evaluation:** holdout metrics, persistence comparison and actual-versus-estimated plot.
7. **Export:** download test predictions as CSV; trained model and scaler are saved locally.

## 11. Limitations and Responsible Interpretation
Stock prices are affected by news, macroeconomic events, liquidity, policy changes and other variables not represented in this compact model. Technical indicators are derived from historical prices and do not remove uncertainty. Test results may change across tickers, periods and random training conditions. The displayed evaluation is a rolling one-step-ahead test, not a guaranteed long-horizon forecast. The project must not be used as a sole basis for financial decisions.

## 12. Future Scope
Potential extensions include walk-forward validation, additional technical indicators, sentiment features, hyperparameter search, multi-company comparison, model explainability and optional deployment. These are future enhancements, not claims about the current implementation.

## 13. Conclusion
The project demonstrates an end-to-end stock time-series modelling workflow with data retrieval, indicator engineering, chronological evaluation, LSTM training, baseline comparison and interactive visualization. It emphasizes transparent testing and honest reporting rather than claiming perfect prediction accuracy.
