# StockScope — Stock Price Past & Future Dashboard

A simple Streamlit application for an academic LSTM time-series project.

## What the user does
1. Open the dashboard.
2. Select one of 10 Indian companies from the left dropdown.
3. Wait while the app downloads 5 years of historical data and trains the LSTM model.
4. View the past stock-price chart.
5. View the estimated next 10 trading sessions.
6. Optionally open the forecast table or download a CSV.

There are no extra sliders, period controls, or manual training buttons.

## Companies
Reliance Industries, TCS, HDFC Bank, ICICI Bank, Infosys, ITC, SBI, Bharti Airtel, Wipro, and Larsen & Toubro.

## Setup (Windows PowerShell)
Run these commands from the project folder:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Then open the local URL printed by Streamlit, usually http://localhost:8501.

You can also double-click `setup_venv.bat` to create the environment and install dependencies, then use `run_app.bat` to launch the dashboard.

## Main files
- `app.py`: simple UI, historical chart, automatic LSTM training and future estimates.
- `data_utils.py`: Yahoo Finance download, SMA/RSI features, sequence creation and evaluation metrics.
- `train_model.py`: LSTM architecture and reusable model training functions.
- `notebooks/`: interactive notebook version.
- `artifacts/`: trained model, scaler and metadata generated after running.
- `outputs/`: CSV predictions generated after running.

## Model and interpretation
The model uses the previous 60 trading sessions and five features: adjusted close, volume, SMA 20, SMA 50, and RSI 14. It uses a chronological 70% training, 15% validation and 15% test split. The scaler is fitted on training data only.

The dashboard displays actual historical prices separately from future model estimates. The future path is a recursive 10-session scenario. Since future volume and RSI are unknown, the forecast carries their latest observed values forward and updates moving averages from its own estimated closes. This is a simplifying assumption, not a reliable market quote.

The historical test metrics are not a guarantee of future performance. No model can promise perfectly accurate stock-price forecasts. Use this project for education, not as the sole basis for investment decisions.
