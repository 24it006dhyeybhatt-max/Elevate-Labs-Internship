from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import MinMaxScaler

from data_utils import FEATURES, download_stock_data, make_sequences, regression_metrics
from train_model import build_model

st.set_page_config(page_title="StockScope", page_icon="📈", layout="wide")

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
OUTPUTS = ROOT / "outputs"

st.markdown("""
<style>
.stApp {background:#f5f8fc;color:#17243b}
.block-container {max-width:1250px;padding-top:2rem}
.hero {padding:28px 32px;border-radius:20px;background:linear-gradient(115deg,#12213b,#20506b 65%,#078b83);color:white;margin-bottom:22px}
.hero h1 {color:white;font-size:2.25rem;margin:0 0 8px}
.hero p {color:#e0edf5;margin:0}
[data-testid="stSidebar"] {background:#12213b}
[data-testid="stSidebar"] * {color:#f3f7ff}
.simple-card {background:white;border:1px solid #e5ecf3;border-radius:16px;padding:18px 20px;height:100%}
.small-label {font-size:.78rem;color:#748197;font-weight:700;text-transform:uppercase;letter-spacing:.5px}
.big-value {font-size:1.65rem;font-weight:800;color:#17243b;margin-top:5px}
.note {font-size:.78rem;color:#8290a3;margin-top:4px}
</style>
""", unsafe_allow_html=True)

COMPANIES = {
    "Reliance Industries": "RELIANCE.NS",
    "Tata Consultancy Services": "TCS.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Infosys": "INFY.NS",
    "ITC Limited": "ITC.NS",
    "State Bank of India": "SBIN.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    "Wipro": "WIPRO.NS",
    "Larsen & Toubro": "LT.NS",
}

LOOKBACK = 60
EPOCHS = 40
FORECAST_DAYS = 10

def show_card(label, value, note):
    st.markdown(
        f'<div class="simple-card"><div class="small-label">{label}</div>'
        f'<div class="big-value">{value}</div><div class="note">{note}</div></div>',
        unsafe_allow_html=True
    )

def train_model_for_company(data):
    values = data[FEATURES].astype(float).values
    n = len(values)
    train_end, val_end = int(n * .70), int(n * .85)
    scaler = MinMaxScaler().fit(values[:train_end])
    scaled = scaler.transform(values)
    X, y, positions = make_sequences(scaled, LOOKBACK)

    train_mask = positions < train_end
    val_mask = (positions >= train_end) & (positions < val_end)
    test_mask = positions >= val_end
    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError("There is not enough historical data to train and test this model.")

    model = build_model(LOOKBACK, len(FEATURES))
    keras = __import__("tensorflow").keras
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, min_delta=1e-5, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=4, factor=.5, min_lr=1e-5
        ),
        keras.callbacks.TerminateOnNaN(),
    ]
    model.fit(
        X[train_mask], y[train_mask],
        validation_data=(X[val_mask], y[val_mask]),
        epochs=EPOCHS, batch_size=32, shuffle=False,
        callbacks=callbacks, verbose=0
    )

    test_scaled = model.predict(X[test_mask], verbose=0).reshape(-1)
    close_range = scaler.data_range_[0]
    close_min = scaler.data_min_[0]
    actual = y[test_mask] * close_range + close_min
    predicted = test_scaled * close_range + close_min
    test_dates = data.index[positions[test_mask]]
    scores = regression_metrics(actual, predicted)

    test_frame = pd.DataFrame({
        "Date": test_dates,
        "Actual_Close": actual,
        "LSTM_Estimate": predicted,
    })
    return model, scaler, test_frame, scores

def make_future_forecast(model, scaler, data):
    history = data[FEATURES].astype(float).values.tolist()
    close_min = scaler.data_min_[0]
    close_range = scaler.data_range_[0]
    dates = pd.bdate_range(
        pd.Timestamp(data.index[-1]) + pd.offsets.BDay(1),
        periods=FORECAST_DAYS
    )
    forecast_rows = []

    for forecast_date in dates:
        window = np.asarray(history[-LOOKBACK:], dtype=float)
        scaled_window = scaler.transform(window)
        next_scaled = float(
            model.predict(
                scaled_window.reshape(1, LOOKBACK, len(FEATURES)), verbose=0
            )[0, 0]
        )
        next_close = next_scaled * close_range + close_min

        recent_closes = [float(row[0]) for row in history] + [next_close]
        sma20 = float(np.mean(recent_closes[-20:]))
        sma50 = float(np.mean(recent_closes[-50:]))
        latest_volume = float(history[-1][1])
        latest_rsi = float(history[-1][4])

        history.append([next_close, latest_volume, sma20, sma50, latest_rsi])
        forecast_rows.append({
            "Date": forecast_date,
            "Estimated_Close": next_close
        })

    return pd.DataFrame(forecast_rows)

with st.sidebar:
    st.markdown("## 📈 StockScope")
    st.caption("One simple step: choose a company.")
    selected_company = st.selectbox("Select an Indian company", list(COMPANIES))
    ticker = COMPANIES[selected_company]
    st.caption(f"Yahoo Finance: {ticker}")
    st.markdown("---")
    st.caption("The app automatically loads 5 years of past data and creates a 10-session LSTM estimate.")
    st.caption("No extra settings or training buttons are needed.")

st.markdown(
    '<div class="hero"><h1>Stock Price: Past & Future</h1>'
    '<p>Select a company on the left. The dashboard automatically shows its historical prices and an LSTM-based future estimate.</p></div>',
    unsafe_allow_html=True
)

if st.session_state.get("selected_ticker") != ticker:
    st.session_state.selected_ticker = ticker
    for key in ("stock_data", "forecast", "test_scores", "last_test"):
        st.session_state.pop(key, None)

if "stock_data" not in st.session_state:
    with st.spinner(f"Downloading past data for {selected_company}..."):
        try:
            st.session_state.stock_data = download_stock_data(ticker, "5y")
        except Exception as exc:
            st.error(f"Could not download stock data: {exc}")
            st.info("Check your internet connection and try selecting the company again.")
            st.stop()

data = st.session_state.stock_data

if "forecast" not in st.session_state:
    with st.spinner("Training the LSTM model and preparing future estimates. This may take a few minutes the first time..."):
        try:
            model, scaler, test_frame, scores = train_model_for_company(data)
            future = make_future_forecast(model, scaler, data)
            st.session_state.forecast = future
            st.session_state.last_test = test_frame
            st.session_state.test_scores = scores

            ARTIFACTS.mkdir(exist_ok=True)
            OUTPUTS.mkdir(exist_ok=True)
            model.save(ARTIFACTS / f"{ticker.replace('.', '_')}_lstm_model.keras")
            joblib.dump(scaler, ARTIFACTS / f"{ticker.replace('.', '_')}_scaler.joblib")
            future.to_csv(OUTPUTS / f"{ticker.replace('.', '_')}_future_estimates.csv", index=False)
            test_frame.to_csv(OUTPUTS / f"{ticker.replace('.', '_')}_test_predictions.csv", index=False)
            metadata = {
                "company": selected_company,
                "ticker": ticker,
                "historical_period": "5y",
                "forecast_horizon_trading_sessions": FORECAST_DAYS,
                "lookback_sessions": LOOKBACK,
                "features": FEATURES,
                "historical_test_metrics": scores,
                "note": "Future values are model-generated scenarios, not actual market data."
            }
            (ARTIFACTS / f"{ticker.replace('.', '_')}_metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            st.error(f"The model could not create the estimate: {exc}")
            st.stop()

latest_close = float(data["Close"].iloc[-1])
last_date = pd.Timestamp(data.index[-1]).strftime("%d %b %Y")
future = st.session_state.forecast
next_estimate = float(future["Estimated_Close"].iloc[0])
end_estimate = float(future["Estimated_Close"].iloc[-1])
estimated_change = (end_estimate / latest_close - 1) * 100 if latest_close else 0

a, b, c = st.columns(3)
with a:
    show_card("Latest past closing price", f"₹{latest_close:,.2f}", f"Last available data: {last_date}")
with b:
    show_card("Next session estimate", f"₹{next_estimate:,.2f}", "LSTM estimate, not a live quote")
with c:
    show_card("10-session estimate", f"₹{end_estimate:,.2f}", f"{estimated_change:+.2f}% vs latest past close")

st.markdown("## 1. Past stock data")
st.caption("Actual historical adjusted closing prices downloaded from Yahoo Finance.")
past_chart = go.Figure()
past_chart.add_trace(go.Scatter(
    x=data.index, y=data["Close"], name="Actual past closing price",
    line=dict(color="#17436b", width=2)
))
past_chart.update_layout(
    height=390, hovermode="x unified", paper_bgcolor="white",
    plot_bgcolor="white", margin=dict(l=10, r=10, t=20, b=10),
    xaxis=dict(showgrid=False),
    yaxis=dict(title="Price (₹)", gridcolor="#edf1f5"),
    legend=dict(orientation="h", y=1.08)
)
st.plotly_chart(past_chart, use_container_width=True)

st.markdown("## 2. Future price estimate")
st.caption("The solid blue line is past market data. The dotted green line is the model's estimated path for the next 10 trading sessions.")
combined = go.Figure()
recent = data.tail(90)
combined.add_trace(go.Scatter(
    x=recent.index, y=recent["Close"], name="Past actual price",
    line=dict(color="#17436b", width=2.4)
))
combined.add_trace(go.Scatter(
    x=future["Date"], y=future["Estimated_Close"], name="Future LSTM estimate",
    line=dict(color="#079889", width=2.8, dash="dot")
))
combined.add_trace(go.Scatter(
    x=[recent.index[-1], future["Date"].iloc[0]],
    y=[latest_close, next_estimate], showlegend=False,
    line=dict(color="#079889", width=1.5, dash="dot")
))
combined.update_layout(
    height=420, hovermode="x unified", paper_bgcolor="white",
    plot_bgcolor="white", margin=dict(l=10, r=10, t=20, b=10),
    xaxis=dict(showgrid=False),
    yaxis=dict(title="Price (₹)", gridcolor="#edf1f5"),
    legend=dict(orientation="h", y=1.08)
)
st.plotly_chart(combined, use_container_width=True)

with st.expander("See the future estimated prices"):
    display_future = future.copy()
    display_future["Date"] = pd.to_datetime(display_future["Date"]).dt.strftime("%d %b %Y")
    display_future["Estimated_Close"] = display_future["Estimated_Close"].map(lambda value: f"₹{value:,.2f}")
    st.dataframe(display_future, use_container_width=True, hide_index=True)

csv = future.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download future estimates (CSV)", csv,
    file_name=f"{ticker.replace('.', '_')}_future_estimates.csv",
    mime="text/csv"
)

with st.expander("How well did the model perform on past unseen data?"):
    scores = st.session_state.test_scores
    st.write(f"Historical test MAE: ₹{scores['MAE']:.2f}")
    st.write(f"Historical test RMSE: ₹{scores['RMSE']:.2f}")
    st.write(f"Historical test MAPE: {scores['MAPE']:.2f}%")
    st.write(f"Historical test directional accuracy: {scores['Directional_Accuracy']:.1f}%")
    st.caption("These scores describe a held-out historical test period. They do not guarantee future forecast accuracy.")

st.markdown("---")
st.caption("Educational demonstration only. Future values are model-generated estimates, not actual market data or investment advice.")
