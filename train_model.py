from pathlib import Path
import argparse, json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras
from data_utils import FEATURES, download_stock_data, make_sequences, regression_metrics

def build_model(lookback, n_features):
    model = keras.Sequential([
        keras.layers.Input(shape=(lookback, n_features)),
        keras.layers.LSTM(48, return_sequences=True, dropout=0.10),
        keras.layers.LayerNormalization(),
        keras.layers.LSTM(24, dropout=0.10),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dropout(0.15),
        keras.layers.Dense(1)
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0005, clipnorm=1.0),
                  loss=keras.losses.Huber(),
                  metrics=[keras.metrics.MeanAbsoluteError(name="mae")])
    return model

def train(ticker="AAPL", period="5y", epochs=60, lookback=60):
    root = Path(__file__).resolve().parent
    artifacts, outputs = root/"artifacts", root/"outputs"
    artifacts.mkdir(exist_ok=True); outputs.mkdir(exist_ok=True)
    data = download_stock_data(ticker, period)
    values = data[FEATURES].astype(float).values
    n = len(values)
    train_end, val_end = int(n*.70), int(n*.85)
    if train_end <= lookback+30 or val_end >= n:
        raise ValueError("Not enough observations for chronological splits.")
    scaler = MinMaxScaler().fit(values[:train_end])
    scaled = scaler.transform(values)
    X, y, pos = make_sequences(scaled, lookback)
    tr, va, te = pos < train_end, (pos >= train_end)&(pos < val_end), pos >= val_end
    X_train, y_train = X[tr], y[tr]
    X_val, y_val = X[va], y[va]
    X_test, y_test = X[te], y[te]
    if not len(X_train) or not len(X_val) or not len(X_test):
        raise ValueError("A train, validation or test segment is empty. Increase the date range.")
    model = build_model(lookback, len(FEATURES))
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, min_delta=1e-5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=4, factor=.5, min_lr=1e-5),
        keras.callbacks.TerminateOnNaN()
    ]
    history = model.fit(X_train, y_train, validation_data=(X_val,y_val), epochs=epochs,
                        batch_size=32, shuffle=False, callbacks=callbacks, verbose=1)
    pred_s = model.predict(X_test, verbose=0).reshape(-1)
    actual = y_test*scaler.data_range_[0]+scaler.data_min_[0]
    predicted = pred_s*scaler.data_range_[0]+scaler.data_min_[0]
    baseline = X_test[:,-1,0]*scaler.data_range_[0]+scaler.data_min_[0]
    dates = data.index[pos[te]]
    metrics = regression_metrics(actual,predicted)
    baseline_metrics = regression_metrics(actual,baseline)
    improvement = ((baseline_metrics["MAE"]-metrics["MAE"])/baseline_metrics["MAE"]*100
                   if baseline_metrics["MAE"] else 0.0)
    result = pd.DataFrame({"Date":dates,"Actual_Close":actual,
                           "LSTM_Predicted_Close":predicted,"Persistence_Baseline":baseline})
    model.save(artifacts/"lstm_model.keras")
    joblib.dump(scaler,artifacts/"scaler.joblib")
    metadata = {"ticker":ticker.upper(),"period":period,"lookback":lookback,"features":FEATURES,
                "split":{"train":.70,"validation":.15,"test":.15},
                "metrics":metrics,"persistence_baseline_metrics":baseline_metrics,
                "mae_improvement_vs_baseline_percent":float(improvement),
                "best_validation_loss":float(min(history.history["val_loss"]))}
    (artifacts/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    result.to_csv(outputs/"predictions.csv",index=False)
    plt.figure(figsize=(13,5.5))
    plt.plot(dates,actual,label="Actual close",linewidth=2)
    plt.plot(dates,predicted,label="LSTM estimate",linewidth=1.7)
    plt.plot(dates,baseline,label="Persistence baseline",linewidth=1.2,alpha=.8)
    plt.title(f"{ticker.upper()} — chronological test-set evaluation")
    plt.xlabel("Date"); plt.ylabel("Adjusted close"); plt.legend(); plt.grid(alpha=.22)
    plt.tight_layout(); plt.savefig(outputs/"prediction_plot.png",dpi=180); plt.close()
    print("LSTM test metrics:",metrics)
    print("Persistence baseline:",baseline_metrics)
    print(f"MAE improvement vs baseline: {improvement:.2f}% (negative means LSTM did worse)")
    return model,scaler,result,metrics,baseline_metrics

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ticker",default="AAPL")
    parser.add_argument("--period",default="5y",choices=["1y","2y","5y","10y","max"])
    parser.add_argument("--epochs",type=int,default=60)
    parser.add_argument("--lookback",type=int,default=60)
    args=parser.parse_args()
    train(args.ticker,args.period,args.epochs,args.lookback)
