
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

BASE_DIR = Path(__file__).parent

ORIGINAL_PATH = BASE_DIR / "dataset" / "raw" / "landmarks.csv"
EXTERNAL_PATH = BASE_DIR / "dataset" / "raw" / "external_landmarks_clean.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "sign_language_model_augmented.pkl"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_CLASSES = set("ABCDEFGHIKLMNOPQRSTUVWXY")

print("Loading original webcam dataset...")
original_df = pd.read_csv(ORIGINAL_PATH)

print("Loading cleaned external dataset...")
external_df = pd.read_csv(EXTERNAL_PATH)

print("\nOriginal Dataset Shape:", original_df.shape)
print("External Dataset Shape:", external_df.shape)

if original_df.isnull().sum().sum() > 0:
    print("Error: Missing values in original dataset.")
    raise SystemExit

if external_df.isnull().sum().sum() > 0:
    print("Error: Missing values in external dataset.")
    raise SystemExit

if list(original_df.columns) != list(external_df.columns):
    print("Error: Dataset columns do not match.")
    raise SystemExit

print("\nRemoving J and Z from static external dataset...")
external_df = external_df[
    ~external_df["label"].isin(["J", "Z"])
]

print("External static dataset shape:", external_df.shape)

print("\nCombining both datasets...")
df = pd.concat(
    [original_df, external_df],
    ignore_index=True
)

print("Combined Dataset Shape:", df.shape)

X = df.drop("label", axis=1).astype(float)
y = df["label"].astype(str)

if X.shape[1] != 63:
    print("Error: Expected exactly 63 landmark features.")
    raise SystemExit

if not np.isfinite(X.to_numpy()).all():
    print("Error: Infinite or invalid feature values found.")
    raise SystemExit

print("\nChecking for conflicting labels...")

conflicts = df.groupby(
    list(X.columns)
)["label"].nunique()

if (conflicts > 1).any():
    print("Error: Same landmark features have different labels.")
    raise SystemExit

print("No conflicting labels found.")

before = len(df)

df = df.drop_duplicates().reset_index(drop=True)

removed = before - len(df)

print("\nDuplicate rows removed:", removed)
print("Final Dataset Shape:", df.shape)

X = df.drop("label", axis=1).astype(float)
y = df["label"].astype(str)

actual_classes = set(y.unique())

print("\nTotal Samples:", len(df))
print("Gesture Classes:", sorted(actual_classes))
print("Number of Classes:", len(actual_classes))
print("Number of Features:", X.shape[1])

if actual_classes != EXPECTED_CLASSES:
    print("\nError: Expected exactly 24 static classes.")
    print("Missing Classes:", sorted(EXPECTED_CLASSES - actual_classes))
    print("Unexpected Classes:", sorted(actual_classes - EXPECTED_CLASSES))
    raise SystemExit

print("\nSamples per letter:")
print(y.value_counts().sort_index())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        max_iter=1000,
        random_state=42,
        early_stopping=True
    ))
])

print("\nTraining combined 24-class static model...")

model.fit(X_train, y_train)

print("\nModel training completed!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

joblib.dump(model, MODEL_PATH)

print("\nNew augmented model saved successfully!")
print("Model Location:", MODEL_PATH)
