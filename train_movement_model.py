
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

BASE_DIR = Path(__file__).parent

DATASET_PATH = (
    BASE_DIR / "dataset" / "movement" / "jz_sequences.csv"
)

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "jz_movement_model.pkl"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_CLASSES = {"J", "Z"}
SEQUENCE_FEATURES = 30 * 63

print("Loading J/Z movement dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset Shape:", df.shape)

if df.isnull().sum().sum() > 0:
    print("Error: Missing values found.")
    raise SystemExit

X = df.drop("label", axis=1).astype(float)
y = df["label"].astype(str)

actual_classes = set(y.unique())

print("\nTotal Sequences:", len(df))
print("Movement Classes:", sorted(actual_classes))
print("Number of Features:", X.shape[1])

if actual_classes != EXPECTED_CLASSES:
    print("Error: Dataset must contain J and Z.")
    raise SystemExit

if X.shape[1] != SEQUENCE_FEATURES:
    print("Error: Expected 1890 features per sequence.")
    raise SystemExit

print("\nSequences per class:")
print(y.value_counts().sort_index())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Sequences:", len(X_train))
print("Testing Sequences:", len(X_test))

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,
        random_state=42
    ))
])

print("\nTraining J/Z movement model...")

model.fit(X_train, y_train)

print("Model training completed!")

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
print(confusion_matrix(
    y_test,
    y_pred,
    labels=["J", "Z"]
))

joblib.dump(model, MODEL_PATH)

print("\nMovement model saved successfully!")
print("Model Location:", MODEL_PATH)
