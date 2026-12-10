
import pandas as pd
from pathlib import Path

file_path = Path("dataset/raw/external_landmarks.csv")

if not file_path.exists():
    print("External dataset not found!")
    exit()

df = pd.read_csv(file_path)

print("\n========== DATASET VALIDATION ==========")

print("Dataset shape:", df.shape)
print("Total samples:", len(df))
print("Total columns:", len(df.columns))

print("\nSamples per alphabet:")
print(df["label"].value_counts().sort_index())

print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

print("\nNumber of classes:", df["label"].nunique())
print("Alphabet labels:", sorted(df["label"].unique()))

print("\nFeature count:", len(df.columns) - 1)

print("\n========== VALIDATION COMPLETED ==========")
