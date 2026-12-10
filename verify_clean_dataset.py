
import pandas as pd

file_path = "dataset/raw/external_landmarks_clean.csv"
df = pd.read_csv(file_path)

print("\n========== CLEAN DATASET VERIFICATION ==========")

print("Dataset shape:", df.shape)
print("Total samples:", len(df))
print("Total classes:", df["label"].nunique())
print("Feature count:", df.shape[1] - 1)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

print("\nSamples per letter:")
print(df["label"].value_counts().sort_index())

print("\n========== VERIFICATION COMPLETED ==========")
