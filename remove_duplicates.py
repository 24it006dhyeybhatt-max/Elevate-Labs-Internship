
import pandas as pd
from pathlib import Path

input_file = Path("dataset/raw/external_landmarks_reprocessed.csv")
output_file = Path("dataset/raw/external_landmarks_clean.csv")

df = pd.read_csv(input_file)

print("Original dataset:", df.shape)

clean_df = df.drop_duplicates().reset_index(drop=True)

print("Clean dataset:", clean_df.shape)
print("Removed duplicate rows:", len(df) - len(clean_df))

print("\nSamples per letter:")
print(clean_df["label"].value_counts().sort_index())

clean_df.to_csv(output_file, index=False)

print("\nClean dataset saved successfully!")
print(output_file)
