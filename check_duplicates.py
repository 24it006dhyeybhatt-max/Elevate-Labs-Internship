
import pandas as pd

file_path = "dataset/raw/external_landmarks_reprocessed.csv"

df = pd.read_csv(file_path)

print("\n========== DUPLICATE ANALYSIS ==========")

print("\n1. Total rows:", len(df))

print("\n2. Exact duplicate rows:")
print(df.duplicated().sum())

print("\n3. Duplicate count for each letter:")

for letter in sorted(df["label"].unique()):
    letter_data = df[df["label"] == letter]

    duplicates = letter_data.duplicated().sum()

    print(
        letter,
        "Total:", len(letter_data),
        "Duplicates:", duplicates,
        "Unique:", len(letter_data) - duplicates
    )

print("\n4. Unique feature combinations:")

unique_features = df.drop(columns=["label"]).drop_duplicates()

print("Unique feature combinations:", len(unique_features))

print("\n5. Same features with different labels:")

feature_label_counts = df.groupby(
    list(df.columns[1:])
)["label"].nunique()

conflicts = (feature_label_counts > 1).sum()

print("Conflicting feature combinations:", conflicts)

print("\n========== ANALYSIS COMPLETED ==========")
