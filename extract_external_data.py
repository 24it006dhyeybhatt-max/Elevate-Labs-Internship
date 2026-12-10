
import cv2
import mediapipe as mp
import pandas as pd

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent

DATASET_PATH = (
    Path.home()
    / "Downloads"
    / "SignAlphaSet"
    / "SignAlphaSet"
)

MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"

OUTPUT_PATH = (
    BASE_DIR
    / "dataset"
    / "raw"
    / "external_landmarks_reprocessed.csv"
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Alphabet classes
LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# CSV columns
columns = ["label"]

for i in range(21):
    columns.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])

# Check paths
if not DATASET_PATH.exists():
    raise FileNotFoundError("SignAlphaSet folder not found.")

if not MODEL_PATH.exists():
    raise FileNotFoundError("MediaPipe model not found.")

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5
)

# Extraction statistics
all_rows = []
successful = 0
failed = 0

print("\n========== EXTERNAL DATA EXTRACTION ==========")

with HandLandmarker.create_from_options(options) as landmarker:

    for letter in LABELS:

        folder = DATASET_PATH / letter

        if not folder.exists():
            print(f"{letter}: Folder not found")
            continue

        image_files = []

        for extension in ["*.jpg", "*.JPG", "*.jpeg",
                          "*.JPEG", "*.png", "*.PNG"]:
            image_files.extend(folder.glob(extension))

        letter_success = 0
        letter_failed = 0

        print(f"\nProcessing {letter}: {len(image_files)} images")

        for image_path in image_files:

            image = cv2.imread(str(image_path))

            if image is None:
                failed += 1
                letter_failed += 1
                continue

            rgb_image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_image
            )

            result = landmarker.detect(mp_image)

            if not result.hand_landmarks:
                failed += 1
                letter_failed += 1
                continue

            landmarks = result.hand_landmarks[0]

            # Same normalization as collect_data.py
            wrist = landmarks[0]

            relative = []

            for landmark in landmarks:
                relative.extend([
                    landmark.x - wrist.x,
                    landmark.y - wrist.y,
                    landmark.z - wrist.z
                ])

            scale = max(
                max(abs(v) for v in relative[0::3]),
                max(abs(v) for v in relative[1::3]),
                0.000001
            )

            normalized = [
                value / scale for value in relative
            ]

            row = [letter] + normalized

            all_rows.append(row)

            successful += 1
            letter_success += 1

        print(
            f"{letter}: Successful = {letter_success}, "
            f"Failed = {letter_failed}"
        )

# Save new dataset
df = pd.DataFrame(
    all_rows,
    columns=columns
)

df.to_csv(OUTPUT_PATH, index=False)

print("\n========== EXTRACTION COMPLETED ==========")
print("Successfully processed:", successful)
print("Failed or undetected:", failed)
print("Dataset shape:", df.shape)

print("\nSamples per alphabet:")
print(df["label"].value_counts().sort_index())

print("\nSaved to:", OUTPUT_PATH)
print("==========================================")
