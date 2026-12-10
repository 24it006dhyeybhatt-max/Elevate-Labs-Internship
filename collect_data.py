
import cv2
import mediapipe as mp
import pandas as pd
import time

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
DATASET_DIR = BASE_DIR / "dataset" / "raw"
CSV_PATH = DATASET_DIR / "landmarks.csv"

DATASET_DIR.mkdir(parents=True, exist_ok=True)

# Supported static ASL alphabet signs
LABELS = set("ABCDEFGHIKLMNOPQRSTUVWXY")

# CSV columns
columns = ["label"]

for i in range(21):
    columns.extend([f"x{i}", f"y{i}", f"z{i}"])

# Load existing dataset without deleting it
if CSV_PATH.exists():
    df = pd.read_csv(CSV_PATH)
    sample_counts = df["label"].value_counts().to_dict()
    print("Existing dataset loaded.")
else:
    sample_counts = {}
    print("Starting a new dataset.")

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

# Hand connections
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera could not be opened.")
    raise SystemExit

selected_label = None
last_timestamp = 0

print("\nASL DATASET COLLECTION")
print("----------------------")
print("Press a letter key to select a gesture.")
print("Supported letters: A-I, K-Y")
print("Press SPACE to save a sample.")
print("Press BACKSPACE to clear selection.")
print("Press Q to quit.")

try:
    with HandLandmarker.create_from_options(options) as landmarker:

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to capture video.")
                break

            frame = cv2.flip(frame, 1)

            height, width, _ = frame.shape

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(time.monotonic() * 1000)
            timestamp = max(timestamp, last_timestamp + 1)
            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                mp_image,
                timestamp
            )

            hand_detected = len(result.hand_landmarks) > 0

            points = []

            if hand_detected:

                hand = result.hand_landmarks[0]

                for landmark in hand:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

                for start, end in connections:

                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (255, 0, 0),
                        2
                    )

            # Display selected letter
            label_text = selected_label if selected_label else "None"

            cv2.putText(
                frame,
                f"Selected Sign: {label_text}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            # Display sample count
            count = sample_counts.get(selected_label, 0) if selected_label else 0

            cv2.putText(
                frame,
                f"Samples: {count}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            # Display hand status
            status = "Hand Detected" if hand_detected else "Show Your Hand"

            cv2.putText(
                frame,
                status,
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "LETTER: Select | SPACE: Save | Q: Quit",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "ASL Dataset Collection",
                frame
            )

            # Keyboard input
            key = cv2.waitKeyEx(1)

            # Normalize key code for uppercase and lowercase letters
            if key != -1:

                if 0 <= key <= 255:
                    pressed = chr(key).upper()

                    if pressed in LABELS:
                        selected_label = pressed
                        print("Selected gesture:", selected_label)

                # SPACE saves one sample
                if key == 32:

                    if selected_label is None:
                        print("Select a letter first.")

                    elif not hand_detected:
                        print("No hand detected. Try again.")

                    else:

                        landmarks = result.hand_landmarks[0]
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

                        row = [selected_label] + normalized

                        file_exists = CSV_PATH.exists()

                        pd.DataFrame(
                            [row],
                            columns=columns
                        ).to_csv(
                            CSV_PATH,
                            mode="a",
                            header=not file_exists,
                            index=False
                        )

                        sample_counts[selected_label] = (
                            sample_counts.get(selected_label, 0) + 1
                        )

                        print(
                            f"Saved {selected_label}: "
                            f"{sample_counts[selected_label]} samples"
                        )

                # Backspace clears selected letter
                if key in (8, 127):
                    selected_label = None
                    print("Selection cleared.")

                # ESC quits the program
                if key == 27:
                 break

finally:

    camera.release()
    cv2.destroyAllWindows()

print("\nDataset collection stopped.")

if CSV_PATH.exists():

    final_df = pd.read_csv(CSV_PATH)

    print("\nDataset Summary:")
    print(final_df["label"].value_counts().sort_index())

    print("\nTotal samples:", len(final_df))
