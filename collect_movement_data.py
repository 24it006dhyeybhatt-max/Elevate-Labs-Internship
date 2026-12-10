
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import time

from pathlib import Path


# ==========================================
# SETTINGS
# ==========================================

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
DATASET_PATH = BASE_DIR / "dataset" / "movement" / "jz_sequences.csv"

SEQUENCE_LENGTH = 30

LABELS = ["J", "Z"]

print("J/Z Movement Data Collection")


# ==========================================
# MEDIAPIPE SETUP
# ==========================================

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


# ==========================================
# NORMALIZATION
# ==========================================

def normalize_hand(hand):

    wrist = hand[0]
    relative = []

    for landmark in hand:

        relative.extend([
            landmark.x - wrist.x,
            landmark.y - wrist.y,
            landmark.z - wrist.z
        ])

    scale = max(
        max(abs(value) for value in relative[0::3]),
        max(abs(value) for value in relative[1::3]),
        0.000001
    )

    return [value / scale for value in relative]


# ==========================================
# DATASET INITIALIZATION
# ==========================================

columns = (
    ["label"] +
    [
        f"feature_{i}"
        for i in range(SEQUENCE_LENGTH * 63)
    ]
)

if DATASET_PATH.exists():

    dataset = pd.read_csv(DATASET_PATH)

    if list(dataset.columns) != columns:
        raise ValueError(
            "Existing dataset columns do not match the expected format."
        )

    print("Existing dataset loaded:", len(dataset))

else:

    dataset = pd.DataFrame(columns=columns)


# ==========================================
# CAMERA SETUP
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("Camera could not be opened.")
    raise SystemExit


selected_label = None

recording = False
sequence = []

last_timestamp = 0

saved_count = {"J": 0, "Z": 0}

print("\nControls:")
print("J = Select J")
print("Z = Select Z")
print("SPACE = Start recording")
print("Q = Quit")


# ==========================================
# DATA COLLECTION
# ==========================================

try:

    with HandLandmarker.create_from_options(options) as landmarker:

        while True:

            success, frame = camera.read()

            if not success:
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

            timestamp = max(
                timestamp,
                last_timestamp + 1
            )

            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                mp_image,
                timestamp
            )

            hand_detected = False

            if result.hand_landmarks:

                hand_detected = True

                hand = result.hand_landmarks[0]

                points = []

                for landmark in hand:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 255, 0),
                        -1
                    )

                normalized = normalize_hand(hand)

                if recording:

                    sequence.append(normalized)

                    if len(sequence) >= SEQUENCE_LENGTH:

                        flattened = np.array(
                            sequence[:SEQUENCE_LENGTH]
                        ).flatten()

                        new_row = pd.DataFrame(
                            [[selected_label] + flattened.tolist()],
                            columns=columns
                        )

                        dataset = pd.concat(
                            [dataset, new_row],
                            ignore_index=True
                        )

                        dataset.to_csv(
                            DATASET_PATH,
                            index=False
                        )

                        saved_count[selected_label] += 1

                        print(
                            f"Saved {selected_label} sequence. "
                            f"New sequences: {saved_count}"
                        )

                        recording = False
                        sequence = []

            if recording and not hand_detected:

                sequence = []
                recording = False

                print("Hand lost. Recording cancelled. Try again.")

            # ==================================
            # DISPLAY INFORMATION
            # ==================================

            label_text = (
                selected_label
                if selected_label
                else "Not selected"
            )

            cv2.rectangle(
                frame,
                (10, 10),
                (width - 10, 155),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                frame,
                f"Selected Sign: {label_text}",
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Recording: {len(sequence)}/{SEQUENCE_LENGTH}",
                (25, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Saved J: {saved_count['J']}  Z: {saved_count['Z']}",
                (25, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            status = (
                "RECORDING"
                if recording
                else "READY"
            )

            cv2.putText(
                frame,
                status,
                (25, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255) if recording else (0, 255, 0),
                2
            )

            cv2.imshow(
                "J/Z Movement Data Collection",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("j") and not recording:

                selected_label = "J"
                sequence = []

                print("J selected.")

            elif key == ord("z") and not recording:

                selected_label = "Z"
                sequence = []

                print("Z selected.")

            elif key == 32 and not recording:

                if selected_label is None:

                    print("Select J or Z first.")

                elif not hand_detected:

                    print("Show your hand before recording.")

                else:

                    recording = True
                    sequence = []

                    print(
                        f"Recording {selected_label} gesture..."
                    )


finally:

    camera.release()
    cv2.destroyAllWindows()

    print("\nData collection stopped.")
    print("New sequences collected:", saved_count)
    print("Total dataset samples:", len(dataset))
